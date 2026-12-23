"""Zero-replay native ngspice and Cadence Spectre engines for shunt voltage references."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from vref_model.io import (
    extract_psf_complex_trace,
    extract_psf_real_trace,
    package_root,
    read_ngspice_wrdata_complex,
    read_ngspice_wrdata_real,
)
from vref_model.ngspice_engine import run_ngspice_netlist
from vref_model.shunt import (
    VERILOGA_SHUNT_MAX_TEMP_ORDER,
    ShuntIvResult,
    ShuntNoiseResult,
    ShuntTempResult,
    ShuntVrefConfig,
    ShuntZoutResult,
    build_shunt_iv_result,
    build_shunt_noise_result,
    build_shunt_temp_result,
    build_shunt_zout_result,
)
from vref_model.spectre_engine import run_spectre_deck

_BOLTZMANN_K = 1.380649e-23
_LN10 = math.log(10.0)


def _fmt(value: float) -> str:
    """Format a float with full SPICE/Spectre precision."""
    return f"{value:.12g}"


def shunt_veriloga_source_path() -> Path:
    """Return the absolute path to ``veriloga/configurable_vref_shunt.va``."""
    return (package_root() / "veriloga" / "configurable_vref_shunt.va").resolve()


# ---------------------------------------------------------------------------
# Native ngspice Shunt Netlists & Runners
# ---------------------------------------------------------------------------


def _ngspice_temp_poly_block(cfg: ShuntVrefConfig) -> tuple[str, str]:
    """Return ``(.param lines, SPICE v_temp expression)`` for orders 1..6."""
    param_lines = [
        f".param T0={_fmt(cfg.t0_c)}",
        f".param TC1={_fmt(cfg.tc1_v_per_c)}",
        f".param TC2={_fmt(cfg.tc2_v_per_c2)}",
    ]
    dt = "(temper-T0)"
    terms = [f"TC1*{dt}", f"TC2*{dt}*{dt}"]
    dt_pow = f"{dt}*{dt}"
    for order in range(3, VERILOGA_SHUNT_MAX_TEMP_ORDER + 1):
        idx = order - 3
        coeff = cfg.tc_poly_v[idx] if idx < len(cfg.tc_poly_v) else 0.0
        param_lines.append(f".param TC{order}={_fmt(coeff)}")
        dt_pow = f"({dt_pow})*{dt}"
        if coeff != 0.0:
            terms.append(f"TC{order}*{dt_pow}")
    return "\n".join(param_lines), " + ".join(terms)


def _ngspice_shunt_core_block(
    cfg: ShuntVrefConfig,
    *,
    include_ac_shaping: bool = False,
    include_noise: bool = False,
) -> str:
    """Render shared behavioral shunt core and external divider/strap network."""
    temp_params, temp_expr = _ngspice_temp_poly_block(cfg)
    v_knee_pos = max(cfg.v_knee_v, 1.0e-6)
    z_ka_eff = max(cfg.z_ka_ohm, 1.0e-6)
    i_k_min_pos = max(cfg.i_k_min_a, 1.0e-9)
    v_reg_w = cfg.v_reg_width_v

    z_ac_active = (
        include_ac_shaping
        and cfg.z_ka_zero_hz > 0.0
        and cfg.z_ka_pole_hz > 0.0
        and abs(cfg.z_ka_pole_hz - cfg.z_ka_zero_hz) > 1.0e-6
    )
    v_sense_expr = "V(cathode)" if cfg.shunt_fixed_mode else "V(ref)"
    noi_term = " + V(n_noi)" if include_noise else ""

    lines = [
        f".param V_REF_TRIM={_fmt(cfg.v_ref_trimmed_v)}",
        temp_params,
        f".param V_RATIO={_fmt(cfg.v_ratio_v_per_v)}",
        f".param V_KA_NOM={_fmt(cfg.v_ka_nom_v)}",
        f".param I_REF={_fmt(cfg.i_ref_a)}",
        f".param I_K_MIN={_fmt(i_k_min_pos)}",
        f".param I_OFF={_fmt(cfg.i_off_a)}",
        f".param Z_KA={_fmt(z_ka_eff)}",
        f".param V_KNEE={_fmt(v_knee_pos)}",
        f".param V_REG_W={_fmt(v_reg_w)}",
        (
            f"Bverr n_verr 0 V={{ {v_sense_expr} - (V_REF_TRIM + {temp_expr} "
            f"+ V_RATIO*(V(cathode) - V_KA_NOM){noi_term}) }}"
        ),
        (
            "Biact n_iact 0 V={ I_K_MIN*0.5*(1.0 + tanh(0.5*V(n_verr)/V_KNEE)) "
            "+ (V_REG_W*(max(V(n_verr)/V_REG_W, 0.0) "
            "+ log(1.0 + exp(-abs(V(n_verr)/V_REG_W))))) / Z_KA }"
        ),
    ]

    if z_ac_active:
        c_z = 1.0 / (2.0 * math.pi * cfg.z_ka_zero_hz)
        k_ac = (cfg.z_ka_zero_hz / cfg.z_ka_pole_hz) - 1.0
        lines.extend(
            [
                "Rz n_iact n_ilp 1.0 noisy=0",
                f"Cz n_ilp 0 {_fmt(c_z)}",
                (
                    "Bk cathode 0 I={ I_OFF*tanh(max(V(cathode), 0.0)/0.1) "
                    f"+ V(n_iact) + ({_fmt(k_ac)})*(V(n_iact) - V(n_ilp)) }}"
                ),
            ]
        )
    else:
        lines.append(
            "Bk cathode 0 I={ I_OFF*tanh(max(V(cathode), 0.0)/0.1) + V(n_iact) }"
        )

    if cfg.shunt_fixed_mode:
        lines.append("Vref_gnd ref 0 dc 0")
    else:
        lines.append(
            "Bref ref 0 I={ I_REF*0.5*(1.0 + tanh((V(ref) - 0.5)/0.1)) + 1.0e-12*V(ref) }"
        )
        if cfg.has_divider:
            lines.append(f"R1 cathode ref {_fmt(cfg.r1_ohm)} noisy=0")
            lines.append(f"R2 ref 0 {_fmt(cfg.r2_ohm)} noisy=0")
        else:
            lines.append("Vshort cathode ref dc 0")

    return "\n".join(lines)


def _ngspice_noise_source_block(cfg: ShuntVrefConfig) -> str:
    """Render native ngspice thermal + flicker voltage noise node ``n_noi``."""
    t_k = cfg.t0_c + 273.15
    four_kt = 4.0 * _BOLTZMANN_K * t_k

    if cfg.noise_enabled:
        en_w = cfg.en_white_v_per_sqrt_hz
        en_f = cfg.en_flicker_1hz_v_per_sqrt_hz
        r_flk = (
            min(1.0e-3, max(1.0e-6, 0.01 * (en_w * en_w) / four_kt))
            if en_w > 0.0
            else 1.0e-6
        )
        r_white = max((en_w * en_w) / four_kt - (r_flk if en_f > 0.0 else 0.0), 1.0e-12)
        kf_val = (en_f / r_flk) ** 2 if en_f > 0.0 else 0.0
    else:
        r_flk = 1.0e-3
        r_white = 1.0e-12
        kf_val = 0.0

    rw_line = (
        f"Rwhite n_w 0 {_fmt(r_white)}"
        if (cfg.noise_enabled and cfg.en_white_v_per_sqrt_hz > 0.0)
        else "Rwhite n_w 0 1.0 noisy=0"
    )
    if kf_val > 0.0:
        flk_block = "\n".join(
            [
                f".model rflk r (kf={_fmt(kf_val)} af=2.0 ef={_fmt(cfg.en_flicker_ef)})",
                "Iflk_bias 0 n_flk dc 1.0",
                f"Rflk n_flk 0 {_fmt(r_flk)} rflk",
            ]
        )
    else:
        flk_block = "Rflk n_flk 0 1.0 noisy=0"

    return "\n".join(
        [
            rw_line,
            flk_block,
            "Enoi1 n_noi1 0 n_w 0 1.0",
            "Enoi n_noi n_noi1 n_flk 0 1.0",
        ]
    )


def render_shunt_iv_ngspice_netlist(
    cfg: ShuntVrefConfig,
    *,
    wrdata_name: str = "shunt_iv.wrdata",
) -> str:
    """Render native ngspice log-spaced cathode I-V DC sweep deck."""
    i_start = cfg.sweep.ik_start_scale * cfg.i_k_min_a
    i_stop = cfg.i_k_max_a
    log_start = math.log10(i_start)
    log_stop = math.log10(i_stop)
    step = (log_stop - log_start) / max(cfg.sweep.ik_points - 1, 1)
    core = _ngspice_shunt_core_block(cfg, include_ac_shaping=False, include_noise=False)
    return f"""* configurable_vref_shunt ngspice native cathode I-V sweep
{core}
Vexp n_exp 0 dc {_fmt(math.log10(cfg.sweep.ik_bias_a))}
Bbias 0 cathode I={{ exp(V(n_exp) * {_fmt(_LN10)}) }}
.options reltol=1e-7 abstol=1e-13 vntol=1e-9
.temp {_fmt(cfg.t0_c)}
.control
  dc Vexp {_fmt(log_start)} {_fmt(log_stop + 1.0e-9 * abs(step))} {_fmt(step)}
  set numdgt=12
  set wr_singlescale
  wrdata {wrdata_name} v(cathode)
  quit
.endc
.end
"""


def render_shunt_temp_ngspice_netlist(
    cfg: ShuntVrefConfig,
    *,
    wrdata_name: str = "shunt_temp.wrdata",
) -> str:
    """Render native ngspice DC temperature sweep deck at nominal cathode current."""
    start = cfg.sweep.temp_start_c
    stop = cfg.sweep.temp_stop_c
    step = (stop - start) / max(cfg.sweep.temp_points - 1, 1)
    core = _ngspice_shunt_core_block(cfg, include_ac_shaping=False, include_noise=False)
    return f"""* configurable_vref_shunt ngspice native temperature sweep
{core}
Ibias 0 cathode dc {_fmt(cfg.sweep.ik_bias_a)}
.options reltol=1e-7 abstol=1e-13 vntol=1e-9
.temp {_fmt(cfg.t0_c)}
.control
  dc temp {_fmt(start)} {_fmt(stop + 1.0e-9 * abs(step))} {_fmt(step)}
  set numdgt=12
  set wr_singlescale
  wrdata {wrdata_name} v(cathode)
  quit
.endc
.end
"""


def render_shunt_zout_ngspice_netlist(
    cfg: ShuntVrefConfig,
    *,
    wrdata_name: str = "shunt_zout.wrdata",
) -> str:
    """Render native ngspice AC dynamic cathode impedance deck."""
    core = _ngspice_shunt_core_block(cfg, include_ac_shaping=True, include_noise=False)
    return f"""* configurable_vref_shunt ngspice native AC dynamic impedance sweep
{core}
Ibias 0 cathode dc {_fmt(cfg.sweep.ik_bias_a)} ac 1
.options reltol=1e-7 abstol=1e-13 vntol=1e-9
.temp {_fmt(cfg.t0_c)}
.control
  ac dec {int(cfg.sweep.points_per_decade)} {_fmt(cfg.sweep.f_start_hz)} {_fmt(cfg.sweep.f_stop_hz)}
  set numdgt=12
  set wr_singlescale
  wrdata {wrdata_name} v(cathode)
  quit
.endc
.end
"""


def render_shunt_noise_ngspice_netlist(
    cfg: ShuntVrefConfig,
    *,
    wrdata_name: str = "shunt_noise.wrdata",
) -> str:
    """Render native ngspice ``.noise`` deck for shunt cathode output noise."""
    core = _ngspice_shunt_core_block(cfg, include_ac_shaping=True, include_noise=True)
    noise_block = _ngspice_noise_source_block(cfg)
    noise_cmd = (
        f"noise v(cathode) Vin dec {int(cfg.sweep.points_per_decade)} "
        f"{_fmt(cfg.sweep.f_start_hz)} {_fmt(cfg.sweep.f_stop_hz)}"
    )
    return f"""* configurable_vref_shunt ngspice native output noise bench
Vin n_in 0 dc 0 ac 1
Rin n_in 0 1e6 noisy=0
{noise_block}
{core}
Ibias 0 cathode dc {_fmt(cfg.sweep.ik_bias_a)}
.options reltol=1e-7 abstol=1e-13 vntol=1e-9
.temp {_fmt(cfg.t0_c)}
.control
  {noise_cmd}
  setplot noise1
  set numdgt=12
  set wr_singlescale
  wrdata {wrdata_name} onoise_spectrum
  quit
.endc
.end
"""


def simulate_shunt_iv_ngspice(cfg: ShuntVrefConfig, output_dir: Path) -> ShuntIvResult:
    """Run native ngspice cathode I-V sweep and parse ``shunt_iv.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "shunt_iv.wrdata"
    netlist = render_shunt_iv_ngspice_netlist(cfg, wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="shunt_iv", wrdata_name=wrdata_name
    )
    log10_ik, vka_v = read_ngspice_wrdata_real(wrdata_path)
    ik_a = np.power(10.0, log10_ik)
    return build_shunt_iv_result(cfg, ik_a, vka_v, source="ngspice")


def simulate_shunt_temp_ngspice(cfg: ShuntVrefConfig, output_dir: Path) -> ShuntTempResult:
    """Run native ngspice shunt temperature sweep and parse ``shunt_temp.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "shunt_temp.wrdata"
    netlist = render_shunt_temp_ngspice_netlist(cfg, wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="shunt_temp", wrdata_name=wrdata_name
    )
    temp_c, vka_v = read_ngspice_wrdata_real(wrdata_path)
    return build_shunt_temp_result(cfg, temp_c, vka_v, source="ngspice")


def simulate_shunt_zout_ngspice(cfg: ShuntVrefConfig, output_dir: Path) -> ShuntZoutResult:
    """Run native ngspice AC dynamic impedance sweep and parse ``shunt_zout.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "shunt_zout.wrdata"
    netlist = render_shunt_zout_ngspice_netlist(cfg, wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="shunt_zout", wrdata_name=wrdata_name
    )
    freq_hz, z_complex = read_ngspice_wrdata_complex(wrdata_path)
    return build_shunt_zout_result(cfg, freq_hz, np.abs(z_complex), source="ngspice")


def simulate_shunt_noise_ngspice(cfg: ShuntVrefConfig, output_dir: Path) -> ShuntNoiseResult:
    """Run native ngspice output noise analysis and parse ``shunt_noise.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "shunt_noise.wrdata"
    netlist = render_shunt_noise_ngspice_netlist(cfg, wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="shunt_noise", wrdata_name=wrdata_name
    )
    freq_hz, en = read_ngspice_wrdata_real(wrdata_path)
    if not cfg.noise_enabled:
        en = np.zeros_like(en)
    return build_shunt_noise_result(cfg, freq_hz, en, source="ngspice")


# ---------------------------------------------------------------------------
# Native Cadence Spectre Shunt Decks & Runners
# ---------------------------------------------------------------------------


def _spectre_shunt_instance_params(cfg: ShuntVrefConfig, *, enable_noise: bool) -> str:
    """Render Spectre instance parameters for ``configurable_vref_shunt``."""
    tc_lines = []
    for order in range(3, VERILOGA_SHUNT_MAX_TEMP_ORDER + 1):
        idx = order - 3
        val = cfg.tc_poly_v[idx] if idx < len(cfg.tc_poly_v) else 0.0
        tc_lines.append(f"+ TC{order}_V_PER_C{order}={_fmt(val)}")

    return "\n".join(
        [
            f"+ V_REF_V={_fmt(cfg.v_ref_v)}",
            f"+ OFFSET_FRAC={_fmt(cfg.offset_frac)}",
            f"+ T0_C={_fmt(cfg.t0_c)}",
            f"+ TC1_PPM_PER_C={_fmt(cfg.tc1_ppm_per_c)}",
            f"+ TC2_V_PER_C2={_fmt(cfg.tc2_v_per_c2)}",
            *tc_lines,
            f"+ SHUNT_FIXED_MODE={1 if cfg.shunt_fixed_mode else 0}",
            f"+ V_RATIO_V_PER_V={_fmt(cfg.v_ratio_v_per_v)}",
            f"+ V_KA_NOM_V={_fmt(cfg.v_ka_nom_v)}",
            f"+ I_REF_A={_fmt(cfg.i_ref_a)}",
            f"+ I_K_MIN_A={_fmt(cfg.i_k_min_a)}",
            f"+ I_OFF_A={_fmt(cfg.i_off_a)}",
            f"+ Z_KA_OHM={_fmt(cfg.z_ka_ohm)}",
            f"+ Z_KA_ZERO_HZ={_fmt(cfg.z_ka_zero_hz)}",
            f"+ Z_KA_POLE_HZ={_fmt(cfg.z_ka_pole_hz)}",
            f"+ V_KNEE_V={_fmt(cfg.v_knee_v)}",
            f"+ I_K_MAX_A={_fmt(cfg.i_k_max_a)}",
            f"+ EN_WHITE_V_PER_SQRT_HZ={_fmt(cfg.en_white_v_per_sqrt_hz)}",
            f"+ EN_FLICKER_1HZ_V_PER_SQRT_HZ={_fmt(cfg.en_flicker_1hz_v_per_sqrt_hz)}",
            f"+ EN_FLICKER_EF={_fmt(cfg.en_flicker_ef)}",
            f"+ ENABLE_NOISE={1.0 if (enable_noise and cfg.noise_enabled) else 0.0}",
        ]
    )


def _spectre_shunt_topology_lines(cfg: ShuntVrefConfig) -> tuple[str, str]:
    """Return ``(ref_node_name, external_divider_lines)`` for Spectre decks."""
    if cfg.shunt_fixed_mode:
        return "0", ""
    if cfg.has_divider:
        div_lines = (
            f"R1 (cathode ref) resistor r={_fmt(cfg.r1_ohm)} isnoisy=no\n"
            f"R2 (ref 0) resistor r={_fmt(cfg.r2_ohm)} isnoisy=no\n"
        )
        return "ref", div_lines
    return "cathode", ""


def render_shunt_spectre_deck(
    cfg: ShuntVrefConfig,
    *,
    bench: str,
    va_path: Path | None = None,
) -> str:
    """Render a self-contained Spectre Verilog-A deck for any of the 4 shunt benches."""
    va = shunt_veriloga_source_path() if va_path is None else va_path.resolve()
    ref_node, div_lines = _spectre_shunt_topology_lines(cfg)
    inst = (
        f"I_shunt (cathode 0 {ref_node}) configurable_vref_shunt\n"
        f"{_spectre_shunt_instance_params(cfg, enable_noise=(bench == 'shunt_noise'))}\n"
    )
    header = (
        f"// configurable_vref_shunt Spectre {bench} bench\n"
        f"simulator lang=spectre\n"
        f"global 0\n"
        f'ahdl_include "{va}"\n'
        f"opts options temp={_fmt(cfg.t0_c)} tnom={_fmt(cfg.t0_c)} "
        f"reltol=1e-7 vabstol=1e-9 iabstol=1e-13\n"
    )

    if bench == "shunt_iv":
        i_start = cfg.sweep.ik_start_scale * cfg.i_k_min_a
        i_stop = cfg.i_k_max_a
        return (
            header
            + f"parameters ik_sweep={_fmt(cfg.sweep.ik_bias_a)}\n"
            + "Ibias (0 cathode) isource dc=ik_sweep\n"
            + div_lines
            + inst
            + "save cathode\n"
            + "saveOptions options save=selected\n"
            + f"dc1 dc param=ik_sweep start={_fmt(i_start)} stop={_fmt(i_stop)} "
            + f"log={int(cfg.sweep.ik_points)}\n"
        )

    if bench == "shunt_temp":
        return (
            header
            + f"Ibias (0 cathode) isource dc={_fmt(cfg.sweep.ik_bias_a)}\n"
            + div_lines
            + inst
            + "save cathode\n"
            + "saveOptions options save=selected\n"
            + f"dc1 dc param=temp start={_fmt(cfg.sweep.temp_start_c)} "
            + f"stop={_fmt(cfg.sweep.temp_stop_c)} lin={int(cfg.sweep.temp_points)}\n"
        )

    if bench == "shunt_zout":
        return (
            header
            + f"Ibias (0 cathode) isource dc={_fmt(cfg.sweep.ik_bias_a)} mag=1.0\n"
            + div_lines
            + inst
            + "save cathode\n"
            + "saveOptions options save=selected\n"
            + f"ac1 ac start={_fmt(cfg.sweep.f_start_hz)} stop={_fmt(cfg.sweep.f_stop_hz)} "
            + f"dec={int(cfg.sweep.points_per_decade)}\n"
        )

    if bench == "shunt_noise":
        return (
            header
            + f"Ibias (0 cathode) isource dc={_fmt(cfg.sweep.ik_bias_a)}\n"
            + div_lines
            + inst
            + f"noise1 (cathode 0) noise start={_fmt(cfg.sweep.f_start_hz)} "
            + f"stop={_fmt(cfg.sweep.f_stop_hz)} dec={int(cfg.sweep.points_per_decade)}\n"
        )

    raise ValueError(f"Unsupported shunt Spectre bench: {bench}")


def _resolve_shunt_psf(raw_dir: Path, candidates: tuple[str, ...]) -> Path:
    """Locate the PSFASCII output file inside ``raw_dir``."""
    for name in candidates:
        path = raw_dir / name
        if path.is_file():
            return path
    for ext in (".dc", ".ac", ".noise"):
        found = sorted(raw_dir.glob(f"*{ext}"))
        if found:
            return found[0]
    raise FileNotFoundError(f"No PSFASCII data file found in {raw_dir}")


def simulate_shunt_iv_spectre(cfg: ShuntVrefConfig, output_dir: Path) -> ShuntIvResult:
    """Run Spectre Verilog-A cathode I-V sweep and parse ``dc1.dc``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_shunt_spectre_deck(cfg, bench="shunt_iv")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="shunt_iv")
    psf = _resolve_shunt_psf(raw_dir, ("dc1.dc",))
    ik_a, vka_v = extract_psf_real_trace(psf, sweep_key="ik_sweep", signal_key="cathode")
    return build_shunt_iv_result(cfg, ik_a, vka_v, source="spectre")


def simulate_shunt_temp_spectre(cfg: ShuntVrefConfig, output_dir: Path) -> ShuntTempResult:
    """Run Spectre Verilog-A shunt temperature sweep and parse ``dc1.dc``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_shunt_spectre_deck(cfg, bench="shunt_temp")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="shunt_temp")
    psf = _resolve_shunt_psf(raw_dir, ("dc1.dc",))
    temp_c, vka_v = extract_psf_real_trace(psf, sweep_key="temp", signal_key="cathode")
    return build_shunt_temp_result(cfg, temp_c, vka_v, source="spectre")


def simulate_shunt_zout_spectre(cfg: ShuntVrefConfig, output_dir: Path) -> ShuntZoutResult:
    """Run Spectre Verilog-A AC dynamic cathode impedance sweep and parse ``ac1.ac``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_shunt_spectre_deck(cfg, bench="shunt_zout")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="shunt_zout")
    psf = _resolve_shunt_psf(raw_dir, ("ac1.ac",))
    freq_hz, z_complex = extract_psf_complex_trace(psf, sweep_key="freq", signal_key="cathode")
    return build_shunt_zout_result(cfg, freq_hz, np.abs(z_complex), source="spectre")


def simulate_shunt_noise_spectre(cfg: ShuntVrefConfig, output_dir: Path) -> ShuntNoiseResult:
    """Run Spectre Verilog-A shunt noise sweep and parse ``noise1.noise``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_shunt_spectre_deck(cfg, bench="shunt_noise")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="shunt_noise")
    psf = _resolve_shunt_psf(raw_dir, ("noise1.noise", "noise1.noi"))
    freq_hz, en = extract_psf_real_trace(psf, sweep_key="freq", signal_key="out")
    if not cfg.noise_enabled:
        en = np.zeros_like(en)
    return build_shunt_noise_result(cfg, freq_hz, en, source="spectre")
