"""True zero-replay ngspice simulation engine for all 7 voltage reference benches."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np

from vref_model.config import VrefConfig
from vref_model.dropout import DropoutResult, build_dropout_result
from vref_model.io import read_ngspice_wrdata_complex, read_ngspice_wrdata_real
from vref_model.line_reg import LineRegResult, build_line_reg_result
from vref_model.load_reg import LoadRegResult, build_load_reg_result
from vref_model.noise import NoiseSimulationResult, build_noise_result
from vref_model.nonlinearity import (
    line_poly_spice_params,
    line_spice_expression,
    load_poly_spice_params,
    load_spice_expression,
    temp_poly_spice_params,
    temp_spice_expression,
)
from vref_model.psrr import PsrrSimulationResult, build_psrr_result, psrr_db_from_transfer
from vref_model.startup import StartupResult, build_startup_result
from vref_model.temp import TempSweepResult, build_temp_sweep_result

_BOLTZMANN_K = 1.380649e-23
DEFAULT_NGSPICE_TIMEOUT_S = 60.0


class NgspiceNotFoundError(RuntimeError):
    """Raised when ngspice is not on PATH."""


def find_ngspice_executable() -> str:
    """Return ngspice binary path or raise :class:`NgspiceNotFoundError`."""
    for name in ("ngspice", "ngspice-shared"):
        found = shutil.which(name)
        if found:
            return found
    raise NgspiceNotFoundError("ngspice not found on PATH.")


def _fmt(value: float) -> str:
    """Format a numeric value with full SPICE precision."""
    return f"{value:.12g}"


def _dc_param_block(cfg: VrefConfig) -> str:
    """Emit shared DC/polynomial SPICE parameters (TC1..TC6, LINE1..LINE6, LOAD1..LOAD6)."""
    lines = [
        f".param V_NOM={_fmt(cfg.v_nom_trimmed_v)}",
        f".param T0={_fmt(cfg.t0_c)}",
        f".param TC1={_fmt(cfg.tc1_v_per_c)}",
        f".param TC2={_fmt(cfg.tc2_v_per_c2)}",
        f".param LINE1={_fmt(cfg.line_reg_v_per_v)}",
        f".param LINE2={_fmt(cfg.line_reg2_v_per_v2)}",
        f".param LOAD1={_fmt(cfg.load_reg_v_per_a)}",
        f".param LOAD2={_fmt(cfg.load_reg2_v_per_a2)}",
        f".param VDD_NOM={_fmt(cfg.vdd_nom_v)}",
        f".param VDD_MIN={_fmt(cfg.vdd_min_v)}",
        f".param VHEAD={_fmt(cfg.v_headroom_v)}",
        f".param TAU_START={_fmt(max(cfg.tau_start_s, 1.0e-30))}",
        f".param V_INIT={_fmt(cfg.v_init_v)}",
    ]
    extra_params = {
        **temp_poly_spice_params(cfg),
        **line_poly_spice_params(cfg),
        **load_poly_spice_params(cfg),
    }
    for name, value in extra_params.items():
        lines.append(f".param {name}={_fmt(value)}")
    return "\n".join(lines)


def render_vref_dc_netlist(
    cfg: VrefConfig,
    *,
    sweep_kind: str,
    wrdata_name: str = "vref_dc.wrdata",
) -> str:
    """Render a native behavioral ngspice DC sweep netlist."""
    if sweep_kind == "temp":
        start = cfg.sweep.temp_start_c
        stop = cfg.sweep.temp_stop_c
        step = (stop - start) / max(cfg.sweep.temp_points - 1, 1)
        dc_cmd = f"dc temp {_fmt(start)} {_fmt(stop + 1.0e-9 * abs(step))} {_fmt(step)}"
    elif sweep_kind == "line":
        start = cfg.vdd_nom_v * cfg.sweep.vdd_scale_start
        stop = cfg.vdd_nom_v * cfg.sweep.vdd_scale_stop
        step = (stop - start) / max(cfg.sweep.vdd_points - 1, 1)
        dc_cmd = f"dc Vdd {_fmt(start)} {_fmt(stop + 1.0e-9 * abs(step))} {_fmt(step)}"
    elif sweep_kind == "load":
        start = 0.0
        stop = cfg.sweep.i_load_max_a
        step = stop / max(cfg.sweep.i_load_points - 1, 1)
        dc_cmd = f"dc Iload {_fmt(start)} {_fmt(stop + 1.0e-9 * abs(step))} {_fmt(step)}"
    elif sweep_kind == "dropout":
        start = cfg.vdd_nom_v * cfg.sweep.vdd_dropout_start_scale
        stop = cfg.vdd_nom_v * cfg.sweep.vdd_dropout_stop_scale
        step = (stop - start) / max(cfg.sweep.vdd_dropout_points - 1, 1)
        dc_cmd = f"dc Vdd {_fmt(start)} {_fmt(stop + 1.0e-9 * abs(step))} {_fmt(step)}"
    else:
        raise ValueError(f"Unsupported DC sweep kind: {sweep_kind}")

    temp_terms = temp_spice_expression("temper-T0", cfg)
    line_terms = line_spice_expression("V(vdd)-VDD_NOM", cfg)
    load_terms = load_spice_expression("I(Vsense)", cfg)
    vout_core = f"V_NOM + {temp_terms} {line_terms} {load_terms}"

    return f"""* configurable_vref ngspice native DC sweep ({sweep_kind})
{_dc_param_block(cfg)}
Vdd vdd 0 dc {_fmt(cfg.vdd_nom_v)}
Bvdc n_vdc 0 V={{ {vout_core} }}
Bvint n_int 0 V={{ (V(vdd) < VDD_MIN) ? min(V(n_vdc), V(vdd) - VHEAD) : V(n_vdc) }}
Vsense n_int vout dc 0
Iload vout 0 dc 0
.options reltol=1e-7 abstol=1e-12 vntol=1e-9
.temp {_fmt(cfg.t0_c)}
.control
  {dc_cmd}
  set numdgt=12
  set wr_singlescale
  wrdata {wrdata_name} v(vout)
  quit
.endc
.end
"""


def render_psrr_netlist(
    cfg: VrefConfig,
    *,
    wrdata_name: str = "psrr.wrdata",
) -> str:
    """Render a native ngspice AC PSRR deck with biproper cascade and optional DC/AC split."""
    wp = 2.0 * math.pi * max(cfg.line_pole_hz, 1.0e-30)
    c_p = 1.0 / wp
    k_psrr = cfg.psrr_linear if cfg.psrr_dc_db > 0.0 else cfg.line_reg_v_per_v
    k_dc = cfg.line_reg_v_per_v

    stage_lines: list[str] = []
    if cfg.psrr_zero_hz > 0.0:
        ratio_pz = cfg.line_pole_hz / cfg.psrr_zero_hz
        order = max(1, min(int(cfg.psrr_order), 3))
        prev = "n_dvdd"
        for idx in range(1, order + 1):
            lp_node = f"n_lp{idx}"
            mid_node = f"n_mid{idx}"
            out_node = f"n_s{idx}"
            stage_lines.extend(
                [
                    f"Rp{idx} {prev} {lp_node} 1.0 noisy=0",
                    f"Cp{idx} {lp_node} 0 {_fmt(c_p)}",
                    f"Es{idx}_a {out_node} {mid_node} {prev} 0 {_fmt(ratio_pz)}",
                    f"Es{idx}_b {mid_node} 0 {lp_node} 0 {_fmt(1.0 - ratio_pz)}",
                ]
            )
            prev = out_node
        final_stage = prev
    else:
        stage_lines.extend(
            [
                "Rp1 n_dvdd n_s1 1.0 noisy=0",
                f"Cp1 n_s1 0 {_fmt(c_p)}",
            ]
        )
        final_stage = "n_s1"

    if cfg.line_psrr_split_hz > 0.0:
        c_split = 1.0 / (2.0 * math.pi * cfg.line_psrr_split_hz)
        out_block = "\n".join(
            [
                "Rsplit n_dvdd n_sp 1.0 noisy=0",
                f"Csplit n_sp 0 {_fmt(c_split)}",
                f"Epsrr_main n_ps_main 0 {final_stage} 0 {_fmt(k_psrr)}",
                f"Epsrr_split vout n_ps_main n_sp 0 {_fmt(k_dc - k_psrr)}",
            ]
        )
    else:
        out_block = f"Epsrr vout 0 {final_stage} 0 {_fmt(k_psrr)}"

    stages_block = "\n".join(stage_lines)
    return f"""* configurable_vref ngspice native AC PSRR sweep
Vdd vdd 0 dc {_fmt(cfg.vdd_nom_v)} ac 1
Vddnom n_vddnom 0 dc {_fmt(cfg.vdd_nom_v)}
Edvdd n_dvdd 0 vdd n_vddnom 1.0
{stages_block}
{out_block}
Rload vout 0 1e12 noisy=0
.options reltol=1e-7 abstol=1e-12 vntol=1e-9
.temp {_fmt(cfg.t0_c)}
.control
  ac dec {int(cfg.sweep.points_per_decade)} {_fmt(cfg.sweep.f_start_hz)} {_fmt(cfg.sweep.f_stop_hz)}
  set numdgt=12
  set wr_singlescale
  wrdata {wrdata_name} v(vout)
  quit
.endc
.end
"""


def render_noise_netlist(
    cfg: VrefConfig,
    *,
    wrdata_name: str = "noise.wrdata",
) -> str:
    """Render a native ngspice ``.noise`` deck (thermal + flicker + optional peak + LP)."""
    t_k = cfg.t0_c + 273.15
    four_kt = 4.0 * _BOLTZMANN_K * t_k
    noise = cfg.noise

    if noise.enabled:
        en_w = noise.en_white_v_per_sqrt_hz
        en_f = noise.en_flicker_1hz_v_per_sqrt_hz
        r_flk = min(1.0e-3, max(1.0e-6, 0.01 * (en_w * en_w) / four_kt)) if en_w > 0.0 else 1.0e-6
        r_white = max((en_w * en_w) / four_kt - (r_flk if en_f > 0.0 else 0.0), 1.0e-12)
        kf_val = (en_f / r_flk) ** 2 if en_f > 0.0 else 0.0
    else:
        r_flk = 1.0e-3
        r_white = 1.0e-12
        kf_val = 0.0

    rw_line = (
        f"Rwhite n_w 0 {_fmt(r_white)}\n"
        if (noise.enabled and noise.en_white_v_per_sqrt_hz > 0.0)
        else "Rwhite n_w 0 1.0 noisy=0\n"
    )
    flk_block = (
        f".model rflk r (kf={_fmt(kf_val)} af=2.0 ef={_fmt(noise.en_flicker_ef)})\n"
        f"Ibias 0 n_flk dc 1.0\n"
        f"Rflk n_flk 0 {_fmt(r_flk)} rflk\n"
        if kf_val > 0.0
        else "Rflk n_flk 0 1.0 noisy=0\n"
    )

    cur_node = "n_sum"
    shaping_lines: list[str] = []

    if noise.en_peak_gain > 0.0 and noise.en_peak_f0_hz > 0.0 and noise.en_peak_q > 0.0:
        w0 = 2.0 * math.pi * noise.en_peak_f0_hz
        q_val = max(noise.en_peak_q, 0.05)
        l_pk = q_val / w0
        c_pk = 1.0 / (q_val * w0)
        g_eff = noise.en_peak_gain * q_val
        shaping_lines.extend(
            [
                f"Epk_drv n_pk_in 0 {cur_node} 0 1.0",
                f"Lpk n_pk_in n_pk_lc {_fmt(l_pk)}",
                f"Cpk n_pk_lc n_pk_r {_fmt(c_pk)}",
                "Rpk n_pk_r 0 1.0 noisy=0",
                f"Epk_sum n_pk_tot {cur_node} n_pk_r 0 {_fmt(g_eff)}",
            ]
        )
        cur_node = "n_pk_tot"

    if noise.en_lp_pole_hz > 0.0:
        c_lp = 1.0 / (2.0 * math.pi * noise.en_lp_pole_hz)
        shaping_lines.extend(
            [
                f"Rlp {cur_node} n_lp 1.0 noisy=0",
                f"Clp n_lp 0 {_fmt(c_lp)}",
            ]
        )
        cur_node = "n_lp"

    shaping_block = ("\n".join(shaping_lines) + "\n") if shaping_lines else ""
    noise_cmd = (
        f"noise v(vout) Vin dec {int(cfg.sweep.points_per_decade)} "
        f"{_fmt(cfg.sweep.f_start_hz)} {_fmt(cfg.sweep.f_stop_hz)}"
    )
    return f"""* configurable_vref ngspice native output noise bench
Vin n_in 0 dc 0 ac 1
Rin n_in 0 1e6 noisy=0
{rw_line}{flk_block}Esum1 n_sum1 0 n_w 0 1.0
Esum2 n_sum n_sum1 n_flk 0 1.0
{shaping_block}Eout vout 0 {cur_node} 0 1.0
Rload vout 0 1e12 noisy=0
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


def render_startup_netlist(
    cfg: VrefConfig,
    *,
    wrdata_name: str = "startup.wrdata",
) -> str:
    """Render a native ngspice ``.tran`` startup deck with ``en``-driven RC ramp."""
    t_stop = cfg.sweep.startup_duration_s
    t_step = t_stop / max(cfg.sweep.startup_points - 1, 1)
    temp_terms = temp_spice_expression("temper-T0", cfg)
    line_terms = line_spice_expression("V(vdd)-VDD_NOM", cfg)
    vout_core = f"V_NOM + {temp_terms} {line_terms}"
    alpha_expr = "min(1.0, max(0.0, V(n_start)))"
    return f"""* configurable_vref ngspice native enable-step startup transient
{_dc_param_block(cfg)}
Vdd vdd 0 dc {_fmt(cfg.vdd_nom_v)}
Ven en 0 dc {_fmt(cfg.vdd_nom_v)}
Bvdc n_vdc 0 V={{ {vout_core} }}
Bvlim n_vlim 0 V={{ (V(vdd) < VDD_MIN) ? min(V(n_vdc), V(vdd) - VHEAD) : V(n_vdc) }}
Ben n_en 0 V={{ (V(en) > 0.5) ? 1.0 : 0.0 }}
Rstart n_en n_start 1.0 noisy=0
Cstart n_start 0 {{TAU_START}} ic=0
Bvout vout 0 V={{ V(n_vlim)*{alpha_expr} + V_INIT*(1.0 - {alpha_expr}) }}
Rload vout 0 1e12 noisy=0
.options reltol=1e-7 abstol=1e-15 vntol=1e-9
.temp {_fmt(cfg.t0_c)}
.control
  tran {_fmt(t_step)} {_fmt(t_stop)} uic
  set numdgt=12
  set wr_singlescale
  wrdata {wrdata_name} v(vout)
  quit
.endc
.end
"""


def run_ngspice_netlist(
    netlist: str,
    *,
    work_dir: Path,
    stem: str,
    wrdata_name: str,
    timeout_s: float = DEFAULT_NGSPICE_TIMEOUT_S,
) -> tuple[Path, Path]:
    """Execute ngspice in batch mode with ``check=True`` and verify output exists."""
    work_dir.mkdir(parents=True, exist_ok=True)
    netlist_path = work_dir / f"{stem}.cir"
    log_path = work_dir / f"{stem}.log"
    wrdata_path = work_dir / wrdata_name
    if wrdata_path.exists():
        wrdata_path.unlink()
    netlist_path.write_text(netlist, encoding="utf-8")
    exe = find_ngspice_executable()
    try:
        completed = subprocess.run(
            [exe, "-b", netlist_path.name],
            cwd=work_dir,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        log_path.write_text((exc.stdout or "") + (exc.stderr or ""), encoding="utf-8")
        raise RuntimeError(
            f"ngspice exited with code {exc.returncode}; see {log_path}"
        ) from exc
    log_path.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    if not wrdata_path.is_file():
        raise FileNotFoundError(f"ngspice did not produce {wrdata_path}; see {log_path}")
    return wrdata_path, log_path


def simulate_temp_sweep_ngspice(cfg: VrefConfig, output_dir: Path) -> TempSweepResult:
    """Run native ngspice DC temperature sweep and parse ``temp_sweep.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "temp_sweep.wrdata"
    netlist = render_vref_dc_netlist(cfg, sweep_kind="temp", wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="temp_sweep", wrdata_name=wrdata_name
    )
    temp_c, vout_v = read_ngspice_wrdata_real(wrdata_path)
    return build_temp_sweep_result(cfg, temp_c, vout_v, source="ngspice")


def simulate_line_reg_ngspice(cfg: VrefConfig, output_dir: Path) -> LineRegResult:
    """Run native ngspice DC line regulation sweep and parse ``line_reg.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "line_reg.wrdata"
    netlist = render_vref_dc_netlist(cfg, sweep_kind="line", wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="line_reg", wrdata_name=wrdata_name
    )
    vdd_v, vout_v = read_ngspice_wrdata_real(wrdata_path)
    return build_line_reg_result(cfg, vdd_v, vout_v, source="ngspice")


def simulate_load_reg_ngspice(cfg: VrefConfig, output_dir: Path) -> LoadRegResult:
    """Run native ngspice DC load regulation sweep and parse ``load_reg.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "load_reg.wrdata"
    netlist = render_vref_dc_netlist(cfg, sweep_kind="load", wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="load_reg", wrdata_name=wrdata_name
    )
    iload_a, vout_v = read_ngspice_wrdata_real(wrdata_path)
    return build_load_reg_result(cfg, iload_a, vout_v, source="ngspice")


def simulate_dropout_ngspice(cfg: VrefConfig, output_dir: Path) -> DropoutResult:
    """Run native ngspice DC dropout sweep and parse ``dropout_sweep.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "dropout_sweep.wrdata"
    netlist = render_vref_dc_netlist(cfg, sweep_kind="dropout", wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="dropout_sweep", wrdata_name=wrdata_name
    )
    vdd_v, vout_v = read_ngspice_wrdata_real(wrdata_path)
    return build_dropout_result(cfg, vdd_v, vout_v, source="ngspice")


def simulate_psrr_ngspice(cfg: VrefConfig, output_dir: Path) -> PsrrSimulationResult:
    """Run native ngspice AC PSRR sweep and parse ``psrr.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "psrr.wrdata"
    netlist = render_psrr_netlist(cfg, wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="psrr", wrdata_name=wrdata_name
    )
    freq_hz, vout_ac = read_ngspice_wrdata_complex(wrdata_path)
    return build_psrr_result(cfg, freq_hz, psrr_db_from_transfer(vout_ac), source="ngspice")


def simulate_noise_ngspice(cfg: VrefConfig, output_dir: Path) -> NoiseSimulationResult:
    """Run native ngspice ``.noise`` analysis and parse ``noise.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "noise.wrdata"
    netlist = render_noise_netlist(cfg, wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="noise", wrdata_name=wrdata_name
    )
    freq_hz, en = read_ngspice_wrdata_real(wrdata_path)
    if not cfg.noise.enabled:
        en = np.zeros_like(en)
    return build_noise_result(cfg, freq_hz, en, source="ngspice")


def simulate_startup_ngspice(cfg: VrefConfig, output_dir: Path) -> StartupResult:
    """Run native ngspice startup transient and parse ``startup.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "startup.wrdata"
    netlist = render_startup_netlist(cfg, wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="startup", wrdata_name=wrdata_name
    )
    time_s, vout_v = read_ngspice_wrdata_real(wrdata_path)
    return build_startup_result(cfg, time_s, vout_v, source="ngspice")
