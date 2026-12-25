"""True zero-replay ngspice simulation engine for all 10 voltage reference benches."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

from vref_model.config import VrefConfig
from vref_model.core import drift_delta_v, z_out_dc_and_ac_base
from vref_model.dropout import DropoutResult, build_dropout_result
from vref_model.io import (
    read_ngspice_wrdata_complex,
    read_ngspice_wrdata_multi,
    read_ngspice_wrdata_real,
)
from vref_model.iq_shdn import IqShdnResult, build_iq_shdn_result, iq_shdn_timing
from vref_model.line_reg import LineRegResult, build_line_reg_result
from vref_model.load_reg import LoadRegResult, build_load_reg_result
from vref_model.load_step import LoadStepResult, build_load_step_result
from vref_model.noise import NoiseSimulationResult, build_noise_result
from vref_model.nonlinearity import (
    line_poly_spice_params,
    line_spice_expression,
    load_poly_spice_params,
    load_spice_expression,
    temp_poly_spice_params,
    temp_spice_expression,
)
from vref_model.psrr import (
    PsrrSimulationResult,
    build_psrr_result,
    psrr_db_from_scalar,
    psrr_db_from_transfer,
)
from vref_model.startup import StartupResult, build_startup_result
from vref_model.temp import TempSweepResult, build_temp_sweep_result
from vref_model.zout import ZoutResult, build_zout_result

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
    tau_on = max(cfg.tau_start_s, 1.0e-30)
    tau_off = cfg.tau_shdn_s if cfg.tau_shdn_s > 0.0 else tau_on
    lines = [
        f".param V_NOM={_fmt(cfg.v_nom_trimmed_v)}",
        f".param V_DRIFT={_fmt(drift_delta_v(cfg))}",
        f".param T0={_fmt(cfg.t0_c)}",
        f".param TC1={_fmt(cfg.tc1_v_per_c)}",
        f".param TC2={_fmt(cfg.tc2_v_per_c2)}",
        f".param LINE1={_fmt(cfg.line_reg_v_per_v)}",
        f".param LINE2={_fmt(cfg.line_reg2_v_per_v2)}",
        f".param LOAD1={_fmt(cfg.load_reg_v_per_a)}",
        f".param LOAD_SINK={_fmt(cfg.load_reg_sink_v_per_a)}",
        f".param LOAD2={_fmt(cfg.load_reg2_v_per_a2)}",
        f".param ISC_SRC={_fmt(cfg.isc_src_a)}",
        f".param ISC_SINK={_fmt(cfg.isc_sink_a)}",
        f".param VDD_NOM={_fmt(cfg.vdd_nom_v)}",
        f".param VDD_MIN={_fmt(cfg.vdd_min_v)}",
        f".param VHEAD={_fmt(cfg.v_headroom_v)}",
        f".param V_DO_SMOOTH={_fmt(cfg.v_dropout_smooth_v)}",
        f".param TAU_START={_fmt(tau_on)}",
        f".param TAU_SHDN={_fmt(tau_off)}",
        f".param V_EN_TH={_fmt(cfg.v_en_th_v)}",
        f".param V_INIT={_fmt(cfg.v_init_v)}",
        f".param IQ_A={_fmt(cfg.iq_a)}",
        f".param IQ_TC={_fmt(cfg.iq_tc_a_per_c)}",
        f".param IQ_VDD={_fmt(cfg.iq_vdd_a_per_v)}",
        f".param IQ_SHDN={_fmt(max(0.0, cfg.iq_shdn_a))}",
    ]
    extra_params = {
        **temp_poly_spice_params(cfg),
        **line_poly_spice_params(cfg),
        **load_poly_spice_params(cfg),
    }
    for name, value in extra_params.items():
        lines.append(f".param {name}={_fmt(value)}")
    return "\n".join(lines)


def _clamp_expr_block(cfg: VrefConfig, iload_expr: str) -> tuple[str, str]:
    """Return optional SPICE softplus short-circuit clamp expressions ``(src_sub, sink_add)``."""
    src_sub = ""
    if cfg.isc_src_a > 0.0:
        sig = max(0.02 * cfg.isc_src_a, 1.0e-6)
        x = f"(({iload_expr} - ISC_SRC)/{_fmt(sig)})"
        src_sub = f" - {_fmt(500.0 * sig)}*(max({x}, 0.0) + ln(1.0 + exp(-abs({x}))))"

    sink_add = ""
    if cfg.isc_sink_a > 0.0:
        sig = max(0.02 * cfg.isc_sink_a, 1.0e-6)
        x = f"((-({iload_expr}) - ISC_SINK)/{_fmt(sig)})"
        sink_add = f" + {_fmt(500.0 * sig)}*(max({x}, 0.0) + ln(1.0 + exp(-abs({x}))))"

    return src_sub, sink_add


def _vlim_expr(cfg: VrefConfig, vdc_node: str = "V(n_vdc)") -> str:
    """Return dropout limiting behavioral expression matching ``core.dc_vout``."""
    if cfg.v_dropout_smooth_v > 0.0:
        v_ceil = "(V(vdd) - VHEAD)"
        diff = f"abs({vdc_node} - {v_ceil})"
        return (
            f"0.5*({vdc_node} + {v_ceil} - {diff}) "
            f"- V_DO_SMOOTH*ln(1.0 + exp(-{diff}/V_DO_SMOOTH))"
        )
    return f"(V(vdd) < VDD_MIN) ? min({vdc_node}, V(vdd) - VHEAD) : {vdc_node}"


def _zout_rlc_netlist(
    cfg: VrefConfig,
    node_a: str,
    node_b: str,
) -> str:
    """Emit exact linear SPICE equivalent of ``Z_out(s) = r_dc0 + r_ac_base*(H_z(s) - 1)``."""
    r_dc0, r_ac_base = z_out_dc_and_ac_base(cfg)
    wp = 2.0 * math.pi * max(cfg.load_pole_hz, 1.0)
    if r_ac_base > 0.0 and cfg.load_pole_hz > 0.0:
        if cfg.z_out_zero_hz > 0.0:
            wz = 2.0 * math.pi * cfg.z_out_zero_hz
            k_z = (wp / wz) - 1.0
        else:
            k_z = -1.0
    else:
        k_z = 0.0

    if abs(k_z) <= 1.0e-12 or r_ac_base <= 0.0:
        if abs(r_dc0) <= 1.0e-15:
            return f"Vz_dc {node_a} {node_b} dc 0"
        return f"Rz_dc {node_a} {node_b} {_fmt(r_dc0)} noisy=0"

    dc_elem = (
        "Vz_dc n_z0 n_zac dc 0"
        if abs(r_dc0) <= 1.0e-15
        else f"Rz_dc n_z0 n_zac {_fmt(r_dc0)} noisy=0"
    )
    c_p = 1.0 / wp
    return "\n".join(
        [
            f"Vsense_z {node_a} n_z0 dc 0",
            dc_elem,
            f"Hx_drv n_xdrv 0 Vsense_z {_fmt(r_ac_base)}",
            "Rx_lp n_xdrv n_x 1.0 noisy=0",
            f"Cx_lp n_x 0 {_fmt(c_p)}",
            f"Ezac1 n_zac n_zmid n_xdrv 0 {_fmt(k_z)}",
            f"Ezac2 n_zmid {node_b} n_x 0 {_fmt(-k_z)}",
        ]
    )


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
    src_sub, sink_add = _clamp_expr_block(cfg, "I(Vsense)")
    vout_raw = f"V_NOM + V_DRIFT + {temp_terms} {line_terms} {load_terms}{src_sub}{sink_add}"
    vout_core = vout_raw
    if cfg.isc_src_a > 0.0:
        vout_core = f"max(0.0, {vout_core})"
    if cfg.isc_sink_a > 0.0:
        vout_core = f"min(V(vdd), {vout_core})"

    return f"""* configurable_vref ngspice native DC sweep ({sweep_kind})
{_dc_param_block(cfg)}
Vdd vdd 0 dc {_fmt(cfg.vdd_nom_v)}
Bvdc n_vdc 0 V={{ {vout_core} }}
Bvint n_int 0 V={{ {_vlim_expr(cfg, "V(n_vdc)")} }}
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
    dc_wrdata_name: str = "psrr_dc.wrdata",
) -> str:
    """Render a native ngspice AC PSRR deck with biproper cascade and native DC transfer."""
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
        out_block = "\n".join(
            [
                f"Epsrr_main n_ps_main 0 {final_stage} 0 {_fmt(k_psrr)}",
                f"Epsrr_dc vout n_ps_main n_dvdd 0 {_fmt(k_dc - k_psrr)}",
            ]
        )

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
  tf v(vout) Vdd
  wrdata {dc_wrdata_name} transfer_function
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
    """Render a native ngspice ``.tran`` startup deck matching Python and Verilog-A."""
    t_stop = cfg.sweep.startup_duration_s
    t_step = t_stop / max(cfg.sweep.startup_points - 1, 1)
    temp_terms = temp_spice_expression("temper-T0", cfg)
    line_terms = line_spice_expression("V(vdd)-VDD_NOM", cfg)
    vout_core = f"V_NOM + V_DRIFT + {temp_terms} {line_terms}"
    if cfg.enable_dynamic_en:
        en_st_expr = (
            "(V(n_en_st) - V(n_enact))*1e-9 / "
            "(V(n_enact)*TAU_START + (1.0 - V(n_enact))*TAU_SHDN)"
        )
        alpha_expr = "min(1.0, max(0.0, V(n_en_st)))"
        en_block = (
            f"Ven en 0 pwl(0 0 1e-12 {_fmt(cfg.vdd_nom_v)})\n"
            "Ben_act n_enact 0 V={ 0.5*(1.0 + tanh((V(en) - V_EN_TH)/0.02)) }\n"
            "Cen_st n_en_st 0 1e-9\n"
            f"Ben_st n_en_st 0 I={{ {en_st_expr} }}"
        )
        tran_cmd = f"tran {_fmt(t_step)} {_fmt(t_stop)} 0 {_fmt(t_step)}"
    else:
        alpha_expr = "min(1.0, max(0.0, V(n_start)))"
        en_block = (
            f"Ven en 0 dc {_fmt(cfg.vdd_nom_v)}\n"
            "Ben n_en 0 V={ (V(en) > V_EN_TH) ? 1.0 : 0.0 }\n"
            "Rstart n_en n_start 1.0 noisy=0\n"
            "Cstart n_start 0 {TAU_START} ic=0"
        )
        tran_cmd = f"tran {_fmt(t_step)} {_fmt(t_stop)} uic"
    return f"""* configurable_vref ngspice native enable-step startup transient
{_dc_param_block(cfg)}
Vdd vdd 0 dc {_fmt(cfg.vdd_nom_v)}
Bvdc n_vdc 0 V={{ {vout_core} }}
Bvlim n_vlim 0 V={{ {_vlim_expr(cfg, "V(n_vdc)")} }}
{en_block}
Bvout vout 0 V={{ V(n_vlim)*{alpha_expr} + V_INIT*(1.0 - {alpha_expr}) }}
Rload vout 0 1e12 noisy=0
.options reltol=1e-7 abstol=1e-15 vntol=1e-9
.temp {_fmt(cfg.t0_c)}
.control
  {tran_cmd}
  set numdgt=12
  set wr_singlescale
  wrdata {wrdata_name} v(vout)
  quit
.endc
.end
"""


def render_zout_netlist(
    cfg: VrefConfig,
    *,
    c_load_f: float | None = None,
    r_esr_ohm: float | None = None,
    wrdata_name: str = "zout.wrdata",
) -> str:
    """Render a native ngspice AC closed-loop output impedance deck."""
    c_load = cfg.sweep.c_load_f if c_load_f is None else float(c_load_f)
    r_esr = cfg.sweep.r_esr_ohm if r_esr_ohm is None else float(r_esr_ohm)
    rlc_block = _zout_rlc_netlist(cfg, "vout", "0")
    ext_lines: list[str] = []
    if c_load > 0.0:
        if r_esr > 0.0:
            ext_lines.extend(
                [
                    f"Resr vout n_esr {_fmt(r_esr)} noisy=0",
                    f"Cload n_esr 0 {_fmt(c_load)}",
                ]
            )
        else:
            ext_lines.append(f"Cload vout 0 {_fmt(c_load)}")
    ext_block = ("\n".join(ext_lines) + "\n") if ext_lines else ""
    return f"""* configurable_vref ngspice native AC Z_out sweep
{rlc_block}
{ext_block}Itest 0 vout dc 0 ac 1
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


def render_load_step_netlist(
    cfg: VrefConfig,
    *,
    i_step_a: float | None = None,
    c_load_f: float | None = None,
    r_esr_ohm: float | None = None,
    wrdata_name: str = "load_step.wrdata",
) -> str:
    """Render a native ngspice ``.tran`` load-step deck with ``Z_out(s)`` + ``C_LOAD/R_ESR``."""
    i_step = cfg.sweep.load_step_i_a if i_step_a is None else float(i_step_a)
    c_load = cfg.sweep.load_step_c_load_f if c_load_f is None else float(c_load_f)
    r_esr = cfg.sweep.load_step_r_esr_ohm if r_esr_ohm is None else float(r_esr_ohm)
    t_start = cfg.sweep.load_step_t_start_s
    t_edge = max(cfg.sweep.load_step_t_edge_s, 1.0e-12)
    t_fall = t_start + cfg.sweep.load_step_t_pulse_s
    t_stop = cfg.sweep.load_step_duration_s
    t_step = t_stop / max(cfg.sweep.load_step_points - 1, 1)

    temp_terms = temp_spice_expression("temper-T0", cfg)
    line_terms = line_spice_expression("V(vdd)-VDD_NOM", cfg)
    load_terms = load_spice_expression("V(n_i)", cfg)
    src_sub, sink_add = _clamp_expr_block(cfg, "V(n_i)")
    vout_raw = f"V_NOM + V_DRIFT + {temp_terms} {line_terms} {load_terms}{src_sub}{sink_add}"
    vout_core = vout_raw
    if cfg.isc_src_a > 0.0:
        vout_core = f"max(0.0, {vout_core})"
    if cfg.isc_sink_a > 0.0:
        vout_core = f"min(V(vdd), {vout_core})"

    _, r_ac_base = z_out_dc_and_ac_base(cfg)
    wp = 2.0 * math.pi * max(cfg.load_pole_hz, 1.0)
    if r_ac_base > 0.0 and cfg.load_pole_hz > 0.0:
        if cfg.z_out_zero_hz > 0.0:
            wz = 2.0 * math.pi * cfg.z_out_zero_hz
            k_z = (wp / wz) - 1.0
        else:
            k_z = -1.0
    else:
        k_z = 0.0

    if r_ac_base > 0.0 and cfg.load_pole_hz > 0.0 and abs(k_z) > 1.0e-12:
        c_p = 1.0 / wp
        ac_zout_block = (
            "\n".join(
                [
                    f"Gx_drv 0 n_x n_i 0 {_fmt(r_ac_base)}",
                    "Rx_lp n_x 0 1.0 noisy=0",
                    f"Cx_lp n_x 0 {_fmt(c_p)}",
                ]
            )
            + "\n"
        )
        zac_term = f" - ({_fmt(k_z)})*({_fmt(r_ac_base)}*V(n_i) - V(n_x))"
    else:
        ac_zout_block = ""
        zac_term = ""

    ext_lines: list[str] = []
    if c_load > 0.0:
        if r_esr > 0.0:
            ext_lines.extend(
                [
                    f"Resr vout n_esr {_fmt(r_esr)} noisy=0",
                    f"Cload n_esr 0 {_fmt(c_load)}",
                ]
            )
        else:
            ext_lines.append(f"Cload vout 0 {_fmt(c_load)}")
    ext_block = ("\n".join(ext_lines) + "\n") if ext_lines else ""

    pwl_pts = (
        f"0 0 {_fmt(t_start)} 0 {_fmt(t_start + t_edge)} {_fmt(i_step)} "
        f"{_fmt(t_fall)} {_fmt(i_step)} {_fmt(t_fall + t_edge)} 0 {_fmt(t_stop)} 0"
    )
    return f"""* configurable_vref ngspice native load-step transient
{_dc_param_block(cfg)}
Vdd vdd 0 dc {_fmt(cfg.vdd_nom_v)}
Bvdc n_vdc 0 V={{ {vout_core} }}
Bvlim n_vlim 0 V={{ {_vlim_expr(cfg, "V(n_vdc)")} }}
{ac_zout_block}Bkvl n_i 0 I={{ V(vout) - (V(n_vlim){zac_term}) }}
Gout 0 vout n_i 0 1.0
{ext_block}Istep vout 0 pwl({pwl_pts})
.options reltol=1e-7 abstol=1e-12 vntol=1e-9
.temp {_fmt(cfg.t0_c)}
.control
  tran {_fmt(t_step)} {_fmt(t_stop)} 0 {_fmt(t_step)}
  set numdgt=12
  set wr_singlescale
  wrdata {wrdata_name} v(vout)
  quit
.endc
.end
"""


def render_iq_dc_netlist(
    cfg: VrefConfig,
    *,
    sweep_kind: str,
    wrdata_name: str,
) -> str:
    """Render a native ngspice DC sweep for ``IQ(T)`` or ``IQ(Vdd)``."""
    if sweep_kind == "temp":
        start = cfg.sweep.temp_start_c
        stop = cfg.sweep.temp_stop_c
        step = (stop - start) / max(cfg.sweep.temp_points - 1, 1)
        dc_cmd = f"dc temp {_fmt(start)} {_fmt(stop + 1.0e-9 * abs(step))} {_fmt(step)}"
    elif sweep_kind == "vdd":
        start = cfg.vdd_nom_v * cfg.sweep.vdd_scale_start
        stop = cfg.vdd_nom_v * cfg.sweep.vdd_scale_stop
        step = (stop - start) / max(cfg.sweep.vdd_points - 1, 1)
        dc_cmd = f"dc Vdd {_fmt(start)} {_fmt(stop + 1.0e-9 * abs(step))} {_fmt(step)}"
    else:
        raise ValueError(f"Unsupported IQ DC sweep kind: {sweep_kind}")

    iq_expr = (
        "V(n_enact)*max(0.0, IQ_A + IQ_TC*(temper - T0) + IQ_VDD*(V(vdd) - VDD_NOM)) "
        "+ (1.0 - V(n_enact))*IQ_SHDN"
    )
    return f"""* configurable_vref ngspice native IQ DC sweep ({sweep_kind})
{_dc_param_block(cfg)}
Vdd vdd 0 dc {_fmt(cfg.vdd_nom_v)}
Ven en 0 dc {_fmt(cfg.vdd_nom_v)}
Ben_act n_enact 0 V={{ 0.5*(1.0 + tanh((V(en) - V_EN_TH)/0.02)) }}
Biq vdd 0 I={{ {iq_expr} }}
.options reltol=1e-7 abstol=1e-15 vntol=1e-9
.temp {_fmt(cfg.t0_c)}
.control
  {dc_cmd}
  set numdgt=12
  set wr_singlescale
  wrdata {wrdata_name} i(Vdd)
  quit
.endc
.end
"""


def render_iq_en_tran_netlist(
    cfg: VrefConfig,
    *,
    wrdata_name: str = "iq_tran.wrdata",
) -> str:
    """Render a native ngspice dynamic EN toggle (OFF -> ON -> OFF) transient deck."""
    t_on_start, t_edge, t_off_start, t_stop, n_pts = iq_shdn_timing(cfg)
    t_step = t_stop / max(n_pts - 1, 1)
    temp_terms = temp_spice_expression("temper-T0", cfg)
    line_terms = line_spice_expression("V(vdd)-VDD_NOM", cfg)
    v0_core = f"V_NOM + V_DRIFT + {temp_terms} {line_terms}"
    pwl_pts = (
        f"0 0 {_fmt(t_on_start)} 0 {_fmt(t_on_start + t_edge)} {_fmt(cfg.vdd_nom_v)} "
        f"{_fmt(t_off_start)} {_fmt(cfg.vdd_nom_v)} {_fmt(t_off_start + t_edge)} 0 {_fmt(t_stop)} 0"
    )
    en_st_expr = (
        "(V(n_en_st) - V(n_enact))*1e-9 / "
        "(V(n_enact)*TAU_START + (1.0 - V(n_enact))*TAU_SHDN)"
    )
    alpha_cl = "min(1.0, max(0.0, V(n_en_st)))"
    vout_expr = f"V(n_vlim)*{alpha_cl} + V_INIT*(1.0 - {alpha_cl})"
    iq_expr = (
        "V(n_enact)*max(0.0, IQ_A + IQ_TC*(temper - T0) + IQ_VDD*(V(vdd) - VDD_NOM)) "
        "+ (1.0 - V(n_enact))*IQ_SHDN"
    )
    return f"""* configurable_vref ngspice native dynamic EN toggle transient
{_dc_param_block(cfg)}
Vdd vdd 0 dc {_fmt(cfg.vdd_nom_v)}
Ven en 0 pwl({pwl_pts})
Ben_act n_enact 0 V={{ 0.5*(1.0 + tanh((V(en) - V_EN_TH)/0.02)) }}
Cen_st n_en_st 0 1e-9
Ben_st n_en_st 0 I={{ {en_st_expr} }}
Bvdc n_vdc 0 V={{ {v0_core} }}
Bvlim n_vlim 0 V={{ {_vlim_expr(cfg, "V(n_vdc)")} }}
Bvout vout 0 V={{ {vout_expr} }}
Rload vout 0 1e12 noisy=0
Biq vdd 0 I={{ {iq_expr} }}
.options reltol=1e-7 abstol=1e-15 vntol=1e-9
.temp {_fmt(cfg.t0_c)}
.control
  tran {_fmt(t_step)} {_fmt(t_stop)} 0 {_fmt(t_step)}
  set numdgt=12
  set wr_singlescale
  wrdata {wrdata_name} v(en) v(vout) i(Vdd)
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
    """Run native ngspice AC PSRR + DC transfer sweep and parse wrdata outputs."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "psrr.wrdata"
    dc_wrdata_name = "psrr_dc.wrdata"
    dc_path = work_dir / dc_wrdata_name
    if dc_path.exists():
        dc_path.unlink()
    netlist = render_psrr_netlist(
        cfg, wrdata_name=wrdata_name, dc_wrdata_name=dc_wrdata_name
    )
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="psrr", wrdata_name=wrdata_name
    )
    freq_hz, vout_ac = read_ngspice_wrdata_complex(wrdata_path)
    dc_db: float | None = None
    if dc_path.is_file():
        _, dc_vals = read_ngspice_wrdata_real(dc_path)
        dc_db = psrr_db_from_scalar(float(dc_vals[-1]))
    return build_psrr_result(
        cfg,
        freq_hz,
        psrr_db_from_transfer(vout_ac),
        psrr_dc_db=dc_db,
        source="ngspice",
    )


def simulate_noise_ngspice(cfg: VrefConfig, output_dir: Path) -> NoiseSimulationResult:
    """Run native ngspice ``.noise`` analysis and parse ``noise.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "noise.wrdata"
    netlist = render_noise_netlist(cfg, wrdata_name=wrdata_name)
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="noise", wrdata_name=wrdata_name
    )
    freq_hz, en = read_ngspice_wrdata_real(wrdata_path)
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


def simulate_zout_ngspice(
    cfg: VrefConfig,
    output_dir: Path,
    *,
    c_load_f: float | None = None,
    r_esr_ohm: float | None = None,
) -> ZoutResult:
    """Run native ngspice AC output impedance sweep and parse ``zout.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "zout.wrdata"
    netlist = render_zout_netlist(
        cfg, c_load_f=c_load_f, r_esr_ohm=r_esr_ohm, wrdata_name=wrdata_name
    )
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="zout", wrdata_name=wrdata_name
    )
    freq_hz, z_ac = read_ngspice_wrdata_complex(wrdata_path)
    return build_zout_result(
        cfg,
        freq_hz,
        z_ac,
        c_load_f=c_load_f,
        r_esr_ohm=r_esr_ohm,
        source="ngspice",
    )


def simulate_load_step_ngspice(
    cfg: VrefConfig,
    output_dir: Path,
    *,
    i_step_a: float | None = None,
    c_load_f: float | None = None,
    r_esr_ohm: float | None = None,
) -> LoadStepResult:
    """Run native ngspice load-step transient and parse ``load_step.wrdata``."""
    work_dir = output_dir / "logs" / "ngspice"
    wrdata_name = "load_step.wrdata"
    netlist = render_load_step_netlist(
        cfg,
        i_step_a=i_step_a,
        c_load_f=c_load_f,
        r_esr_ohm=r_esr_ohm,
        wrdata_name=wrdata_name,
    )
    wrdata_path, _ = run_ngspice_netlist(
        netlist, work_dir=work_dir, stem="load_step", wrdata_name=wrdata_name
    )
    time_s, vout_v = read_ngspice_wrdata_real(wrdata_path)
    return build_load_step_result(
        cfg,
        time_s,
        vout_v,
        i_step_a=i_step_a,
        c_load_f=c_load_f,
        r_esr_ohm=r_esr_ohm,
        source="ngspice",
    )


def simulate_iq_shdn_ngspice(cfg: VrefConfig, output_dir: Path) -> IqShdnResult:
    """Run native ngspice IQ(T), IQ(Vdd), and dynamic EN toggle benches."""
    work_dir = output_dir / "logs" / "ngspice"

    temp_wr = "iq_temp.wrdata"
    temp_path, _ = run_ngspice_netlist(
        render_iq_dc_netlist(cfg, sweep_kind="temp", wrdata_name=temp_wr),
        work_dir=work_dir,
        stem="iq_temp",
        wrdata_name=temp_wr,
    )
    temp_c, raw_i_temp = read_ngspice_wrdata_real(temp_path)
    iq_vs_temp = -raw_i_temp

    vdd_wr = "iq_vdd.wrdata"
    vdd_path, _ = run_ngspice_netlist(
        render_iq_dc_netlist(cfg, sweep_kind="vdd", wrdata_name=vdd_wr),
        work_dir=work_dir,
        stem="iq_vdd",
        wrdata_name=vdd_wr,
    )
    vdd_v, raw_i_vdd = read_ngspice_wrdata_real(vdd_path)
    iq_vs_vdd = -raw_i_vdd

    tran_wr = "iq_tran.wrdata"
    tran_path, _ = run_ngspice_netlist(
        render_iq_en_tran_netlist(cfg, wrdata_name=tran_wr),
        work_dir=work_dir,
        stem="iq_tran",
        wrdata_name=tran_wr,
    )
    time_s, sigs = read_ngspice_wrdata_multi(tran_path, num_signals=3)
    ven_v, vout_v, raw_idd = sigs[0], sigs[1], sigs[2]
    idd_a = -raw_idd

    return build_iq_shdn_result(
        cfg,
        temp_c=temp_c,
        iq_vs_temp_a=iq_vs_temp,
        vdd_v=vdd_v,
        iq_vs_vdd_a=iq_vs_vdd,
        time_s=time_s,
        ven_v=ven_v,
        vout_v=vout_v,
        idd_a=idd_a,
        source="ngspice",
    )
