"""True zero-replay Cadence Spectre Verilog-A engine with automatic ahdlSimDB cleanup."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

from vref_model.config import VrefConfig
from vref_model.dropout import DropoutResult, build_dropout_result
from vref_model.io import (
    extract_psf_complex_trace,
    extract_psf_real_trace,
    package_root,
)
from vref_model.iq_shdn import IqShdnResult, build_iq_shdn_result, iq_shdn_timing
from vref_model.line_reg import LineRegResult, build_line_reg_result
from vref_model.load_reg import LoadRegResult, build_load_reg_result
from vref_model.load_step import LoadStepResult, build_load_step_result
from vref_model.noise import NoiseSimulationResult, build_noise_result
from vref_model.nonlinearity import (
    VERILOGA_MAX_LINE_ORDER,
    VERILOGA_MAX_LOAD_ORDER,
    VERILOGA_MAX_TEMP_ORDER,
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

DEFAULT_SPECTRE_TIMEOUT_S = 60.0


class SpectreNotFoundError(RuntimeError):
    """Raised when Cadence Spectre is not available."""


def find_spectre_executable() -> str:
    """Return Spectre binary path or raise :class:`SpectreNotFoundError`."""
    for candidate in (
        shutil.which("spectre"),
        "/eda/cadence/SPECTRE241/tools/bin/spectre",
        "/eda/cadence/SPECTRE231/tools/bin/spectre",
    ):
        if candidate and Path(candidate).is_file():
            return candidate
    raise SpectreNotFoundError("Cadence Spectre not found on PATH.")


def _spectre_env() -> dict[str, str]:
    """Return subprocess environment with Cadence license when available."""
    env = os.environ.copy()
    if "LM_LICENSE_FILE" not in env and "CDS_LIC_FILE" not in env:
        lic = Path("/eda/cadence/license.dat")
        if lic.is_file():
            env["LM_LICENSE_FILE"] = str(lic)
            env["CDS_LIC_FILE"] = str(lic)
    return env


def _fmt(value: float) -> str:
    """Format a float with full Spectre precision."""
    return f"{value:.12g}"


def veriloga_source_path() -> Path:
    """Return the absolute path to ``veriloga/configurable_vref.va``."""
    return (package_root() / "veriloga" / "configurable_vref.va").resolve()


def veriloga_ext_source_path() -> Path:
    """Return the absolute path to ``veriloga/configurable_vref_ext.va``."""
    return (package_root() / "veriloga" / "configurable_vref_ext.va").resolve()


def cleanup_ahdl_sim_db(work_dir: Path) -> int:
    """Remove all ``*ahdlSimDB*`` directories or files under ``work_dir``."""
    removed = 0
    if not work_dir.is_dir():
        return 0
    for item in list(work_dir.rglob("*ahdlSimDB*")):
        if not item.exists():
            continue
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
            removed += 1
        elif item.is_file():
            item.unlink(missing_ok=True)
            removed += 1
    return removed


def _poly_param_lines(
    prefix: str,
    unit: str,
    *,
    quad: float,
    poly: tuple[float, ...],
    max_order: int,
    uppercase: bool = False,
) -> str:
    """Render Spectre polynomial parameter lines for orders 2 through ``max_order``."""
    p = prefix.upper() if uppercase else prefix.lower()
    u = unit.upper() if uppercase else unit.lower()
    sep = "_V_PER_" if uppercase else "_v_per_"
    lines = [f"+ {p}2{sep}{u}2={_fmt(quad)}"]
    for order in range(3, max_order + 1):
        idx = order - 3
        value = poly[idx] if idx < len(poly) else 0.0
        lines.append(f"+ {p}{order}{sep}{u}{order}={_fmt(value)}")
    return "\n".join(lines)


def _tc_poly_param_lines(cfg: VrefConfig, *, uppercase: bool = False) -> str:
    """Render Spectre TC3..TC6 parameter lines from config."""
    p = "TC" if uppercase else "tc"
    sep = "_V_PER_C" if uppercase else "_v_per_c"
    lines: list[str] = []
    for order in range(3, VERILOGA_MAX_TEMP_ORDER + 1):
        idx = order - 3
        value = cfg.tc_poly_v[idx] if idx < len(cfg.tc_poly_v) else 0.0
        lines.append(f"+ {p}{order}{sep}{order}={_fmt(value)}")
    return "\n".join(lines)


def render_spectre_include(cfg: VrefConfig) -> str:
    """Render Spectre parameter include block for ``configurable_vref``."""
    tc_poly_block = _tc_poly_param_lines(cfg, uppercase=False)
    line_poly_block = _poly_param_lines(
        "line",
        "v",
        quad=cfg.line_reg2_v_per_v2,
        poly=cfg.line_reg_poly_v,
        max_order=VERILOGA_MAX_LINE_ORDER,
        uppercase=False,
    )
    load_poly_block = _poly_param_lines(
        "load",
        "a",
        quad=cfg.load_reg2_v_per_a2,
        poly=cfg.load_reg_poly_v,
        max_order=VERILOGA_MAX_LOAD_ORDER,
        uppercase=False,
    )
    return f"""parameters v_nom_v={_fmt(cfg.v_nom_v)}
+ offset_frac={_fmt(cfg.offset_frac)}
+ tc1_ppm_per_c={_fmt(cfg.tc1_ppm_per_c)}
+ tc2_v_per_c2={_fmt(cfg.tc2_v_per_c2)}
{tc_poly_block}
+ t0_c={_fmt(cfg.t0_c)}
+ line_reg_v_per_v={_fmt(cfg.line_reg_v_per_v)}
{line_poly_block}
+ load_reg_v_per_a={_fmt(cfg.load_reg_v_per_a)}
+ load_reg_sink_v_per_a={_fmt(cfg.load_reg_sink_v_per_a)}
{load_poly_block}
+ isc_src_a={_fmt(cfg.isc_src_a)}
+ isc_sink_a={_fmt(cfg.isc_sink_a)}
+ psrr_dc_db={_fmt(cfg.psrr_dc_db)}
+ line_pole_hz={_fmt(cfg.line_pole_hz)}
+ psrr_zero_hz={_fmt(cfg.psrr_zero_hz)}
+ psrr_order={int(cfg.psrr_order)}
+ line_psrr_split_hz={_fmt(cfg.line_psrr_split_hz)}
+ iq_a={_fmt(cfg.iq_a)}
+ iq_tc_a_per_c={_fmt(cfg.iq_tc_a_per_c)}
+ iq_vdd_a_per_v={_fmt(cfg.iq_vdd_a_per_v)}
+ iq_shdn_a={_fmt(cfg.iq_shdn_a)}
+ r_out_ohm={_fmt(cfg.r_out_ohm)}
+ load_pole_hz={_fmt(cfg.load_pole_hz)}
+ z_out_zero_hz={_fmt(cfg.z_out_zero_hz)}
+ vdd_nom_v={_fmt(cfg.vdd_nom_v)}
+ vdd_min_v={_fmt(cfg.vdd_min_v)}
+ v_headroom_v={_fmt(cfg.v_headroom_v)}
+ v_dropout_smooth_v={_fmt(cfg.v_dropout_smooth_v)}
+ tau_start_s={_fmt(cfg.tau_start_s)}
+ tau_shdn_s={_fmt(cfg.tau_shdn_s)}
+ v_en_th_v={_fmt(cfg.v_en_th_v)}
+ enable_dynamic_en={1 if cfg.enable_dynamic_en else 0}
+ v_init_v={_fmt(cfg.v_init_v)}
+ thermal_hyst_ppm={_fmt(cfg.thermal_hyst_ppm)}
+ thermal_hyst_dir={_fmt(cfg.thermal_hyst_dir)}
+ ltd_ppm_per_sqrt_khr={_fmt(cfg.ltd_ppm_per_sqrt_khr)}
+ operating_hours={_fmt(cfg.operating_hours)}
+ en_white_v_per_sqrt_hz={_fmt(cfg.noise.en_white_v_per_sqrt_hz)}
+ en_flicker_1hz_v_per_sqrt_hz={_fmt(cfg.noise.en_flicker_1hz_v_per_sqrt_hz)}
+ en_flicker_ef={_fmt(cfg.noise.en_flicker_ef)}
+ en_peak_gain={_fmt(cfg.noise.en_peak_gain)}
+ en_peak_f0_hz={_fmt(cfg.noise.en_peak_f0_hz)}
+ en_peak_q={_fmt(cfg.noise.en_peak_q)}
+ en_lp_pole_hz={_fmt(cfg.noise.en_lp_pole_hz)}
+ enable_noise={1 if cfg.noise.enabled else 0}
"""


def _instance_param_block(cfg: VrefConfig) -> str:
    """Render Spectre instance parameters for ``configurable_vref``."""
    tc_poly = _tc_poly_param_lines(cfg, uppercase=True)
    line_poly = _poly_param_lines(
        "line",
        "v",
        quad=cfg.line_reg2_v_per_v2,
        poly=cfg.line_reg_poly_v,
        max_order=VERILOGA_MAX_LINE_ORDER,
        uppercase=True,
    )
    load_poly = _poly_param_lines(
        "load",
        "a",
        quad=cfg.load_reg2_v_per_a2,
        poly=cfg.load_reg_poly_v,
        max_order=VERILOGA_MAX_LOAD_ORDER,
        uppercase=True,
    )
    return "\n".join(
        [
            f"+ V_NOM_V={_fmt(cfg.v_nom_v)}",
            f"+ OFFSET_FRAC={_fmt(cfg.offset_frac)}",
            f"+ TC1_PPM_PER_C={_fmt(cfg.tc1_ppm_per_c)}",
            f"+ TC2_V_PER_C2={_fmt(cfg.tc2_v_per_c2)}",
            tc_poly,
            f"+ T0_C={_fmt(cfg.t0_c)}",
            f"+ LINE_REG_V_PER_V={_fmt(cfg.line_reg_v_per_v)}",
            line_poly,
            f"+ LOAD_REG_V_PER_A={_fmt(cfg.load_reg_v_per_a)}",
            f"+ LOAD_REG_SINK_V_PER_A={_fmt(cfg.load_reg_sink_v_per_a)}",
            load_poly,
            f"+ ISC_SRC_A={_fmt(cfg.isc_src_a)}",
            f"+ ISC_SINK_A={_fmt(cfg.isc_sink_a)}",
            f"+ PSRR_DC_DB={_fmt(cfg.psrr_dc_db)}",
            f"+ LINE_POLE_HZ={_fmt(cfg.line_pole_hz)}",
            f"+ PSRR_ZERO_HZ={_fmt(cfg.psrr_zero_hz)}",
            f"+ PSRR_ORDER={int(cfg.psrr_order)}",
            f"+ LINE_PSRR_SPLIT_HZ={_fmt(cfg.line_psrr_split_hz)}",
            f"+ IQ_A={_fmt(cfg.iq_a)}",
            f"+ IQ_TC_A_PER_C={_fmt(cfg.iq_tc_a_per_c)}",
            f"+ IQ_VDD_A_PER_V={_fmt(cfg.iq_vdd_a_per_v)}",
            f"+ IQ_SHDN_A={_fmt(cfg.iq_shdn_a)}",
            f"+ R_OUT_OHM={_fmt(cfg.r_out_ohm)}",
            f"+ LOAD_POLE_HZ={_fmt(cfg.load_pole_hz)}",
            f"+ Z_OUT_ZERO_HZ={_fmt(cfg.z_out_zero_hz)}",
            f"+ VDD_NOM_V={_fmt(cfg.vdd_nom_v)}",
            f"+ VDD_MIN_V={_fmt(cfg.vdd_min_v)}",
            f"+ V_HEADROOM_V={_fmt(cfg.v_headroom_v)}",
            f"+ V_DROPOUT_SMOOTH_V={_fmt(cfg.v_dropout_smooth_v)}",
            f"+ TAU_START_S={_fmt(cfg.tau_start_s)}",
            f"+ TAU_SHDN_S={_fmt(cfg.tau_shdn_s)}",
            f"+ V_EN_TH_V={_fmt(cfg.v_en_th_v)}",
            f"+ ENABLE_DYNAMIC_EN={1.0 if cfg.enable_dynamic_en else 0.0}",
            f"+ V_INIT_V={_fmt(cfg.v_init_v)}",
            f"+ THERMAL_HYST_PPM={_fmt(cfg.thermal_hyst_ppm)}",
            f"+ THERMAL_HYST_DIR={_fmt(cfg.thermal_hyst_dir)}",
            f"+ LTD_PPM_PER_SQRT_KHR={_fmt(cfg.ltd_ppm_per_sqrt_khr)}",
            f"+ OPERATING_HOURS={_fmt(cfg.operating_hours)}",
            f"+ EN_WHITE_V_PER_SQRT_HZ={_fmt(cfg.noise.en_white_v_per_sqrt_hz)}",
            f"+ EN_FLICKER_1HZ_V_PER_SQRT_HZ={_fmt(cfg.noise.en_flicker_1hz_v_per_sqrt_hz)}",
            f"+ EN_FLICKER_EF={_fmt(cfg.noise.en_flicker_ef)}",
            f"+ EN_PEAK_GAIN={_fmt(cfg.noise.en_peak_gain)}",
            f"+ EN_PEAK_F0_HZ={_fmt(cfg.noise.en_peak_f0_hz)}",
            f"+ EN_PEAK_Q={_fmt(cfg.noise.en_peak_q)}",
            f"+ EN_LP_POLE_HZ={_fmt(cfg.noise.en_lp_pole_hz)}",
            f"+ ENABLE_NOISE={1.0 if cfg.noise.enabled else 0.0}",
        ]
    )


def _instance_param_block_ext(cfg: VrefConfig) -> str:
    """Render Spectre instance parameters for 7-pin ``configurable_vref_ext``."""
    return "\n".join(
        [
            _instance_param_block(cfg),
            f"+ V_TEMP_T0_V={_fmt(cfg.v_temp_t0_v)}",
            f"+ V_TEMP_TC_V_PER_C={_fmt(cfg.v_temp_tc_v_per_c)}",
            f"+ R_TEMP_OHM={_fmt(cfg.r_temp_ohm)}",
            f"+ R_TRIM_OHM={_fmt(cfg.r_trim_ohm)}",
            f"+ V_TRIM_NOM_V={_fmt(cfg.v_trim_nom_v)}",
            f"+ TRIM_SENS_V_PER_V={_fmt(cfg.trim_sens_v_per_v)}",
            f"+ TRIM_MAX_FRAC={_fmt(cfg.trim_max_frac)}",
            f"+ R_NR_OHM={_fmt(cfg.r_nr_ohm)}",
        ]
    )


def copy_veriloga(output_dir: Path) -> Path:
    """Copy Verilog-A source into output logs directory."""
    src = veriloga_source_path()
    dst = output_dir / "logs" / "netlists" / "configurable_vref.va"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    return dst


def _ext_load_spectre_lines(c_load_f: float, r_esr_ohm: float) -> str:
    """Return Spectre external ``C_LOAD + R_ESR`` lines connected to ``vout``."""
    if c_load_f <= 0.0:
        return ""
    if r_esr_ohm > 0.0:
        return (
            f"Resr (vout n_esr) resistor r={_fmt(r_esr_ohm)}\n"
            f"Cload (n_esr 0) capacitor c={_fmt(c_load_f)}\n"
        )
    return f"Cload (vout 0) capacitor c={_fmt(c_load_f)}\n"


def render_spectre_deck(
    cfg: VrefConfig,
    *,
    bench: str,
    va_path: Path | None = None,
    c_load_f: float | None = None,
    r_esr_ohm: float | None = None,
    i_step_a: float | None = None,
) -> str:
    """Render a self-contained Spectre deck for any Series characterization bench."""
    va = veriloga_source_path() if va_path is None else va_path.resolve()
    inst = f"I_vref (vout vdd 0 en) configurable_vref\n{_instance_param_block(cfg)}"
    header = (
        f"// configurable_vref Spectre {bench} bench\n"
        f"simulator lang=spectre\n"
        f"global 0\n"
        f'ahdl_include "{va}"\n'
        f"opts options temp={_fmt(cfg.t0_c)} tnom={_fmt(cfg.t0_c)}\n"
    )

    if bench == "temp_sweep":
        return (
            header
            + f"Vdd (vdd 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + inst
            + "\n"
            + "save vout\n"
            + "saveOptions options save=selected\n"
            + f"dc1 dc param=temp start={_fmt(cfg.sweep.temp_start_c)} "
            + f"stop={_fmt(cfg.sweep.temp_stop_c)} lin={int(cfg.sweep.temp_points)}\n"
        )

    if bench == "line_reg":
        v_start = cfg.vdd_nom_v * cfg.sweep.vdd_scale_start
        v_stop = cfg.vdd_nom_v * cfg.sweep.vdd_scale_stop
        return (
            header
            + f"parameters vdd_sweep={_fmt(cfg.vdd_nom_v)}\n"
            + "Vdd (vdd 0) vsource dc=vdd_sweep\n"
            + f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + inst
            + "\n"
            + "save vout\n"
            + "saveOptions options save=selected\n"
            + f"dc1 dc param=vdd_sweep start={_fmt(v_start)} stop={_fmt(v_stop)} "
            + f"lin={int(cfg.sweep.vdd_points)}\n"
        )

    if bench == "load_reg":
        return (
            header
            + "parameters iload_sweep=0\n"
            + f"Vdd (vdd 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + inst
            + "\n"
            + "Iload (vout 0) isource dc=iload_sweep\n"
            + "save vout\n"
            + "saveOptions options save=selected\n"
            + f"dc1 dc param=iload_sweep start=0 stop={_fmt(cfg.sweep.i_load_max_a)} "
            + f"lin={int(cfg.sweep.i_load_points)}\n"
        )

    if bench == "dropout_sweep":
        v_start = cfg.vdd_nom_v * cfg.sweep.vdd_dropout_start_scale
        v_stop = cfg.vdd_nom_v * cfg.sweep.vdd_dropout_stop_scale
        return (
            header
            + f"parameters vdd_sweep={_fmt(cfg.vdd_nom_v)}\n"
            + "Vdd (vdd 0) vsource dc=vdd_sweep\n"
            + f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + inst
            + "\n"
            + "save vout\n"
            + "saveOptions options save=selected\n"
            + f"dc1 dc param=vdd_sweep start={_fmt(v_start)} stop={_fmt(v_stop)} "
            + f"lin={int(cfg.sweep.vdd_dropout_points)}\n"
        )

    if bench == "psrr":
        return (
            header
            + f"Vdd (vdd 0) vsource dc={_fmt(cfg.vdd_nom_v)} mag=1.0\n"
            + f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + inst
            + "\n"
            + "save vout\n"
            + "saveOptions options save=selected\n"
            + f"ac1 ac start={_fmt(cfg.sweep.f_start_hz)} stop={_fmt(cfg.sweep.f_stop_hz)} "
            + f"dec={int(cfg.sweep.points_per_decade)}\n"
            + "xf1 (vout 0) xf freq=0\n"
        )

    if bench == "noise":
        return (
            header
            + f"Vdd (vdd 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + inst
            + "\n"
            + f"noise1 (vout 0) noise start={_fmt(cfg.sweep.f_start_hz)} "
            + f"stop={_fmt(cfg.sweep.f_stop_hz)} dec={int(cfg.sweep.points_per_decade)}\n"
        )

    if bench == "startup":
        t_stop = cfg.sweep.startup_duration_s
        t_maxstep = t_stop / max(cfg.sweep.startup_points - 1, 1)
        ven_line = (
            f"Ven (en 0) vsource type=pwl wave=[0 0 1e-12 {_fmt(cfg.vdd_nom_v)}]\n"
            if cfg.enable_dynamic_en
            else f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
        )
        return (
            header
            + f"Vdd (vdd 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + ven_line
            + inst
            + "\n"
            + "save vout\n"
            + "saveOptions options save=selected\n"
            + f"tran1 tran stop={_fmt(t_stop)} maxstep={_fmt(t_maxstep)} errpreset=moderate\n"
        )

    if bench == "zout":
        c_load = cfg.sweep.c_load_f if c_load_f is None else float(c_load_f)
        r_esr = cfg.sweep.r_esr_ohm if r_esr_ohm is None else float(r_esr_ohm)
        return (
            header
            + f"Vdd (vdd 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + inst
            + "\n"
            + _ext_load_spectre_lines(c_load, r_esr)
            + "Itest (vout 0) isource dc=0 mag=-1.0\n"
            + "save vout\n"
            + "saveOptions options save=selected\n"
            + f"ac1 ac start={_fmt(cfg.sweep.f_start_hz)} stop={_fmt(cfg.sweep.f_stop_hz)} "
            + f"dec={int(cfg.sweep.points_per_decade)}\n"
        )

    if bench == "load_step":
        # Dynamic EN=1 keeps alpha=1 at DC operating point so startup does not interfere
        cfg_ls = replace(cfg, enable_dynamic_en=True)
        inst_ls = f"I_vref (vout vdd 0 en) configurable_vref\n{_instance_param_block(cfg_ls)}"
        i_step = cfg.sweep.load_step_i_a if i_step_a is None else float(i_step_a)
        c_load = cfg.sweep.load_step_c_load_f if c_load_f is None else float(c_load_f)
        r_esr = cfg.sweep.load_step_r_esr_ohm if r_esr_ohm is None else float(r_esr_ohm)
        t_start = cfg.sweep.load_step_t_start_s
        t_edge = max(cfg.sweep.load_step_t_edge_s, 1.0e-12)
        t_fall = t_start + cfg.sweep.load_step_t_pulse_s
        t_stop = cfg.sweep.load_step_duration_s
        t_maxstep = t_stop / max(cfg.sweep.load_step_points - 1, 1)
        wave = (
            f"[0 0 {_fmt(t_start)} 0 {_fmt(t_start + t_edge)} {_fmt(i_step)} "
            f"{_fmt(t_fall)} {_fmt(i_step)} {_fmt(t_fall + t_edge)} 0 {_fmt(t_stop)} 0]"
        )
        return (
            header
            + f"Vdd (vdd 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + inst_ls
            + "\n"
            + _ext_load_spectre_lines(c_load, r_esr)
            + f"Istep (vout 0) isource type=pwl wave={wave}\n"
            + "save vout\n"
            + "saveOptions options save=selected\n"
            + f"tran1 tran stop={_fmt(t_stop)} maxstep={_fmt(t_maxstep)} errpreset=moderate\n"
        )

    if bench == "iq_dc":
        v_start = cfg.vdd_nom_v * cfg.sweep.vdd_scale_start
        v_stop = cfg.vdd_nom_v * cfg.sweep.vdd_scale_stop
        return (
            header
            + f"parameters vdd_sweep={_fmt(cfg.vdd_nom_v)}\n"
            + "Vdd (vdd 0) vsource dc=vdd_sweep\n"
            + f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + inst
            + "\n"
            + "save Vdd:p\n"
            + "saveOptions options save=selected\n"
            + f"dc_temp dc param=temp start={_fmt(cfg.sweep.temp_start_c)} "
            + f"stop={_fmt(cfg.sweep.temp_stop_c)} lin={int(cfg.sweep.temp_points)}\n"
            + f"dc_vdd dc param=vdd_sweep start={_fmt(v_start)} stop={_fmt(v_stop)} "
            + f"lin={int(cfg.sweep.vdd_points)}\n"
        )

    if bench == "iq_tran":
        cfg_dyn = replace(cfg, enable_dynamic_en=True)
        inst_dyn = f"I_vref (vout vdd 0 en) configurable_vref\n{_instance_param_block(cfg_dyn)}"
        t_on_start, t_edge, t_off_start, t_stop, n_pts = iq_shdn_timing(cfg)
        t_maxstep = t_stop / max(n_pts - 1, 1)
        wave = (
            f"[0 0 {_fmt(t_on_start)} 0 {_fmt(t_on_start + t_edge)} {_fmt(cfg.vdd_nom_v)} "
            f"{_fmt(t_off_start)} {_fmt(cfg.vdd_nom_v)} "
            f"{_fmt(t_off_start + t_edge)} 0 {_fmt(t_stop)} 0]"
        )
        return (
            header
            + f"Vdd (vdd 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + f"Ven (en 0) vsource type=pwl wave={wave}\n"
            + inst_dyn
            + "\n"
            + "save vout en Vdd:p\n"
            + "saveOptions options save=selected\n"
            + f"tran1 tran stop={_fmt(t_stop)} maxstep={_fmt(t_maxstep)} errpreset=moderate\n"
        )

    raise ValueError(f"Unsupported Spectre bench: {bench}")


def _resolve_psf_file(raw_dir: Path, candidates: tuple[str, ...]) -> Path:
    """Locate the PSFASCII output file inside ``raw_dir``."""
    for name in candidates:
        path = raw_dir / name
        if path.is_file():
            return path
    for ext in (".dc", ".ac", ".noise", ".tran"):
        found = sorted(raw_dir.glob(f"*{ext}"))
        if found:
            return found[0]
    raise FileNotFoundError(f"No PSFASCII data file found in {raw_dir}")


def run_spectre_deck(
    deck: str,
    *,
    work_dir: Path,
    stem: str,
    timeout_s: float = DEFAULT_SPECTRE_TIMEOUT_S,
) -> tuple[Path, Path]:
    """Execute Spectre with ``-format psfascii``, ``check=True``, and auto-clean ``ahdlSimDB``."""
    work_dir.mkdir(parents=True, exist_ok=True)
    netlist_path = work_dir / f"{stem}.scs"
    raw_dir = work_dir / f"{stem}.raw"
    log_path = work_dir / f"{stem}.log"
    if raw_dir.exists():
        shutil.rmtree(raw_dir, ignore_errors=True)
    netlist_path.write_text(deck, encoding="utf-8")

    exe = find_spectre_executable()
    try:
        subprocess.run(
            [
                exe,
                netlist_path.name,
                "+mt=1",
                "-format",
                "psfascii",
                "-raw",
                raw_dir.name,
                "+log",
                log_path.name,
            ],
            cwd=work_dir,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=True,
            env=_spectre_env(),
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Spectre exited with code {exc.returncode}; see {log_path}"
        ) from exc
    finally:
        cleanup_ahdl_sim_db(work_dir)

    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Spectre did not produce {raw_dir}; see {log_path}")
    return raw_dir, log_path


def simulate_temp_sweep_spectre(cfg: VrefConfig, output_dir: Path) -> TempSweepResult:
    """Run Spectre Verilog-A DC temperature sweep and parse ``dc1.dc``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="temp_sweep")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="temp_sweep")
    psf = _resolve_psf_file(raw_dir, ("dc1.dc",))
    temp_c, vout_v = extract_psf_real_trace(psf, sweep_key="temp", signal_key="vout")
    return build_temp_sweep_result(cfg, temp_c, vout_v, source="spectre")


def simulate_line_reg_spectre(cfg: VrefConfig, output_dir: Path) -> LineRegResult:
    """Run Spectre Verilog-A DC line regulation sweep and parse ``dc1.dc``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="line_reg")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="line_reg")
    psf = _resolve_psf_file(raw_dir, ("dc1.dc",))
    vdd_v, vout_v = extract_psf_real_trace(psf, sweep_key="vdd_sweep", signal_key="vout")
    return build_line_reg_result(cfg, vdd_v, vout_v, source="spectre")


def simulate_load_reg_spectre(cfg: VrefConfig, output_dir: Path) -> LoadRegResult:
    """Run Spectre Verilog-A DC load regulation sweep and parse ``dc1.dc``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="load_reg")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="load_reg")
    psf = _resolve_psf_file(raw_dir, ("dc1.dc",))
    iload_a, vout_v = extract_psf_real_trace(psf, sweep_key="iload_sweep", signal_key="vout")
    return build_load_reg_result(cfg, iload_a, vout_v, source="spectre")


def simulate_dropout_spectre(cfg: VrefConfig, output_dir: Path) -> DropoutResult:
    """Run Spectre Verilog-A DC dropout sweep and parse ``dc1.dc``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="dropout_sweep")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="dropout_sweep")
    psf = _resolve_psf_file(raw_dir, ("dc1.dc",))
    vdd_v, vout_v = extract_psf_real_trace(psf, sweep_key="vdd_sweep", signal_key="vout")
    return build_dropout_result(cfg, vdd_v, vout_v, source="spectre")


def simulate_psrr_spectre(cfg: VrefConfig, output_dir: Path) -> PsrrSimulationResult:
    """Run Spectre Verilog-A AC PSRR + DC XF sweep and parse ``ac1.ac`` / ``xf1.xf``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="psrr")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="psrr")
    psf = _resolve_psf_file(raw_dir, ("ac1.ac",))
    freq_hz, vout_ac = extract_psf_complex_trace(psf, sweep_key="freq", signal_key="vout")
    dc_db: float | None = None
    xf_psf = raw_dir / "xf1.xf"
    if xf_psf.is_file():
        _, vdd_xf = extract_psf_complex_trace(xf_psf, sweep_key="freq", signal_key="Vdd")
        dc_db = psrr_db_from_scalar(complex(vdd_xf[0]))
    return build_psrr_result(
        cfg,
        freq_hz,
        psrr_db_from_transfer(vout_ac),
        psrr_dc_db=dc_db,
        source="spectre",
    )


def simulate_noise_spectre(cfg: VrefConfig, output_dir: Path) -> NoiseSimulationResult:
    """Run Spectre Verilog-A noise sweep and parse ``noise1.noise``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="noise")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="noise")
    psf = _resolve_psf_file(raw_dir, ("noise1.noise", "noise1.noi"))
    freq_hz, en = extract_psf_real_trace(psf, sweep_key="freq", signal_key="out")
    return build_noise_result(cfg, freq_hz, en, source="spectre")


def simulate_startup_spectre(cfg: VrefConfig, output_dir: Path) -> StartupResult:
    """Run Spectre Verilog-A startup transient and parse ``tran1.tran``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="startup")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="startup")
    psf = _resolve_psf_file(raw_dir, ("tran1.tran.tran", "tran1.tran"))
    time_s, vout_v = extract_psf_real_trace(psf, sweep_key="time", signal_key="vout")
    return build_startup_result(cfg, time_s, vout_v, source="spectre")


def simulate_zout_spectre(
    cfg: VrefConfig,
    output_dir: Path,
    *,
    c_load_f: float | None = None,
    r_esr_ohm: float | None = None,
) -> ZoutResult:
    """Run Spectre Verilog-A AC closed-loop output impedance sweep."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="zout", c_load_f=c_load_f, r_esr_ohm=r_esr_ohm)
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="zout")
    psf = _resolve_psf_file(raw_dir, ("ac1.ac",))
    freq_hz, z_ac = extract_psf_complex_trace(psf, sweep_key="freq", signal_key="vout")
    return build_zout_result(
        cfg,
        freq_hz,
        z_ac,
        c_load_f=c_load_f,
        r_esr_ohm=r_esr_ohm,
        source="spectre",
    )


def simulate_load_step_spectre(
    cfg: VrefConfig,
    output_dir: Path,
    *,
    i_step_a: float | None = None,
    c_load_f: float | None = None,
    r_esr_ohm: float | None = None,
) -> LoadStepResult:
    """Run Spectre Verilog-A load-step transient."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(
        cfg,
        bench="load_step",
        i_step_a=i_step_a,
        c_load_f=c_load_f,
        r_esr_ohm=r_esr_ohm,
    )
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="load_step")
    psf = _resolve_psf_file(raw_dir, ("tran1.tran.tran", "tran1.tran"))
    time_s, vout_v = extract_psf_real_trace(psf, sweep_key="time", signal_key="vout")
    return build_load_step_result(
        cfg,
        time_s,
        vout_v,
        i_step_a=i_step_a,
        c_load_f=c_load_f,
        r_esr_ohm=r_esr_ohm,
        source="spectre",
    )


def simulate_iq_shdn_spectre(cfg: VrefConfig, output_dir: Path) -> IqShdnResult:
    """Run Spectre Verilog-A IQ(T), IQ(Vdd), and dynamic EN toggle benches."""
    work_dir = output_dir / "logs" / "spectre"

    dc_deck = render_spectre_deck(cfg, bench="iq_dc")
    dc_raw, _ = run_spectre_deck(dc_deck, work_dir=work_dir, stem="iq_dc")
    psf_temp = _resolve_psf_file(dc_raw, ("dc_temp.dc",))
    temp_c, raw_i_temp = extract_psf_real_trace(psf_temp, sweep_key="temp", signal_key="Vdd:p")
    iq_vs_temp = -raw_i_temp

    psf_vdd = _resolve_psf_file(dc_raw, ("dc_vdd.dc",))
    vdd_v, raw_i_vdd = extract_psf_real_trace(psf_vdd, sweep_key="vdd_sweep", signal_key="Vdd:p")
    iq_vs_vdd = -raw_i_vdd

    tran_deck = render_spectre_deck(cfg, bench="iq_tran")
    tran_raw, _ = run_spectre_deck(tran_deck, work_dir=work_dir, stem="iq_tran")
    psf_tran = _resolve_psf_file(tran_raw, ("tran1.tran.tran", "tran1.tran"))
    time_s, vout_v = extract_psf_real_trace(psf_tran, sweep_key="time", signal_key="vout")
    _, ven_v = extract_psf_real_trace(psf_tran, sweep_key="time", signal_key="en")
    _, raw_idd = extract_psf_real_trace(psf_tran, sweep_key="time", signal_key="Vdd:p")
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
        source="spectre",
    )
