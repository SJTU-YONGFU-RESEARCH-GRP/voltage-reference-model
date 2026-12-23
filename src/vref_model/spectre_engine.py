"""True zero-replay Cadence Spectre Verilog-A engine with automatic ahdlSimDB cleanup."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from vref_model.config import VrefConfig
from vref_model.dropout import DropoutResult, build_dropout_result
from vref_model.io import (
    extract_psf_complex_trace,
    extract_psf_real_trace,
    package_root,
)
from vref_model.line_reg import LineRegResult, build_line_reg_result
from vref_model.load_reg import LoadRegResult, build_load_reg_result
from vref_model.noise import NoiseSimulationResult, build_noise_result
from vref_model.nonlinearity import (
    VERILOGA_MAX_LINE_ORDER,
    VERILOGA_MAX_LOAD_ORDER,
    VERILOGA_MAX_TEMP_ORDER,
)
from vref_model.psrr import PsrrSimulationResult, build_psrr_result, psrr_db_from_transfer
from vref_model.startup import StartupResult, build_startup_result
from vref_model.temp import TempSweepResult, build_temp_sweep_result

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
{load_poly_block}
+ psrr_dc_db={_fmt(cfg.psrr_dc_db)}
+ line_pole_hz={_fmt(cfg.line_pole_hz)}
+ psrr_zero_hz={_fmt(cfg.psrr_zero_hz)}
+ psrr_order={int(cfg.psrr_order)}
+ line_psrr_split_hz={_fmt(cfg.line_psrr_split_hz)}
+ iq_a={_fmt(cfg.iq_a)}
+ iq_tc_a_per_c={_fmt(cfg.iq_tc_a_per_c)}
+ r_out_ohm={_fmt(cfg.effective_r_out_ohm())}
+ load_pole_hz={_fmt(cfg.load_pole_hz)}
+ vdd_nom_v={_fmt(cfg.vdd_nom_v)}
+ vdd_min_v={_fmt(cfg.vdd_min_v)}
+ v_headroom_v={_fmt(cfg.v_headroom_v)}
+ tau_start_s={_fmt(cfg.tau_start_s)}
+ v_init_v={_fmt(cfg.v_init_v)}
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
            load_poly,
            f"+ PSRR_DC_DB={_fmt(cfg.psrr_dc_db)}",
            f"+ LINE_POLE_HZ={_fmt(cfg.line_pole_hz)}",
            f"+ PSRR_ZERO_HZ={_fmt(cfg.psrr_zero_hz)}",
            f"+ PSRR_ORDER={int(cfg.psrr_order)}",
            f"+ LINE_PSRR_SPLIT_HZ={_fmt(cfg.line_psrr_split_hz)}",
            f"+ IQ_A={_fmt(cfg.iq_a)}",
            f"+ IQ_TC_A_PER_C={_fmt(cfg.iq_tc_a_per_c)}",
            f"+ R_OUT_OHM={_fmt(cfg.r_out_ohm)}",
            f"+ LOAD_POLE_HZ={_fmt(cfg.load_pole_hz)}",
            f"+ VDD_NOM_V={_fmt(cfg.vdd_nom_v)}",
            f"+ VDD_MIN_V={_fmt(cfg.vdd_min_v)}",
            f"+ V_HEADROOM_V={_fmt(cfg.v_headroom_v)}",
            f"+ TAU_START_S={_fmt(cfg.tau_start_s)}",
            f"+ V_INIT_V={_fmt(cfg.v_init_v)}",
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


def copy_veriloga(output_dir: Path) -> Path:
    """Copy Verilog-A source into output logs directory."""
    src = veriloga_source_path()
    dst = output_dir / "logs" / "netlists" / "configurable_vref.va"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    return dst


def render_spectre_deck(
    cfg: VrefConfig,
    *,
    bench: str,
    va_path: Path | None = None,
) -> str:
    """Render a self-contained Spectre deck for any of the 7 characterization benches."""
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
        return (
            header
            + f"Vdd (vdd 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + f"Ven (en 0) vsource dc={_fmt(cfg.vdd_nom_v)}\n"
            + inst
            + "\n"
            + "save vout\n"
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
    """Run Spectre Verilog-A AC PSRR sweep and parse ``ac1.ac``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="psrr")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="psrr")
    psf = _resolve_psf_file(raw_dir, ("ac1.ac",))
    freq_hz, vout_ac = extract_psf_complex_trace(psf, sweep_key="freq", signal_key="vout")
    return build_psrr_result(cfg, freq_hz, psrr_db_from_transfer(vout_ac), source="spectre")


def simulate_noise_spectre(cfg: VrefConfig, output_dir: Path) -> NoiseSimulationResult:
    """Run Spectre Verilog-A noise sweep and parse ``noise1.noise``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="noise")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="noise")
    psf = _resolve_psf_file(raw_dir, ("noise1.noise", "noise1.noi"))
    freq_hz, en = extract_psf_real_trace(psf, sweep_key="freq", signal_key="out")
    if not cfg.noise.enabled:
        en = np.zeros_like(en)
    return build_noise_result(cfg, freq_hz, en, source="spectre")


def simulate_startup_spectre(cfg: VrefConfig, output_dir: Path) -> StartupResult:
    """Run Spectre Verilog-A startup transient and parse ``tran1.tran``."""
    work_dir = output_dir / "logs" / "spectre"
    deck = render_spectre_deck(cfg, bench="startup")
    raw_dir, _ = run_spectre_deck(deck, work_dir=work_dir, stem="startup")
    psf = _resolve_psf_file(raw_dir, ("tran1.tran.tran", "tran1.tran"))
    time_s, vout_v = extract_psf_real_trace(psf, sweep_key="time", signal_key="vout")
    return build_startup_result(cfg, time_s, vout_v, source="spectre")
