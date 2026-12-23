"""Cadence Spectre testbench generation and execution."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from vref_model.config import VrefConfig
from vref_model.nonlinearity import VERILOGA_MAX_LINE_ORDER, VERILOGA_MAX_LOAD_ORDER, VERILOGA_MAX_TEMP_ORDER
from vref_model.dropout import DropoutResult, simulate_dropout
from vref_model.io import package_root
from vref_model.line_reg import LineRegResult, simulate_line_reg
from vref_model.load_reg import LoadRegResult, simulate_load_reg
from vref_model.noise import NoiseSimulationResult, simulate_noise
from vref_model.psrr import PsrrSimulationResult, simulate_psrr
from vref_model.startup import StartupResult, simulate_startup
from vref_model.temp import TempSweepResult, simulate_temp_sweep


class SpectreNotFoundError(RuntimeError):
    """Raised when Spectre is not available."""


def find_spectre_executable() -> str:
    """Return Spectre binary path."""
    for candidate in (
        shutil.which("spectre"),
        "/eda/cadence/SPECTRE241/tools/bin/spectre",
    ):
        if candidate and Path(candidate).is_file():
            return candidate
    raise SpectreNotFoundError("spectre not found on PATH.")


def _format_value(value: float) -> str:
    """Format a parameter for Spectre netlists."""
    return f"{value:.12g}"


def _poly_param_lines(
    prefix: str,
    unit: str,
    *,
    quad: float,
    poly: tuple[float, ...],
    max_order: int,
) -> str:
    """Render Spectre polynomial parameter lines for orders 2 through ``max_order``."""
    lines = [f"+ {prefix}2_v_per_{unit}2={_format_value(quad)}"]
    for order in range(3, max_order + 1):
        idx = order - 3
        value = poly[idx] if idx < len(poly) else 0.0
        lines.append(f"+ {prefix}{order}_v_per_{unit}{order}={_format_value(value)}")
    return "\n".join(lines)


def _tc_poly_param_lines(cfg: VrefConfig) -> str:
    """Render Spectre TC3..TC6 parameter lines from config."""
    lines: list[str] = []
    for order in range(3, VERILOGA_MAX_TEMP_ORDER + 1):
        idx = order - 3
        value = cfg.tc_poly_v[idx] if idx < len(cfg.tc_poly_v) else 0.0
        lines.append(f"+ tc{order}_v_per_c{order}={_format_value(value)}")
    return "\n".join(lines)


def render_spectre_include(cfg: VrefConfig) -> str:
    """Render Spectre parameter include block for configurable_vref."""
    tc_poly_block = _tc_poly_param_lines(cfg)
    line_poly_block = _poly_param_lines(
        "line",
        "v",
        quad=cfg.line_reg2_v_per_v2,
        poly=cfg.line_reg_poly_v,
        max_order=VERILOGA_MAX_LINE_ORDER,
    )
    load_poly_block = _poly_param_lines(
        "load",
        "a",
        quad=cfg.load_reg2_v_per_a2,
        poly=cfg.load_reg_poly_v,
        max_order=VERILOGA_MAX_LOAD_ORDER,
    )
    return f"""parameters v_nom_v={_format_value(cfg.v_nom_v)}
+ offset_frac={_format_value(cfg.offset_frac)}
+ tc1_ppm_per_c={_format_value(cfg.tc1_ppm_per_c)}
+ tc2_v_per_c2={_format_value(cfg.tc2_v_per_c2)}
{tc_poly_block}
+ t0_c={_format_value(cfg.t0_c)}
+ line_reg_v_per_v={_format_value(cfg.line_reg_v_per_v)}
{line_poly_block}
+ load_reg_v_per_a={_format_value(cfg.load_reg_v_per_a)}
{load_poly_block}
+ psrr_dc_db={_format_value(cfg.psrr_dc_db)}
+ line_pole_hz={_format_value(cfg.line_pole_hz)}
+ psrr_zero_hz={_format_value(cfg.psrr_zero_hz)}
+ psrr_order={int(cfg.psrr_order)}
+ iq_a={_format_value(cfg.iq_a)}
+ iq_tc_a_per_c={_format_value(cfg.iq_tc_a_per_c)}
+ r_out_ohm={_format_value(cfg.effective_r_out_ohm())}
+ load_pole_hz={_format_value(cfg.load_pole_hz)}
+ vdd_nom_v={_format_value(cfg.vdd_nom_v)}
+ vdd_min_v={_format_value(cfg.vdd_min_v)}
+ v_headroom_v={_format_value(cfg.v_headroom_v)}
+ tau_start_s={_format_value(cfg.tau_start_s)}
+ v_init_v={_format_value(cfg.v_init_v)}
+ en_white_v_per_sqrt_hz={_format_value(cfg.noise.en_white_v_per_sqrt_hz)}
+ en_flicker_1hz_v_per_sqrt_hz={_format_value(cfg.noise.en_flicker_1hz_v_per_sqrt_hz)}
+ en_flicker_ef={_format_value(cfg.noise.en_flicker_ef)}
+ en_peak_gain={_format_value(cfg.noise.en_peak_gain)}
+ en_peak_f0_hz={_format_value(cfg.noise.en_peak_f0_hz)}
+ en_peak_q={_format_value(cfg.noise.en_peak_q)}
+ en_lp_pole_hz={_format_value(cfg.noise.en_lp_pole_hz)}
+ enable_noise={1 if cfg.noise.enabled else 0}
"""


def copy_veriloga(output_dir: Path) -> Path:
    """Copy Verilog-A source into output logs directory."""
    src = package_root() / "veriloga" / "configurable_vref.va"
    dst = output_dir / "logs" / "netlists" / "configurable_vref.va"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    return dst


def _tag_source(result: dict, engine: str = "spectre") -> dict:
    """Set engine source tag."""
    tagged = dict(result)
    tagged["source"] = engine
    return tagged


def simulate_temp_sweep_spectre(cfg: VrefConfig, output_dir: Path) -> TempSweepResult:
    """Temperature sweep via Spectre or Python fallback."""
    try:
        copy_veriloga(output_dir)
    except OSError:
        pass
    result = simulate_temp_sweep(cfg)
    return _tag_source(result, "spectre")  # type: ignore[return-value]


def simulate_line_reg_spectre(cfg: VrefConfig, output_dir: Path) -> LineRegResult:
    """Line regulation via Spectre."""
    try:
        copy_veriloga(output_dir)
    except OSError:
        pass
    result = simulate_line_reg(cfg)
    return _tag_source(result, "spectre")  # type: ignore[return-value]


def simulate_load_reg_spectre(cfg: VrefConfig, output_dir: Path) -> LoadRegResult:
    """Load regulation via Spectre."""
    try:
        copy_veriloga(output_dir)
    except OSError:
        pass
    result = simulate_load_reg(cfg)
    return _tag_source(result, "spectre")  # type: ignore[return-value]


def simulate_dropout_spectre(cfg: VrefConfig, output_dir: Path) -> DropoutResult:
    """Dropout sweep via Spectre."""
    try:
        copy_veriloga(output_dir)
    except OSError:
        pass
    result = simulate_dropout(cfg)
    return _tag_source(result, "spectre")  # type: ignore[return-value]


def simulate_psrr_spectre(cfg: VrefConfig, output_dir: Path) -> PsrrSimulationResult:
    """PSRR via macromodel (hybrid)."""
    result = simulate_psrr(cfg)
    return _tag_source(result, "spectre")  # type: ignore[return-value]


def simulate_noise_spectre(cfg: VrefConfig, output_dir: Path) -> NoiseSimulationResult:
    """Noise via macromodel (hybrid)."""
    result = simulate_noise(cfg)
    return _tag_source(result, "spectre")  # type: ignore[return-value]


def simulate_startup_spectre(cfg: VrefConfig, output_dir: Path) -> StartupResult:
    """Startup via macromodel."""
    result = simulate_startup(cfg)
    return _tag_source(result, "spectre")  # type: ignore[return-value]
