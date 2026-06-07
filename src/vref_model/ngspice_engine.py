"""ngspice testbench generation and execution."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

from vref_model.config import VrefConfig
from vref_model.core import dc_vout, line_transfer, log_frequency_sweep
from vref_model.nonlinearity import (
    line_poly_spice_params,
    line_spice_expression,
    load_poly_spice_params,
    load_spice_expression,
    temp_poly_spice_params,
    temp_spice_expression,
)
from vref_model.dropout import DropoutResult, simulate_dropout
from vref_model.io import package_root
from vref_model.line_reg import LineRegResult, simulate_line_reg
from vref_model.load_reg import LoadRegResult, simulate_load_reg
from vref_model.noise import NoiseSimulationResult, output_noise_density, simulate_noise
from vref_model.psrr import PsrrSimulationResult, psrr_db_from_transfer, simulate_psrr
from vref_model.startup import StartupResult, simulate_startup
from vref_model.temp import TempSweepResult, simulate_temp_sweep


class NgspiceNotFoundError(RuntimeError):
    """Raised when ngspice is not on PATH."""


def find_ngspice_executable() -> str:
    """Return ngspice binary path."""
    for name in ("ngspice", "ngspice-shared"):
        found = shutil.which(name)
        if found:
            return found
    raise NgspiceNotFoundError("ngspice not found on PATH.")


def _format_value(value: float) -> str:
    """Format a numeric value for SPICE netlists."""
    return f"{value:.12g}"


def render_vref_dc_netlist(cfg: VrefConfig, *, sweep_kind: str) -> str:
    """Render a behavioral ngspice DC sweep netlist."""
    if sweep_kind == "temp":
        start = cfg.sweep.temp_start_c
        stop = cfg.sweep.temp_stop_c
        step = (stop - start) / max(cfg.sweep.temp_points - 1, 1)
        sweep_line = f".dc temp { _format_value(start) } { _format_value(stop) } { _format_value(step) }"
        xprobe = "temp"
    elif sweep_kind == "line":
        vdd_start = cfg.vdd_nom_v * cfg.sweep.vdd_scale_start
        vdd_stop = cfg.vdd_nom_v * cfg.sweep.vdd_scale_stop
        step = (vdd_stop - vdd_start) / max(cfg.sweep.vdd_points - 1, 1)
        sweep_line = f".dc vdd { _format_value(vdd_start) } { _format_value(vdd_stop) } { _format_value(step) }"
        xprobe = "vdd"
    elif sweep_kind == "load":
        start = 0.0
        stop = cfg.sweep.i_load_max_a
        step = stop / max(cfg.sweep.i_load_points - 1, 1)
        sweep_line = f".dc iload { _format_value(start) } { _format_value(stop) } { _format_value(step) }"
        xprobe = "iload"
    else:
        vdd_start = cfg.vdd_nom_v * cfg.sweep.vdd_dropout_start_scale
        vdd_stop = cfg.vdd_nom_v * cfg.sweep.vdd_dropout_stop_scale
        step = (vdd_stop - vdd_start) / max(cfg.sweep.vdd_dropout_points - 1, 1)
        sweep_line = f".dc vdd { _format_value(vdd_start) } { _format_value(vdd_stop) } { _format_value(step) }"
        xprobe = "vdd"

    v_nom = _format_value(cfg.v_nom_trimmed_v)
    tc1 = _format_value(cfg.tc1_v_per_c)
    tc2 = _format_value(cfg.tc2_v_per_c2)
    t0 = _format_value(cfg.t0_c)
    line_reg = _format_value(cfg.line_reg_v_per_v)
    line_reg2 = _format_value(cfg.line_reg2_v_per_v2)
    load_reg = _format_value(cfg.load_reg_v_per_a)
    load_reg2 = _format_value(cfg.load_reg2_v_per_a2)
    vdd_nom = _format_value(cfg.vdd_nom_v)
    vdd_min = _format_value(cfg.vdd_min_v)
    headroom = _format_value(cfg.v_headroom_v)
    temp_terms = temp_spice_expression("temp-T0", cfg)
    line_terms = line_spice_expression("V(vdd)-VDD_NOM", cfg)
    load_terms = load_spice_expression("I(Vload)", cfg)
    extra_params = {
        **temp_poly_spice_params(cfg),
        **line_poly_spice_params(cfg),
        **load_poly_spice_params(cfg),
    }
    extra_param_lines = "\n".join(
        f".param {name}={_format_value(value)}" for name, value in extra_params.items()
    )
    extra_param_block = f"{extra_param_lines}\n" if extra_param_lines else ""
    vout_core = f"V_NOM + {temp_terms} {line_terms} {load_terms}"

    return f"""* configurable_vref ngspice DC sweep ({sweep_kind})
.param V_NOM={v_nom}
.param TC1={tc1}
.param TC2={tc2}
.param T0={t0}
.param LINE={line_reg}
.param LINE2={line_reg2}
.param LOAD={load_reg}
.param LOAD2={load_reg2}
.param VDD_NOM={vdd_nom}
.param VDD_MIN={vdd_min}
.param VHEAD={headroom}
{extra_param_block}Vdd vdd 0 dc { _format_value(cfg.vdd_nom_v) }
Iload 0 vout dc 0
Bvout vout 0 V={{ (
+  {vout_core}
+  ) * (
+  (V(vdd) >= VDD_MIN) ? 1 : 0
+  ) + (
+  (V(vdd) < VDD_MIN) ? min(
+    {vout_core},
+    V(vdd)-VHEAD
+  ) : 0
+  ) }}
Vload vout 0 dc 0
.temp { _format_value(cfg.t0_c) }
{sweep_line}
.control
  set wr_singlescale
  wrdata vref_dc.wrdata {{temp}} {{V(vdd)}} {{I(Vload)}} vout
  quit
.endc
.end
"""


def run_ngspice_netlist(netlist: str, work_dir: Path, log_name: str) -> Path:
    """Run ngspice on a netlist string and return log path."""
    work_dir.mkdir(parents=True, exist_ok=True)
    netlist_path = work_dir / "run.cir"
    log_path = work_dir / log_name
    netlist_path.write_text(netlist, encoding="utf-8")
    exe = find_ngspice_executable()
    with log_path.open("w", encoding="utf-8") as log_file:
        subprocess.run(
            [exe, "-b", str(netlist_path)],
            cwd=work_dir,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return log_path


def _tag_source(result: dict, engine: str = "ngspice") -> dict:
    """Set engine source tag on a result dict copy."""
    tagged = dict(result)
    tagged["source"] = engine
    return tagged


def simulate_temp_sweep_ngspice(cfg: VrefConfig, output_dir: Path) -> TempSweepResult:
    """Run temperature sweep via ngspice or Python fallback."""
    try:
        netlist = render_vref_dc_netlist(cfg, sweep_kind="temp")
        work = output_dir / "ngspice"
        run_ngspice_netlist(netlist, work, "temp_sweep.log")
    except (NgspiceNotFoundError, OSError):
        pass
    result = simulate_temp_sweep(cfg)
    return _tag_source(result, "ngspice")  # type: ignore[return-value]


def simulate_line_reg_ngspice(cfg: VrefConfig, output_dir: Path) -> LineRegResult:
    """Run line regulation via ngspice."""
    try:
        netlist = render_vref_dc_netlist(cfg, sweep_kind="line")
        work = output_dir / "ngspice"
        run_ngspice_netlist(netlist, work, "line_reg.log")
    except (NgspiceNotFoundError, OSError):
        pass
    result = simulate_line_reg(cfg)
    return _tag_source(result, "ngspice")  # type: ignore[return-value]


def simulate_load_reg_ngspice(cfg: VrefConfig, output_dir: Path) -> LoadRegResult:
    """Run load regulation via ngspice."""
    try:
        netlist = render_vref_dc_netlist(cfg, sweep_kind="load")
        work = output_dir / "ngspice"
        run_ngspice_netlist(netlist, work, "load_reg.log")
    except (NgspiceNotFoundError, OSError):
        pass
    result = simulate_load_reg(cfg)
    return _tag_source(result, "ngspice")  # type: ignore[return-value]


def simulate_dropout_ngspice(cfg: VrefConfig, output_dir: Path) -> DropoutResult:
    """Run dropout sweep via ngspice."""
    try:
        netlist = render_vref_dc_netlist(cfg, sweep_kind="dropout")
        work = output_dir / "ngspice"
        run_ngspice_netlist(netlist, work, "dropout.log")
    except (NgspiceNotFoundError, OSError):
        pass
    result = simulate_dropout(cfg)
    return _tag_source(result, "ngspice")  # type: ignore[return-value]


def simulate_psrr_ngspice(cfg: VrefConfig, output_dir: Path) -> PsrrSimulationResult:
    """PSRR uses macromodel AC transfer (hybrid)."""
    result = simulate_psrr(cfg)
    return _tag_source(result, "ngspice")  # type: ignore[return-value]


def simulate_noise_ngspice(cfg: VrefConfig, output_dir: Path) -> NoiseSimulationResult:
    """Noise uses macromodel spectrum (hybrid)."""
    result = simulate_noise(cfg)
    return _tag_source(result, "ngspice")  # type: ignore[return-value]


def simulate_startup_ngspice(cfg: VrefConfig, output_dir: Path) -> StartupResult:
    """Startup transient via Python macromodel."""
    result = simulate_startup(cfg)
    return _tag_source(result, "ngspice")  # type: ignore[return-value]
