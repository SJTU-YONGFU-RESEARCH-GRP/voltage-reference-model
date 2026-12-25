#!/usr/bin/env python3
"""Run transient load-step (0 -> I_step -> 0) bench."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from vref_model.bench_runner import run_bench
from vref_model.cli_helpers import (
    add_noise_args,
    add_output_args,
    add_simulator_args,
    add_vref_args,
    build_vref_config,
    resolve_output_dir,
)
from vref_model.io import write_csv
from vref_model.load_step import plot_load_step, simulate_load_step
from vref_model.metrics import load_step_metrics
from vref_model.ngspice_engine import NgspiceNotFoundError, simulate_load_step_ngspice
from vref_model.spectre_engine import SpectreNotFoundError, simulate_load_step_spectre


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_vref_args(parser)
    add_noise_args(parser)
    add_simulator_args(parser)
    add_output_args(parser)
    parser.add_argument(
        "--i-step-a", type=float, default=5.0e-3, help="Load current step amplitude (A)."
    )
    parser.add_argument(
        "--c-load-f", type=float, default=1.0e-6, help="External load capacitance (F)."
    )
    parser.add_argument(
        "--r-esr-ohm", type=float, default=0.2, help="External load capacitor ESR (Ω)."
    )
    args = parser.parse_args()
    base_cfg = build_vref_config(args)
    cfg = replace(
        base_cfg,
        sweep=replace(
            base_cfg.sweep,
            load_step_i_a=args.i_step_a,
            load_step_c_load_f=args.c_load_f,
            load_step_r_esr_ohm=args.r_esr_ohm,
        ),
    )
    output_dir = resolve_output_dir(args.output_dir, args.simulator)
    try:
        run_bench(
            cfg,
            simulator=args.simulator,
            output_dir=output_dir,
            section="load_step",
            report_title="Load-Step Transient",
            report_stem="load_step",
            report_name="LOAD_STEP_REPORT.md",
            simulate_python=simulate_load_step,
            simulate_ngspice=simulate_load_step_ngspice,
            simulate_spectre=simulate_load_step_spectre,
            write_csv_fn=lambda path, result: write_csv(
                path,
                {
                    "time_s": result["time_s"],
                    "iload_a": result["iload_a"],
                    "vout_v": result["vout_v"],
                },
            ),
            plot_fn=plot_load_step,
            metrics_fn=load_step_metrics,
        )
    except (NgspiceNotFoundError, SpectreNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
