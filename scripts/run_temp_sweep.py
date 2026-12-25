#!/usr/bin/env python3
"""Run temperature sweep bench for the voltage reference."""

from __future__ import annotations

import argparse
import sys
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
from vref_model.metrics import temp_metrics
from vref_model.ngspice_engine import NgspiceNotFoundError, simulate_temp_sweep_ngspice
from vref_model.spectre_engine import SpectreNotFoundError, simulate_temp_sweep_spectre
from vref_model.temp import plot_temp_sweep, simulate_temp_sweep


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_vref_args(parser)
    add_noise_args(parser)
    add_simulator_args(parser)
    add_output_args(parser)
    args = parser.parse_args()
    cfg = build_vref_config(args)
    output_dir = resolve_output_dir(args.output_dir, args.simulator)
    try:
        run_bench(
            cfg,
            simulator=args.simulator,
            output_dir=output_dir,
            section="temp",
            report_title="Temperature Coefficient",
            report_stem="temp_sweep",
            report_name="TEMP_REPORT.md",
            simulate_python=simulate_temp_sweep,
            simulate_ngspice=simulate_temp_sweep_ngspice,
            simulate_spectre=simulate_temp_sweep_spectre,
            write_csv_fn=lambda path, result: write_csv(
                path,
                {
                    "temp_c": result["temp_c"],
                    "vout_v": result["vout_v"],
                    "vout_ideal_v": result["vout_ideal_v"],
                },
            ),
            plot_fn=plot_temp_sweep,
            metrics_fn=temp_metrics,
        )
    except (NgspiceNotFoundError, SpectreNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
