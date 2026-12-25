#!/usr/bin/env python3
"""Run DC load regulation bench."""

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
from vref_model.load_reg import plot_load_reg, simulate_load_reg
from vref_model.metrics import load_metrics
from vref_model.ngspice_engine import NgspiceNotFoundError, simulate_load_reg_ngspice
from vref_model.spectre_engine import SpectreNotFoundError, simulate_load_reg_spectre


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
            section="load",
            report_title="Load Regulation",
            report_stem="load_reg",
            report_name="LOAD_REG_REPORT.md",
            simulate_python=simulate_load_reg,
            simulate_ngspice=simulate_load_reg_ngspice,
            simulate_spectre=simulate_load_reg_spectre,
            write_csv_fn=lambda path, result: write_csv(
                path, {"iload_a": result["iload_a"], "vout_v": result["vout_v"]}
            ),
            plot_fn=plot_load_reg,
            metrics_fn=load_metrics,
        )
    except (NgspiceNotFoundError, SpectreNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
