#!/usr/bin/env python3
"""Run startup transient bench."""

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
from vref_model.metrics import startup_metrics
from vref_model.ngspice_engine import NgspiceNotFoundError, simulate_startup_ngspice
from vref_model.spectre_engine import SpectreNotFoundError, simulate_startup_spectre
from vref_model.startup import plot_startup, simulate_startup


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
            section="startup",
            report_title="Startup Transient",
            report_stem="startup_waveform",
            report_name="STARTUP_REPORT.md",
            simulate_python=simulate_startup,
            simulate_ngspice=simulate_startup_ngspice,
            simulate_spectre=simulate_startup_spectre,
            write_csv_fn=lambda path, result: write_csv(
                path, {"time_s": result["time_s"], "vout_v": result["vout_v"]}
            ),
            plot_fn=plot_startup,
            metrics_fn=startup_metrics,
        )
    except (NgspiceNotFoundError, SpectreNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
