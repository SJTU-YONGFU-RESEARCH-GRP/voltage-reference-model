#!/usr/bin/env python3
"""Run output noise spectrum bench."""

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
from vref_model.metrics import noise_metrics
from vref_model.ngspice_engine import NgspiceNotFoundError, simulate_noise_ngspice
from vref_model.noise import plot_noise_spectrum, simulate_noise
from vref_model.spectre_engine import SpectreNotFoundError, simulate_noise_spectre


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
            section="noise",
            report_title="Output Noise",
            report_stem="noise_spectrum",
            report_name="NOISE_REPORT.md",
            simulate_python=simulate_noise,
            simulate_ngspice=simulate_noise_ngspice,
            simulate_spectre=simulate_noise_spectre,
            write_csv_fn=lambda path, result: write_csv(
                path,
                {
                    "frequency_hz": result["frequency_hz"],
                    "en_v_per_sqrt_hz": result["en_v_per_sqrt_hz"],
                },
            ),
            plot_fn=plot_noise_spectrum,
            metrics_fn=noise_metrics,
        )
    except (NgspiceNotFoundError, SpectreNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
