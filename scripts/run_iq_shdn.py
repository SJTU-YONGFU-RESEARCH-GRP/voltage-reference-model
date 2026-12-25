#!/usr/bin/env python3
"""Run IQ(T, Vdd) and dynamic EN/SHDN toggle bench."""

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
from vref_model.iq_shdn import plot_iq_shdn, simulate_iq_shdn
from vref_model.metrics import iq_shdn_metrics
from vref_model.ngspice_engine import NgspiceNotFoundError, simulate_iq_shdn_ngspice
from vref_model.spectre_engine import SpectreNotFoundError, simulate_iq_shdn_spectre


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
            section="iq_shdn",
            report_title="IQ and Dynamic EN/SHDN",
            report_stem="iq_shdn",
            report_name="IQ_SHDN_REPORT.md",
            simulate_python=simulate_iq_shdn,
            simulate_ngspice=simulate_iq_shdn_ngspice,
            simulate_spectre=simulate_iq_shdn_spectre,
            write_csv_fn=lambda path, result: write_csv(
                path,
                {
                    "time_s": result["time_s"],
                    "ven_v": result["ven_v"],
                    "vout_v": result["vout_v"],
                    "idd_a": result["idd_a"],
                },
            ),
            plot_fn=plot_iq_shdn,
            metrics_fn=iq_shdn_metrics,
        )
    except (NgspiceNotFoundError, SpectreNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
