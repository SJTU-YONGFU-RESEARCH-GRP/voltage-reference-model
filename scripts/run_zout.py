#!/usr/bin/env python3
"""Run closed-loop output impedance Z_out(f) bench."""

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
from vref_model.metrics import zout_metrics
from vref_model.ngspice_engine import NgspiceNotFoundError, simulate_zout_ngspice
from vref_model.spectre_engine import SpectreNotFoundError, simulate_zout_spectre
from vref_model.zout import plot_zout, simulate_zout


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_vref_args(parser)
    add_noise_args(parser)
    add_simulator_args(parser)
    add_output_args(parser)
    parser.add_argument(
        "--c-load-f", type=float, default=0.0, help="Optional external load capacitance (F)."
    )
    parser.add_argument(
        "--r-esr-ohm", type=float, default=0.0, help="External load capacitor ESR (Ω)."
    )
    args = parser.parse_args()
    base_cfg = build_vref_config(args)
    cfg = replace(
        base_cfg,
        sweep=replace(base_cfg.sweep, c_load_f=args.c_load_f, r_esr_ohm=args.r_esr_ohm),
    )
    output_dir = resolve_output_dir(args.output_dir, args.simulator)
    try:
        run_bench(
            cfg,
            simulator=args.simulator,
            output_dir=output_dir,
            section="zout",
            report_title="Output Impedance",
            report_stem="zout",
            report_name="ZOUT_REPORT.md",
            simulate_python=simulate_zout,
            simulate_ngspice=simulate_zout_ngspice,
            simulate_spectre=simulate_zout_spectre,
            write_csv_fn=lambda path, result: write_csv(
                path,
                {
                    "frequency_hz": result["frequency_hz"],
                    "zout_mag_ohm": result["zout_mag_ohm"],
                    "zout_phase_deg": result["zout_phase_deg"],
                },
            ),
            plot_fn=plot_zout,
            metrics_fn=zout_metrics,
        )
    except (NgspiceNotFoundError, SpectreNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
