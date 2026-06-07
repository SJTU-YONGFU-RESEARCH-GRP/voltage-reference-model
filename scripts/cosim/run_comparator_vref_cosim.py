#!/usr/bin/env python3
"""Comparator cosim with impaired voltage reference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from vref_model.cli_helpers import add_noise_args, add_vref_args, build_vref_config
from vref_model.cosim import build_vref_waveform, comparator_trip_with_vref, resolve_sibling_paths
from vref_model.cosim_stimulus import build_uniform_time_axis
from vref_model.io import write_csv
from vref_model.report import write_bench_report


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_vref_args(parser)
    add_noise_args(parser)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "outputs" / "cosim" / "comparator",
        help="Output directory.",
    )
    args = parser.parse_args()
    cfg = build_vref_config(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metrics = comparator_trip_with_vref(cfg)
    (args.output_dir / "comparator_with_vref.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    time_s = build_uniform_time_axis(1.0, 101)
    wf = build_vref_waveform(cfg, time_s)
    write_csv(
        args.output_dir / "vref_waveform.csv",
        {"time_s": wf["time_s"], "vout_v": wf["vout_v"]},
    )

    siblings = resolve_sibling_paths()
    write_bench_report(
        args.output_dir / "COSIM_REPORT.md",
        title="Comparator cosim with impaired VREF",
        metrics={**metrics, "comparator_model_root": str(siblings.comparator_root)},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
