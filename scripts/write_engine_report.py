#!/usr/bin/env python3
"""Regenerate top-level REPORT.md for one engine output directory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from vref_model.report import write_engine_report, write_output_root_report


def main() -> int:
    """Write or refresh engine-level and root REPORT.md files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "outputs" / "python",
        help="Engine output directory (contains vref_metrics.json).",
    )
    parser.add_argument(
        "--simulator",
        type=str,
        default="python",
        choices=("python", "ngspice", "spectre"),
        help="Engine label for the report header.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="If set, also write outputs/REPORT.md under this root.",
    )
    args = parser.parse_args()

    path = write_engine_report(args.output_dir, engine=args.simulator)
    if path is None:
        print(f"No artifacts found under {args.output_dir}", file=sys.stderr)
        return 1
    print(f"Wrote {path}")

    root = args.output_root or args.output_dir.parent
    root_path = write_output_root_report(root)
    if root_path is not None:
        print(f"Wrote {root_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
