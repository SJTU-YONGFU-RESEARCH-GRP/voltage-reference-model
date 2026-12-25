#!/usr/bin/env python3
"""Compare vref-model metrics across simulation engines."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from vref_model.compare import DEFAULT_ENGINES, compare_engine_metrics, format_compare_table
from vref_model.report import write_output_root_report


def _parse_engines(raw: str) -> tuple[str, ...]:
    engines = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not engines:
        raise argparse.ArgumentTypeError("--engines must specify at least one engine")
    return engines


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=_ROOT / "outputs",
        help="Root directory with per-engine subfolders.",
    )
    parser.add_argument(
        "--engines",
        type=_parse_engines,
        default=DEFAULT_ENGINES,
        help="Comma-separated engines to compare (default: python,ngspice,spectre).",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Non-strict mode: allow missing engines/metrics (0-row comparisons still fail).",
    )
    parser.add_argument(
        "--check-parity",
        action="store_true",
        help="Exit with status 1 when comparison fails.",
    )
    parser.add_argument(
        "--rtol", type=float, default=0.02, help="Relative tolerance (default 2%%)."
    )
    args = parser.parse_args(argv)

    result = compare_engine_metrics(
        args.output_root,
        engines=args.engines,
        rtol=args.rtol,
        strict=not args.allow_missing,
    )
    report = format_compare_table(result)
    out_path = args.output_root / "COMPARE_REPORT.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    root_report = write_output_root_report(args.output_root)
    if root_report is not None:
        print(f"Wrote {root_report}")
    print(report)
    if args.check_parity and not result.passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
