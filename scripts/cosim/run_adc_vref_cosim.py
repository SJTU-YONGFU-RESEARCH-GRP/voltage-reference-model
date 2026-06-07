#!/usr/bin/env python3
"""ADC static cosim with impaired voltage reference."""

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
from vref_model.cosim import adc_static_with_vref, build_vref_waveform, resolve_sibling_paths
from vref_model.cosim_stimulus import build_uniform_time_axis
from vref_model.io import write_csv
from vref_model.report import write_bench_report


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_vref_args(parser)
    add_noise_args(parser)
    parser.add_argument("--bits", type=int, default=10, help="ADC resolution.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "outputs" / "cosim" / "adc",
        help="Output directory.",
    )
    parser.add_argument(
        "--ideal-ref",
        action="store_true",
        help="Also run ideal-reference baseline for comparison.",
    )
    args = parser.parse_args()
    cfg = build_vref_config(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    result = adc_static_with_vref(cfg, bits=args.bits)
    metrics = {
        "peak_inl_lsb": result["peak_inl_lsb"],
        "peak_dnl_lsb": result["peak_dnl_lsb"],
    }
    (args.output_dir / "adc_static_with_vref.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    time_s = build_uniform_time_axis(1.0, len(result["codes"]))
    wf = build_vref_waveform(cfg, time_s)
    write_csv(
        args.output_dir / "vref_waveform.csv",
        {"time_s": wf["time_s"], "vout_v": wf["vout_v"], "voutp_v": wf["voutp_v"]},
    )

    baseline: dict[str, float] = {}
    if args.ideal_ref:
        from vref_model.config import VrefConfig, VrefNoiseConfig

        ideal_cfg = VrefConfig(
            v_nom_v=cfg.v_nom_v,
            offset_frac=0.0,
            tc1_ppm_per_c=0.0,
            noise=VrefNoiseConfig(enable_noise=False),
        )
        base = adc_static_with_vref(ideal_cfg, bits=args.bits)
        baseline = {
            "peak_inl_lsb_ideal": float(base["peak_inl_lsb"]),
            "peak_dnl_lsb_ideal": float(base["peak_dnl_lsb"]),
        }
        metrics.update(baseline)

    siblings = resolve_sibling_paths()
    write_bench_report(
        args.output_dir / "COSIM_REPORT.md",
        title="ADC static cosim with impaired VREF",
        metrics={**metrics, "adc_model_root": str(siblings.adc_root)},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
