#!/usr/bin/env python3
"""DAC static cosim with impaired voltage reference."""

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
from vref_model.cosim import build_vref_waveform, dac_static_with_vref, resolve_sibling_paths
from vref_model.cosim_stimulus import build_uniform_time_axis
from vref_model.io import write_csv
from vref_model.report import write_bench_report


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_vref_args(parser)
    add_noise_args(parser)
    parser.add_argument("--bits", type=int, default=10, help="DAC resolution.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "outputs" / "cosim" / "dac",
        help="Output directory.",
    )
    parser.add_argument("--ideal-ref", action="store_true", help="Include ideal baseline.")
    args = parser.parse_args()
    cfg = build_vref_config(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metrics = dac_static_with_vref(cfg, bits=args.bits)
    (args.output_dir / "dac_static_with_vref.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    time_s = build_uniform_time_axis(1.0, 1024)
    wf = build_vref_waveform(cfg, time_s)
    write_csv(
        args.output_dir / "vref_waveform.csv",
        {"time_s": wf["time_s"], "vout_v": wf["vout_v"]},
    )

    if args.ideal_ref:
        from vref_model.config import VrefConfig, VrefNoiseConfig

        ideal = dac_static_with_vref(
            VrefConfig(
                v_nom_v=cfg.v_nom_v,
                offset_frac=0.0,
                tc1_ppm_per_c=0.0,
                noise=VrefNoiseConfig(enable_noise=False),
            ),
            bits=args.bits,
        )
        metrics = {**metrics, **{f"{k}_ideal": v for k, v in ideal.items()}}

    siblings = resolve_sibling_paths()
    write_bench_report(
        args.output_dir / "COSIM_REPORT.md",
        title="DAC static cosim with impaired VREF",
        metrics={**metrics, "dac_model_root": str(siblings.dac_root)},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
