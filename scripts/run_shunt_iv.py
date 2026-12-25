#!/usr/bin/env python3
"""Run shunt voltage reference cathode I-V characterization bench."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from vref_model.bench_runner import merge_metrics_section
from vref_model.cli_helpers import (
    add_output_args,
    add_simulator_args,
    resolve_engine_label,
    resolve_output_dir,
)
from vref_model.io import write_csv
from vref_model.ngspice_engine import NgspiceNotFoundError
from vref_model.report import write_bench_report
from vref_model.shunt import (
    ShuntVrefConfig,
    plot_shunt_iv,
    shunt_iv_metrics,
    simulate_shunt_iv,
)
from vref_model.shunt_engines import (
    simulate_shunt_iv_ngspice,
    simulate_shunt_iv_spectre,
)
from vref_model.spectre_engine import SpectreNotFoundError


def _parse_poly_arg(value: str | None) -> tuple[float, ...]:
    """Parse comma-separated polynomial coefficients from CLI."""
    if value is None or value.strip() == "":
        return ()
    return tuple(float(part.strip()) for part in value.split(",") if part.strip())


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``run_shunt_iv.py``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v-ref-v", type=float, default=2.495, help="Internal Vref (V).")
    parser.add_argument("--offset-frac", type=float, default=0.0, help="Initial accuracy fraction.")
    parser.add_argument("--t0-c", type=float, default=25.0, help="Reference temperature (°C).")
    parser.add_argument("--tc1-ppm-per-c", type=float, default=0.0, help="Linear TC (ppm/°C).")
    parser.add_argument("--tc2-v-per-c2", type=float, default=0.0, help="Quadratic TC (V/°C²).")
    parser.add_argument(
        "--tc-poly-v",
        type=str,
        default="",
        help="Higher-order TC coefficients from order 3 upward (V/°C³, ...).",
    )
    parser.add_argument(
        "--fixed-mode",
        action="store_true",
        help="Enable 2-pin fixed shunt mode (LM4040; senses V(cathode, anode)).",
    )
    parser.add_argument(
        "--v-ratio-v-per-v",
        type=float,
        default=-1.4e-3,
        help="Reference sensitivity ΔVref/ΔVka (V/V).",
    )
    parser.add_argument("--v-ka-nom-v", type=float, default=2.495, help="Nominal Vka (V).")
    parser.add_argument("--i-ref-a", type=float, default=2.0e-6, help="Ref-pin bias current (A).")
    parser.add_argument("--i-k-min-a", type=float, default=0.4e-3, help="Min regulation Ik (A).")
    parser.add_argument("--i-off-a", type=float, default=0.1e-6, help="Off-state leakage (A).")
    parser.add_argument("--z-ka-ohm", type=float, default=0.22, help="DC dynamic impedance (Ω).")
    parser.add_argument(
        "--z-ka-zero-hz",
        type=float,
        default=200.0e3,
        help="Dynamic impedance inductive zero (Hz).",
    )
    parser.add_argument(
        "--z-ka-pole-hz",
        type=float,
        default=2.0e6,
        help="Dynamic impedance high-frequency clamp pole (Hz).",
    )
    parser.add_argument("--v-knee-v", type=float, default=0.005, help="Smooth knee width (V).")
    parser.add_argument("--i-k-max-a", type=float, default=0.1, help="Max cathode current (A).")
    parser.add_argument(
        "--r1-ohm",
        type=float,
        default=0.0,
        help="Upper divider resistor cathode-to-ref (Ω); 0 = unity gain.",
    )
    parser.add_argument(
        "--r2-ohm",
        type=float,
        default=0.0,
        help="Lower divider resistor ref-to-anode (Ω); 0 = unity gain.",
    )
    add_simulator_args(parser)
    add_output_args(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = ShuntVrefConfig(
        v_ref_v=args.v_ref_v,
        offset_frac=args.offset_frac,
        t0_c=args.t0_c,
        tc1_ppm_per_c=args.tc1_ppm_per_c,
        tc2_v_per_c2=args.tc2_v_per_c2,
        tc_poly_v=_parse_poly_arg(args.tc_poly_v),
        shunt_fixed_mode=bool(args.fixed_mode),
        v_ratio_v_per_v=args.v_ratio_v_per_v,
        v_ka_nom_v=args.v_ka_nom_v,
        i_ref_a=args.i_ref_a,
        i_k_min_a=args.i_k_min_a,
        i_off_a=args.i_off_a,
        z_ka_ohm=args.z_ka_ohm,
        z_ka_zero_hz=args.z_ka_zero_hz,
        z_ka_pole_hz=args.z_ka_pole_hz,
        v_knee_v=args.v_knee_v,
        i_k_max_a=args.i_k_max_a,
        r1_ohm=args.r1_ohm,
        r2_ohm=args.r2_ohm,
    )
    output_dir = resolve_output_dir(args.output_dir, args.simulator)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        if args.simulator == "python":
            result = simulate_shunt_iv(cfg)
        elif args.simulator == "ngspice":
            result = simulate_shunt_iv_ngspice(cfg, output_dir)
        elif args.simulator == "spectre":
            result = simulate_shunt_iv_spectre(cfg, output_dir)
        else:
            raise ValueError(f"Unknown simulator: {args.simulator}")
    except (NgspiceNotFoundError, SpectreNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 1

    if result.get("source") != args.simulator:
        raise ValueError(
            f"Bench 'shunt_iv' returned unexpected source '{result.get('source')}' "
            f"for simulator '{args.simulator}'."
        )

    write_csv(output_dir / "shunt_iv.csv", {"ik_a": result["ik_a"], "vka_v": result["vka_v"]})
    svg_path = plot_shunt_iv(result, output_dir / "shunt_iv.svg")
    metrics = shunt_iv_metrics(result)
    merge_metrics_section(output_dir, "shunt_iv", metrics, expected_source=args.simulator)
    write_bench_report(
        output_dir / "SHUNT_IV_REPORT.md",
        title="Shunt Cathode I-V Characterization",
        metrics=metrics,
        engine=resolve_engine_label(args.simulator),
        figures=((svg_path.name, "Shunt Cathode I-V Characterization"),),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
