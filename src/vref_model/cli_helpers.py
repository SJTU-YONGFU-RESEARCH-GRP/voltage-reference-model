"""Shared CLI helpers for vref-model bench scripts."""

from __future__ import annotations

import argparse
from pathlib import Path

from vref_model.config import RailMode, VrefConfig, VrefNoiseConfig


def _parse_poly_arg(value: str | None) -> tuple[float, ...]:
    """Parse comma-separated polynomial coefficients from CLI."""
    if value is None or value.strip() == "":
        return ()
    return tuple(float(part.strip()) for part in value.split(",") if part.strip())


def add_vref_args(parser: argparse.ArgumentParser) -> None:
    """Register core reference configuration arguments."""
    parser.add_argument("--v-nom-v", type=float, default=1.024, help="Nominal output (V).")
    parser.add_argument("--vdd-nom-v", type=float, default=1.8, help="Nominal supply (V).")
    parser.add_argument("--vss-v", type=float, default=0.0, help="Negative supply (V).")
    parser.add_argument("--t0-c", type=float, default=25.0, help="Reference temperature (°C).")
    parser.add_argument(
        "--offset-frac", type=float, default=0.001, help="Initial accuracy fraction."
    )
    parser.add_argument("--tc1-ppm-per-c", type=float, default=10.0, help="Linear TC (ppm/°C).")
    parser.add_argument("--tc2-v-per-c2", type=float, default=0.0, help="Quadratic TC (V/°C²).")
    parser.add_argument(
        "--tc-poly-v",
        type=str,
        default="",
        help=(
            "Higher-order TC coefficients from order 3 upward, "
            "comma-separated (V/°C³, V/°C⁴, ...)."
        ),
    )
    parser.add_argument(
        "--line-reg-v-per-v", type=float, default=1.0e-4, help="Line regulation (V/V)."
    )
    parser.add_argument(
        "--line-reg2-v-per-v2",
        type=float,
        default=0.0,
        help="Quadratic line regulation (V/V²).",
    )
    parser.add_argument(
        "--line-reg-poly-v",
        type=str,
        default="",
        help=(
            "Higher-order line coefficients from order 3 upward, "
            "comma-separated (V/V³, V/V⁴, ...)."
        ),
    )
    parser.add_argument(
        "--load-reg-v-per-a", type=float, default=0.5, help="Load regulation (V/A)."
    )
    parser.add_argument(
        "--load-reg-sink-v-per-a",
        type=float,
        default=-1.0,
        help="Optional asymmetric sink load regulation (V/A; <0 for symmetric).",
    )
    parser.add_argument(
        "--load-reg2-v-per-a2",
        type=float,
        default=0.0,
        help="Quadratic load regulation (V/A²).",
    )
    parser.add_argument(
        "--load-reg-poly-v",
        type=str,
        default="",
        help=(
            "Higher-order load coefficients from order 3 upward, "
            "comma-separated (V/A³, V/A⁴, ...)."
        ),
    )
    parser.add_argument(
        "--isc-src-a", type=float, default=0.0, help="Short-circuit source current limit (A)."
    )
    parser.add_argument(
        "--isc-sink-a", type=float, default=0.0, help="Short-circuit sink current limit (A)."
    )
    parser.add_argument("--psrr-dc-db", type=float, default=80.0, help="DC PSRR (dB).")
    parser.add_argument("--line-pole-hz", type=float, default=100.0, help="Line/PSRR pole (Hz).")
    parser.add_argument("--psrr-zero-hz", type=float, default=0.0, help="Optional PSRR zero (Hz).")
    parser.add_argument("--psrr-order", type=int, default=1, help="PSRR cascade order (1..3).")
    parser.add_argument(
        "--line-psrr-split-hz",
        type=float,
        default=0.0,
        help="Optional thermal-DC / AC PSRR decoupling corner (Hz).",
    )
    parser.add_argument("--iq-a", type=float, default=0.0, help="Quiescent supply current (A).")
    parser.add_argument(
        "--iq-tc-a-per-c", type=float, default=0.0, help="IQ temperature coefficient (A/°C)."
    )
    parser.add_argument(
        "--iq-vdd-a-per-v", type=float, default=0.0, help="IQ supply sensitivity (A/V)."
    )
    parser.add_argument(
        "--iq-shdn-a", type=float, default=0.0, help="Shutdown supply current (A)."
    )
    parser.add_argument("--r-out-ohm", type=float, default=0.5, help="Output resistance (Ω).")
    parser.add_argument(
        "--load-pole-hz", type=float, default=1.0e6, help="Output impedance pole (Hz)."
    )
    parser.add_argument(
        "--z-out-zero-hz",
        type=float,
        default=0.0,
        help="Optional inductive output impedance zero (Hz).",
    )
    parser.add_argument(
        "--vdd-min-v", type=float, default=1.5, help="Dropout supply threshold (V)."
    )
    parser.add_argument("--v-headroom-v", type=float, default=0.3, help="Dropout headroom (V).")
    parser.add_argument(
        "--v-dropout-smooth-v",
        type=float,
        default=0.0,
        help="Optional C-infinity dropout smoothing width (V).",
    )
    parser.add_argument(
        "--tau-start-s", type=float, default=50e-6, help="Startup time constant (s)."
    )
    parser.add_argument(
        "--tau-shdn-s", type=float, default=20e-6, help="Shutdown time constant (s)."
    )
    parser.add_argument(
        "--v-en-th-v", type=float, default=0.5, help="Enable threshold voltage (V)."
    )
    parser.add_argument(
        "--enable-dynamic-en",
        action="store_true",
        help="Enable dynamic EN/SHDN RC state machine.",
    )
    parser.add_argument(
        "--v-init-v", type=float, default=0.0, help="Initial output before enable (V)."
    )
    parser.add_argument(
        "--thermal-hyst-ppm", type=float, default=0.0, help="Thermal hysteresis (ppm)."
    )
    parser.add_argument(
        "--thermal-hyst-dir", type=float, default=0.0, help="Thermal hysteresis direction (-1..1)."
    )
    parser.add_argument(
        "--ltd-ppm-per-sqrt-khr",
        type=float,
        default=0.0,
        help="Long-term drift (ppm/sqrt(khr)).",
    )
    parser.add_argument(
        "--operating-hours", type=float, default=0.0, help="Cumulative operating hours."
    )
    parser.add_argument(
        "--rail-mode",
        type=str,
        default="single",
        choices=[m.value for m in RailMode],
        help="Output rail mode (single, dual).",
    )
    parser.add_argument(
        "--rail-mismatch-frac",
        type=float,
        default=0.0,
        help="Dual-rail span mismatch fraction.",
    )


def add_noise_args(parser: argparse.ArgumentParser) -> None:
    """Register noise configuration arguments."""
    parser.add_argument(
        "--ideal",
        action="store_true",
        help="Disable all impairments including noise.",
    )
    parser.add_argument(
        "--en-white-nv-per-sqrt-hz",
        type=float,
        default=10.0,
        dest="en_white_nv_per_sqrt_hz",
        help="White noise density (nV/√Hz).",
    )
    parser.add_argument(
        "--en-flicker-1hz-nv-per-sqrt-hz",
        type=float,
        default=100.0,
        dest="en_flicker_1hz_nv_per_sqrt_hz",
        help="Flicker density at 1 Hz (nV/√Hz).",
    )
    parser.add_argument("--en-flicker-ef", type=float, default=1.0, help="Flicker exponent EF.")
    parser.add_argument("--noise-seed", type=int, default=1, help="RNG seed for noise overlays.")


def add_simulator_args(parser: argparse.ArgumentParser) -> None:
    """Register simulator selection."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--simulator",
        choices=("python", "ngspice", "spectre"),
        default="python",
        help="Simulation engine (default: python).",
    )


def add_output_args(parser: argparse.ArgumentParser) -> None:
    """Register output directory argument (defaults per simulator at runtime)."""
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for CSV/SVG/JSON artifacts (default: outputs/<simulator>).",
    )


def resolve_output_dir(output_dir: str | Path | None, simulator: str) -> Path:
    """Return explicit output directory or per-engine default ``outputs/<simulator>``."""
    if output_dir is None or str(output_dir).strip() == "":
        return Path("outputs") / simulator
    return Path(output_dir)


def build_vref_config(args: argparse.Namespace) -> VrefConfig:
    """Build :class:`VrefConfig` from parsed CLI arguments."""
    ideal = getattr(args, "ideal", False)
    noise = VrefNoiseConfig(
        en_white_v_per_sqrt_hz=0.0 if ideal else args.en_white_nv_per_sqrt_hz * 1e-9,
        en_flicker_1hz_v_per_sqrt_hz=0.0 if ideal else args.en_flicker_1hz_nv_per_sqrt_hz * 1e-9,
        en_flicker_ef=args.en_flicker_ef,
        enable_noise=not ideal,
        noise_seed=args.noise_seed,
    )
    return VrefConfig(
        v_nom_v=args.v_nom_v,
        vdd_nom_v=args.vdd_nom_v,
        vss_v=args.vss_v,
        t0_c=args.t0_c,
        offset_frac=0.0 if ideal else args.offset_frac,
        tc1_ppm_per_c=0.0 if ideal else args.tc1_ppm_per_c,
        tc2_v_per_c2=0.0 if ideal else args.tc2_v_per_c2,
        tc_poly_v=() if ideal else _parse_poly_arg(args.tc_poly_v),
        line_reg_v_per_v=0.0 if ideal else args.line_reg_v_per_v,
        line_reg2_v_per_v2=0.0 if ideal else args.line_reg2_v_per_v2,
        line_reg_poly_v=() if ideal else _parse_poly_arg(args.line_reg_poly_v),
        load_reg_v_per_a=0.0 if ideal else args.load_reg_v_per_a,
        load_reg_sink_v_per_a=-1.0 if ideal else args.load_reg_sink_v_per_a,
        load_reg2_v_per_a2=0.0 if ideal else args.load_reg2_v_per_a2,
        load_reg_poly_v=() if ideal else _parse_poly_arg(args.load_reg_poly_v),
        isc_src_a=0.0 if ideal else args.isc_src_a,
        isc_sink_a=0.0 if ideal else args.isc_sink_a,
        psrr_dc_db=200.0 if ideal else args.psrr_dc_db,
        line_pole_hz=args.line_pole_hz,
        psrr_zero_hz=0.0 if ideal else args.psrr_zero_hz,
        psrr_order=1 if ideal else args.psrr_order,
        line_psrr_split_hz=0.0 if ideal else args.line_psrr_split_hz,
        iq_a=0.0 if ideal else args.iq_a,
        iq_tc_a_per_c=0.0 if ideal else args.iq_tc_a_per_c,
        iq_vdd_a_per_v=0.0 if ideal else args.iq_vdd_a_per_v,
        iq_shdn_a=0.0 if ideal else args.iq_shdn_a,
        r_out_ohm=args.r_out_ohm,
        load_pole_hz=args.load_pole_hz,
        z_out_zero_hz=0.0 if ideal else args.z_out_zero_hz,
        vdd_min_v=args.vdd_min_v,
        v_headroom_v=args.v_headroom_v,
        v_dropout_smooth_v=0.0 if ideal else args.v_dropout_smooth_v,
        tau_start_s=args.tau_start_s,
        tau_shdn_s=args.tau_shdn_s,
        v_en_th_v=args.v_en_th_v,
        enable_dynamic_en=bool(getattr(args, "enable_dynamic_en", False)),
        v_init_v=args.v_init_v,
        thermal_hyst_ppm=0.0 if ideal else args.thermal_hyst_ppm,
        thermal_hyst_dir=0.0 if ideal else args.thermal_hyst_dir,
        ltd_ppm_per_sqrt_khr=0.0 if ideal else args.ltd_ppm_per_sqrt_khr,
        operating_hours=0.0 if ideal else args.operating_hours,
        rail_mode=RailMode(args.rail_mode),
        rail_mismatch_frac=0.0 if ideal else args.rail_mismatch_frac,
        noise=noise,
    )


def resolve_engine_label(simulator: str) -> str:
    """Return a human-readable engine label."""
    return {"python": "Python macromodel", "ngspice": "ngspice", "spectre": "Cadence Spectre"}.get(
        simulator,
        simulator,
    )
