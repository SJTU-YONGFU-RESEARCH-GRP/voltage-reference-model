"""Configuration dataclasses for voltage reference macromodels."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum


class RailMode(str, Enum):
    """Reference output rail configuration."""

    SINGLE = "single"
    DUAL = "dual"


@dataclass(frozen=True)
class BenchSweepConfig:
    """Default sweep ranges for characterization benches."""

    temp_start_c: float = -40.0
    temp_stop_c: float = 125.0
    temp_points: int = 51
    vdd_scale_start: float = 0.9
    vdd_scale_stop: float = 1.1
    vdd_points: int = 51
    vdd_dropout_start_scale: float = 0.5
    vdd_dropout_stop_scale: float = 1.05
    vdd_dropout_points: int = 80
    i_load_max_a: float = 10e-3
    i_load_points: int = 51
    f_start_hz: float = 1.0
    f_stop_hz: float = 10.0e6
    points_per_decade: int = 10
    startup_duration_s: float = 500e-6
    startup_points: int = 2000
    settle_epsilon_frac: float = 0.001
    c_load_f: float = 0.0
    r_esr_ohm: float = 0.0
    load_step_i_a: float = 5.0e-3
    load_step_c_load_f: float = 1.0e-6
    load_step_r_esr_ohm: float = 0.2
    load_step_t_start_s: float = 10.0e-6
    load_step_t_edge_s: float = 1.0e-6
    load_step_t_pulse_s: float = 100.0e-6
    load_step_duration_s: float = 220.0e-6
    load_step_points: int = 2201

    @property
    def num_decades(self) -> float:
        """Return number of frequency decades in the sweep."""
        if self.f_start_hz <= 0.0 or self.f_stop_hz <= 0.0:
            return 0.0
        return math.log10(self.f_stop_hz / self.f_start_hz)


@dataclass(frozen=True)
class VrefNoiseConfig:
    """Output-referred noise parameters."""

    en_white_v_per_sqrt_hz: float = 10.0e-9
    en_flicker_1hz_v_per_sqrt_hz: float = 100.0e-9
    en_flicker_ef: float = 1.0
    en_peak_gain: float = 0.0
    en_peak_f0_hz: float = 10.0e3
    en_peak_q: float = 1.5
    en_lp_pole_hz: float = 0.0
    enable_noise: bool = True
    noise_seed: int = 1

    @property
    def enabled(self) -> bool:
        """Return True when any noise mechanism is active."""
        return self.enable_noise and (
            self.en_white_v_per_sqrt_hz > 0.0 or self.en_flicker_1hz_v_per_sqrt_hz > 0.0
        )


@dataclass(frozen=True)
class VrefConfig:
    """Unified voltage reference macromodel configuration.

    Attributes:
        v_nom_v: Nominal output voltage at reference conditions (V).
        vdd_nom_v: Nominal supply voltage (V).
        vss_v: Negative supply / ground (V).
        t0_c: Reference temperature for TC (°C).
        offset_frac: Initial accuracy residual as a fraction of ``v_nom_v``.
        tc1_ppm_per_c: Linear temperature coefficient (ppm/°C).
        tc2_v_per_c2: Quadratic temperature coefficient (V/°C²).
        tc_poly_v: Higher-order temperature coefficients starting at order 3
            (V/°C³, V/°C⁴, ...). Index ``i`` applies to :math:`(T-T_0)^{i+3}`.
        line_reg_v_per_v: Linear line regulation (ΔVout/ΔVdd) at ``vdd_nom_v``.
        line_reg2_v_per_v2: Quadratic line regulation (V/V²).
        line_reg_poly_v: Higher-order line coefficients from order 3 upward
            (V/V³, V/V⁴, ...).
        load_reg_v_per_a: Linear load regulation (ΔVout/ΔIload) (V/A).
        load_reg2_v_per_a2: Quadratic load regulation (V/A²).
        load_reg_poly_v: Higher-order load coefficients from order 3 upward
            (V/A³, V/A⁴, ...).
        psrr_dc_db: DC power-supply rejection ratio (dB).
        line_pole_hz: Line-regulation / PSRR pole (Hz).
        psrr_zero_hz: Optional PSRR feedthrough zero (Hz); when ``> 0``,
            ``H_line(s) = k_line * ((1 + s/wz) / (1 + s/wp))**psrr_order``
            models realistic high-frequency PSRR roll-off (``-20*N`` dB/dec).
        psrr_order: Number of cascaded biproper PSRR zero/pole sections
            (``1``..``3``, default ``1``).
        line_psrr_split_hz: Optional thermal-DC / AC PSRR decoupling corner (Hz).
            When ``<= 0``, behavior matches v0.4.0. When ``> 0``, decouples DC
            line regulation ``line_reg_v_per_v`` from AC PSRR ``psrr_linear``
            via a 1st-order low-pass split at ``line_psrr_split_hz``.
        r_out_ohm: Small-signal output resistance (Ω).
        load_pole_hz: Output impedance pole (Hz).
        vdd_min_v: Minimum supply before dropout behavior.
        v_headroom_v: Headroom below ``vdd`` in dropout region (V).
        tau_start_s: Startup time constant (s).
        v_init_v: Output voltage at t=0 before enable (V).
        rail_mode: Single positive output or dual-rail (voutp/voutn).
        rail_mismatch_frac: Dual-rail span mismatch fraction.
        sweep: Bench sweep defaults.
        noise: Output noise configuration.
    """

    v_nom_v: float = 1.024
    vdd_nom_v: float = 1.8
    vss_v: float = 0.0
    t0_c: float = 25.0
    offset_frac: float = 0.001
    tc1_ppm_per_c: float = 10.0
    tc2_v_per_c2: float = 0.0
    tc_poly_v: tuple[float, ...] = field(default_factory=tuple)
    line_reg_v_per_v: float = 1.0e-4
    line_reg2_v_per_v2: float = 0.0
    line_reg_poly_v: tuple[float, ...] = field(default_factory=tuple)
    load_reg_v_per_a: float = 0.5
    load_reg_sink_v_per_a: float = -1.0
    load_reg2_v_per_a2: float = 0.0
    load_reg_poly_v: tuple[float, ...] = field(default_factory=tuple)
    isc_src_a: float = 0.0
    isc_sink_a: float = 0.0
    psrr_dc_db: float = 80.0
    line_pole_hz: float = 100.0
    psrr_zero_hz: float = 0.0
    psrr_order: int = 1
    line_psrr_split_hz: float = 0.0
    iq_a: float = 0.0
    iq_tc_a_per_c: float = 0.0
    iq_vdd_a_per_v: float = 0.0
    iq_shdn_a: float = 0.0
    r_out_ohm: float = 0.5
    load_pole_hz: float = 1.0e6
    z_out_zero_hz: float = 0.0
    vdd_min_v: float = 1.5
    v_headroom_v: float = 0.3
    v_dropout_smooth_v: float = 0.0
    tau_start_s: float = 50.0e-6
    tau_shdn_s: float = 20.0e-6
    v_en_th_v: float = 0.5
    enable_dynamic_en: bool = False
    v_init_v: float = 0.0
    thermal_hyst_ppm: float = 0.0
    thermal_hyst_dir: float = 0.0
    ltd_ppm_per_sqrt_khr: float = 0.0
    operating_hours: float = 0.0
    v_temp_t0_v: float = 0.575
    v_temp_tc_v_per_c: float = 2.64e-3
    r_temp_ohm: float = 1.0e3
    r_trim_ohm: float = 100.0e3
    v_trim_nom_v: float = 0.0
    trim_sens_v_per_v: float = 0.0
    trim_max_frac: float = 0.05
    r_nr_ohm: float = 10.0e3
    rail_mode: RailMode = RailMode.SINGLE
    rail_mismatch_frac: float = 0.0
    sweep: BenchSweepConfig = BenchSweepConfig()
    noise: VrefNoiseConfig = VrefNoiseConfig()

    def __post_init__(self) -> None:
        if self.v_nom_v <= 0.0:
            msg = "v_nom_v must be positive"
            raise ValueError(msg)
        if self.vdd_nom_v <= self.vss_v:
            msg = "vdd_nom_v must exceed vss_v"
            raise ValueError(msg)

    @property
    def tc1_v_per_c(self) -> float:
        """Linear TC in V/°C derived from ppm/°C."""
        return self.v_nom_v * self.tc1_ppm_per_c * 1.0e-6

    @property
    def line_reg_linear(self) -> float:
        """Small-signal line regulation factor (V/V)."""
        return self.line_reg_v_per_v

    @property
    def psrr_linear(self) -> float:
        """DC supply feedthrough linear gain (V/V)."""
        return 10.0 ** (-self.psrr_dc_db / 20.0)

    @property
    def v_nom_trimmed_v(self) -> float:
        """Nominal output including initial accuracy offset."""
        return self.v_nom_v * (1.0 + self.offset_frac)

    def effective_r_out_ohm(self) -> float:
        """Return output resistance, preferring explicit ``r_out_ohm`` or load reg."""
        if self.r_out_ohm > 0.0:
            return self.r_out_ohm
        if self.load_reg_v_per_a > 0.0:
            return self.load_reg_v_per_a
        return 0.5
