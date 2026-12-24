"""Core DC and small-signal transfer functions for the voltage reference."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from vref_model.config import RailMode, VrefConfig
from vref_model.nonlinearity import line_delta_v, load_delta_v, temp_delta_v

R_CLAMP_OHM: float = 500.0


def _softplus(x: float) -> float:
    """Numerically stable ``ln(1 + exp(x))``."""
    return max(x, 0.0) + math.log1p(math.exp(-abs(x)))


def _smooth_min(a: float, b: float, sigma: float) -> float:
    """C-infinity smooth minimum ``-sigma * ln(exp(-a/sigma) + exp(-b/sigma))``."""
    diff = abs(a - b)
    return 0.5 * (a + b - diff) - sigma * math.log1p(math.exp(-diff / sigma))


def drift_delta_v(cfg: VrefConfig) -> float:
    """Return DC offset from thermal hysteresis and long-term drift (V)."""
    hyst_ppm = cfg.thermal_hyst_ppm * cfg.thermal_hyst_dir
    ltd_ppm = cfg.ltd_ppm_per_sqrt_khr * math.sqrt(max(cfg.operating_hours, 0.0) / 1000.0)
    return (hyst_ppm + ltd_ppm) * 1.0e-6 * cfg.v_nom_v


def dc_vout(
    cfg: VrefConfig,
    *,
    vdd_v: float | None = None,
    iload_a: float = 0.0,
    temp_c: float | None = None,
    v_trim_v: float | None = None,
) -> float:
    """Compute quiescent reference output voltage (V).

    Args:
        cfg: Reference configuration.
        vdd_v: Supply voltage (V); defaults to ``vdd_nom_v``.
        iload_a: Load current sourced from the reference (A).
        temp_c: Junction temperature (°C); defaults to ``t0_c``.
        v_trim_v: Optional external TRIM pin voltage (V); defaults to ``v_trim_nom_v``
            (zero shift).

    Returns:
        DC output voltage after trim, TC, line, load, drift, current-limit
        clamping, and dropout limiting.
    """
    vdd = cfg.vdd_nom_v if vdd_v is None else vdd_v
    temp = cfg.t0_c if temp_c is None else temp_c
    delta_t = temp - cfg.t0_c
    delta_vdd = vdd - cfg.vdd_nom_v

    v_clamp_src = 0.0
    if cfg.isc_src_a > 0.0:
        sig_src = max(0.02 * cfg.isc_src_a, 1.0e-6)
        v_clamp_src = R_CLAMP_OHM * sig_src * _softplus((iload_a - cfg.isc_src_a) / sig_src)

    v_clamp_sink = 0.0
    if cfg.isc_sink_a > 0.0:
        sig_sink = max(0.02 * cfg.isc_sink_a, 1.0e-6)
        v_clamp_sink = R_CLAMP_OHM * sig_sink * _softplus((-iload_a - cfg.isc_sink_a) / sig_sink)

    dv_trim = 0.0
    if v_trim_v is not None and cfg.trim_sens_v_per_v != 0.0:
        dv_trim_raw = cfg.trim_sens_v_per_v * (v_trim_v - cfg.v_trim_nom_v)
        dv_trim_lim = max(cfg.trim_max_frac, 0.0) * cfg.v_nom_v
        dv_trim = max(-dv_trim_lim, min(dv_trim_lim, dv_trim_raw))

    v_base = (
        cfg.v_nom_trimmed_v
        + temp_delta_v(cfg, delta_t)
        + line_delta_v(cfg, delta_vdd)
        - load_delta_v(cfg, iload_a)
        + drift_delta_v(cfg)
        + dv_trim
        - v_clamp_src
        + v_clamp_sink
    )

    if cfg.isc_src_a > 0.0 and v_base < cfg.vss_v:
        v_base = cfg.vss_v
    if cfg.isc_sink_a > 0.0 and v_base > vdd:
        v_base = vdd

    v_headroom_limit = vdd - cfg.v_headroom_v
    if cfg.v_dropout_smooth_v > 0.0:
        return _smooth_min(v_base, v_headroom_limit, cfg.v_dropout_smooth_v)
    if vdd < cfg.vdd_min_v:
        return min(v_base, v_headroom_limit)
    return v_base


def dc_iq(
    cfg: VrefConfig,
    *,
    vdd_v: float | None = None,
    temp_c: float | None = None,
    v_en_v: float | None = None,
    enabled: bool = True,
) -> float:
    """Compute quiescent supply current ``IQ(Vdd, T, EN)`` (A)."""
    vdd = cfg.vdd_nom_v if vdd_v is None else vdd_v
    temp = cfg.t0_c if temp_c is None else temp_c
    delta_t = temp - cfg.t0_c
    delta_vdd = vdd - cfg.vdd_nom_v

    if v_en_v is not None:
        en_act = 0.5 * (1.0 + math.tanh((v_en_v - cfg.v_en_th_v) / 0.02))
    else:
        en_act = 1.0 if enabled else 0.0

    iq_on = max(0.0, cfg.iq_a + cfg.iq_tc_a_per_c * delta_t + cfg.iq_vdd_a_per_v * delta_vdd)
    return en_act * iq_on + (1.0 - en_act) * max(0.0, cfg.iq_shdn_a)


def dc_temp_out(cfg: VrefConfig, *, temp_c: float | None = None) -> float:
    """Return open-circuit PTAT ``TEMP`` pin voltage (V) for ``configurable_vref_ext``."""
    temp = cfg.t0_c if temp_c is None else temp_c
    return cfg.v_temp_t0_v + cfg.v_temp_tc_v_per_c * (temp - cfg.t0_c)


def dual_rail_outputs(
    cfg: VrefConfig,
    *,
    vdd_v: float | None = None,
    iload_a: float = 0.0,
    temp_c: float | None = None,
) -> tuple[float, float]:
    """Return positive and negative reference outputs for dual-rail mode.

    In single-rail mode ``voutn`` is ``vss_v``.
    """
    voutp = dc_vout(cfg, vdd_v=vdd_v, iload_a=iload_a, temp_c=temp_c)
    if cfg.rail_mode == RailMode.SINGLE:
        return voutp, cfg.vss_v

    span = voutp - cfg.vss_v
    mid = cfg.vss_v + 0.5 * span
    half_span = 0.5 * span * (1.0 + cfg.rail_mismatch_frac)
    return mid + half_span, mid - half_span


def line_transfer(
    cfg: VrefConfig,
    frequency_hz: NDArray[np.float64],
) -> NDArray[np.complex128]:
    """Return supply-to-output small-signal transfer ``H_line(s)`` (V/V).

    When ``line_psrr_split_hz <= 0``, returns
    ``(k_dc - k_psrr) + k_psrr * H_psrr(s)``, matching Verilog-A DC line
    regulation ``k_dc = line_reg_v_per_v`` plus AC-only PSRR shaping
    ``k_psrr * (H_psrr(s) - 1)``.
    When ``line_psrr_split_hz > 0``, decouples DC line regulation ``k_dc``
    from AC PSRR ``k_psrr = 10^(-psrr_dc_db/20)`` via a 1st-order
    thermal-DC low-pass split:
    ``(k_dc - k_psrr) / (1 + s/w_split) + k_psrr * H_psrr(s)``.
    """
    omega = 2.0 * np.pi * frequency_hz.astype(np.float64)
    wp = 2.0 * np.pi * max(cfg.line_pole_hz, 1.0e-30)
    s = 1j * omega
    k_dc = cfg.line_reg_v_per_v
    k_psrr = cfg.psrr_linear if cfg.psrr_dc_db > 0.0 else k_dc
    if cfg.psrr_zero_hz > 0.0:
        wz = 2.0 * np.pi * cfg.psrr_zero_hz
        order = max(1, min(int(cfg.psrr_order), 3))
        h_psrr = ((1.0 + s / wz) / (1.0 + s / wp)) ** order
    else:
        h_psrr = 1.0 / (1.0 + s / wp)
    if cfg.line_psrr_split_hz > 0.0:
        w_split = 2.0 * np.pi * cfg.line_psrr_split_hz
        h = (k_dc - k_psrr) / (1.0 + s / w_split) + k_psrr * h_psrr
    else:
        h = (k_dc - k_psrr) + k_psrr * h_psrr
    return h.astype(np.complex128)


def z_out_dc_and_ac_base(cfg: VrefConfig) -> tuple[float, float]:
    """Return ``(r_dc0, r_ac_base)`` for the unified output impedance law.

    - ``r_dc0`` is the small-signal DC incremental output resistance at ``I_load = 0``.
    - ``r_ac_base`` is the resistance scaled by the AC shaping transfer ``H_z(s) - 1``.
    """
    r_dc0 = (
        0.5 * (cfg.load_reg_v_per_a + cfg.load_reg_sink_v_per_a)
        if cfg.load_reg_sink_v_per_a >= 0.0
        else cfg.load_reg_v_per_a
    )
    r_ac_base = cfg.r_out_ohm if cfg.r_out_ohm > 0.0 else r_dc0
    return float(r_dc0), float(r_ac_base)


def z_out_transfer(
    cfg: VrefConfig,
    frequency_hz: NDArray[np.float64],
) -> NDArray[np.complex128]:
    """Return internal output impedance transfer ``Z_out(s)`` (Ω).

    Uses the exact unified port impedance law matching Verilog-A and ngspice:
    ``Z_out(s) = r_dc0 + r_ac_base * (H_z(s) - 1)``, where
    ``H_z(s) = (1 + s/wz_out) / (1 + s/wp_load)`` when ``z_out_zero_hz > 0``
    else ``1 / (1 + s/wp_load)``.
    """
    omega = 2.0 * np.pi * frequency_hz.astype(np.float64)
    s = 1j * omega
    r_dc0, r_ac_base = z_out_dc_and_ac_base(cfg)
    if r_ac_base <= 0.0 or cfg.load_pole_hz <= 0.0:
        return np.full_like(s, r_dc0, dtype=np.complex128)
    wp = 2.0 * np.pi * max(cfg.load_pole_hz, 1.0e-30)
    if cfg.z_out_zero_hz > 0.0:
        wz = 2.0 * np.pi * cfg.z_out_zero_hz
        h_z = (1.0 + s / wz) / (1.0 + s / wp)
    else:
        h_z = 1.0 / (1.0 + s / wp)
    z = r_dc0 + r_ac_base * (h_z - 1.0)
    return z.astype(np.complex128)


def log_frequency_sweep(
    f_start_hz: float,
    f_stop_hz: float,
    points_per_decade: int,
) -> NDArray[np.float64]:
    """Return a log-spaced frequency vector (Hz)."""
    if f_start_hz <= 0.0 or f_stop_hz <= f_start_hz:
        return np.array([f_start_hz], dtype=np.float64)
    decades = np.log10(f_stop_hz / f_start_hz)
    num = max(int(round(decades * points_per_decade)) + 1, 2)
    return np.logspace(np.log10(f_start_hz), np.log10(f_stop_hz), num=num, dtype=np.float64)
