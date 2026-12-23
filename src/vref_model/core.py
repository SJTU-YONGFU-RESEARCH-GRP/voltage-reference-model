"""Core DC and small-signal transfer functions for the voltage reference."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from vref_model.config import RailMode, VrefConfig
from vref_model.nonlinearity import line_delta_v, load_delta_v, temp_delta_v


def dc_vout(
    cfg: VrefConfig,
    *,
    vdd_v: float | None = None,
    iload_a: float = 0.0,
    temp_c: float | None = None,
) -> float:
    """Compute quiescent reference output voltage (V).

    Args:
        cfg: Reference configuration.
        vdd_v: Supply voltage (V); defaults to ``vdd_nom_v``.
        iload_a: Load current sourced from the reference (A).
        temp_c: Junction temperature (°C); defaults to ``t0_c``.

    Returns:
        DC output voltage after trim, TC, line, and load terms, including dropout
        limiting when ``vdd_v`` is below ``vdd_min_v``.
    """
    vdd = cfg.vdd_nom_v if vdd_v is None else vdd_v
    temp = cfg.t0_c if temp_c is None else temp_c
    delta_t = temp - cfg.t0_c

    delta_vdd = vdd - cfg.vdd_nom_v

    v_base = (
        cfg.v_nom_trimmed_v
        + temp_delta_v(cfg, delta_t)
        + line_delta_v(cfg, delta_vdd)
        - load_delta_v(cfg, iload_a)
    )

    v_headroom_limit = vdd - cfg.v_headroom_v
    if vdd < cfg.vdd_min_v:
        return min(v_base, v_headroom_limit)
    return v_base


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

    When ``line_psrr_split_hz <= 0``, returns ``k_psrr * H_psrr(s)``.
    When ``line_psrr_split_hz > 0``, decouples DC line regulation
    ``k_dc = line_reg_v_per_v`` from AC PSRR ``k_psrr = 10^(-psrr_dc_db/20)``
    via a 1st-order thermal-DC low-pass split:
    ``(k_dc - k_psrr) / (1 + s/w_split) + k_psrr * H_psrr(s)``.
    """
    omega = 2.0 * np.pi * frequency_hz.astype(np.float64)
    wp = 2.0 * np.pi * max(cfg.line_pole_hz, 1.0e-30)
    s = 1j * omega
    k_psrr = cfg.psrr_linear if cfg.psrr_dc_db > 0.0 else cfg.line_reg_v_per_v
    if cfg.psrr_zero_hz > 0.0:
        wz = 2.0 * np.pi * cfg.psrr_zero_hz
        order = max(1, min(int(cfg.psrr_order), 3))
        h_psrr = ((1.0 + s / wz) / (1.0 + s / wp)) ** order
    else:
        h_psrr = 1.0 / (1.0 + s / wp)
    if cfg.line_psrr_split_hz > 0.0:
        w_split = 2.0 * np.pi * cfg.line_psrr_split_hz
        k_dc = cfg.line_reg_v_per_v
        h = (k_dc - k_psrr) / (1.0 + s / w_split) + k_psrr * h_psrr
    else:
        h = k_psrr * h_psrr
    return h.astype(np.complex128)


def z_out_transfer(
    cfg: VrefConfig,
    frequency_hz: NDArray[np.float64],
) -> NDArray[np.complex128]:
    """Return output impedance transfer ``Z_out(s)`` (Ω)."""
    omega = 2.0 * np.pi * frequency_hz.astype(np.float64)
    wp = 2.0 * np.pi * max(cfg.load_pole_hz, 1.0e-30)
    s = 1j * omega
    r_out = cfg.effective_r_out_ohm()
    z = r_out / (1.0 + s / wp)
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
