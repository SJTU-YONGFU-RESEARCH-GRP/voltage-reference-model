"""High-order DC nonlinearity helpers for the voltage reference macromodel."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from vref_model.config import VrefConfig

# Maximum polynomial order supported in static Verilog-A netlists.
VERILOGA_MAX_TEMP_ORDER: int = 6
VERILOGA_MAX_LINE_ORDER: int = 6
VERILOGA_MAX_LOAD_ORDER: int = 6


def _poly_contribution(
    x: float,
    *,
    linear: float,
    quad: float,
    poly: tuple[float, ...],
) -> float:
    """Evaluate a polynomial with explicit linear and quadratic coefficients."""
    v = linear * x + quad * x * x
    x_pow = x * x
    for coeff in poly:
        x_pow *= x
        v += coeff * x_pow
    return v


def temp_delta_v(cfg: VrefConfig, delta_t: float) -> float:
    """Return temperature-dependent voltage offset about ``t0_c`` (V).

    Args:
        cfg: Reference configuration.
        delta_t: Temperature deviation from ``t0_c`` (°C).

    Returns:
        Added output voltage due to temperature nonlinearity (V).
    """
    return _poly_contribution(
        delta_t,
        linear=cfg.tc1_v_per_c,
        quad=cfg.tc2_v_per_c2,
        poly=cfg.tc_poly_v,
    )


def line_delta_v(cfg: VrefConfig, delta_vdd: float) -> float:
    """Return supply-dependent voltage offset about ``vdd_nom_v`` (V).

    Args:
        cfg: Reference configuration.
        delta_vdd: Supply deviation from ``vdd_nom_v`` (V).

    Returns:
        Added output voltage due to line-regulation nonlinearity (V).
    """
    return _poly_contribution(
        delta_vdd,
        linear=cfg.line_reg_v_per_v,
        quad=cfg.line_reg2_v_per_v2,
        poly=cfg.line_reg_poly_v,
    )


def load_delta_v(cfg: VrefConfig, iload_a: float) -> float:
    """Return load-dependent voltage droop (V).

    Supports optional asymmetric source/sink linear slope when
    ``cfg.load_reg_sink_v_per_a >= 0.0``.

    Args:
        cfg: Reference configuration.
        iload_a: Load current sourced from the reference (A).

    Returns:
        Subtracted output voltage due to load-regulation nonlinearity (V).
    """
    if cfg.load_reg_sink_v_per_a >= 0.0:
        w_src = 0.5 * (1.0 + math.tanh(iload_a / 1.0e-5))
        r_lin = w_src * cfg.load_reg_v_per_a + (1.0 - w_src) * cfg.load_reg_sink_v_per_a
    else:
        r_lin = cfg.load_reg_v_per_a
    return _poly_contribution(
        iload_a,
        linear=r_lin,
        quad=cfg.load_reg2_v_per_a2,
        poly=cfg.load_reg_poly_v,
    )


def _poly_spice_terms(
    x_expr: str,
    prefix: str,
    *,
    linear: float,
    quad: float,
    poly: tuple[float, ...],
    subtract: bool = False,
) -> list[str]:
    """Build ngspice polynomial terms for one independent variable."""
    sign = "-" if subtract else "+"
    terms = [
        f"{sign} {prefix}1*({x_expr})",
        f"{sign} {prefix}2*({x_expr})*({x_expr})",
    ]
    if not poly:
        return terms

    x_pow = f"({x_expr})*({x_expr})"
    for idx, _coeff in enumerate(poly, start=3):
        x_pow = f"({x_pow})*({x_expr})"
        terms.append(f"{sign} {prefix}{idx}*{x_pow}")
    return terms


def temp_spice_expression(delta_t_expr: str, cfg: VrefConfig) -> str:
    """Return a single additive SPICE expression for temperature terms."""
    terms = _poly_spice_terms(
        delta_t_expr,
        "TC",
        linear=cfg.tc1_v_per_c,
        quad=cfg.tc2_v_per_c2,
        poly=cfg.tc_poly_v,
    )
    return " + ".join(term.lstrip("+ ").strip() for term in terms)


def line_spice_expression(delta_vdd_expr: str, cfg: VrefConfig) -> str:
    """Return additive SPICE expression for line-regulation terms."""
    terms = _poly_spice_terms(
        delta_vdd_expr,
        "LINE",
        linear=cfg.line_reg_v_per_v,
        quad=cfg.line_reg2_v_per_v2,
        poly=cfg.line_reg_poly_v,
    )
    return " ".join(terms)


def load_spice_expression(iload_expr: str, cfg: VrefConfig) -> str:
    """Return subtractive SPICE expression for load-regulation terms."""
    terms = _poly_spice_terms(
        iload_expr,
        "LOAD",
        linear=cfg.load_reg_v_per_a,
        quad=cfg.load_reg2_v_per_a2,
        poly=cfg.load_reg_poly_v,
        subtract=True,
    )
    if cfg.load_reg_sink_v_per_a >= 0.0:
        w_src = f"(0.5*(1.0 + tanh(({iload_expr})/1.0e-5)))"
        r_lin = f"({w_src}*LOAD1 + (1.0 - {w_src})*LOAD_SINK)"
        terms[0] = f"- {r_lin}*({iload_expr})"
    return " ".join(terms)


def _poly_spice_params(prefix: str, poly: tuple[float, ...]) -> dict[str, float]:
    """Return ``.param PREFIXn=...`` values for orders 3 and above."""
    params: dict[str, float] = {}
    for idx, coeff in enumerate(poly, start=3):
        params[f"{prefix}{idx}"] = coeff
    return params


def temp_poly_spice_params(cfg: VrefConfig) -> dict[str, float]:
    """Return ``.param TCn=...`` values for orders 3 and above."""
    return _poly_spice_params("TC", cfg.tc_poly_v)


def line_poly_spice_params(cfg: VrefConfig) -> dict[str, float]:
    """Return ``.param LINEn=...`` values for orders 3 and above."""
    return _poly_spice_params("LINE", cfg.line_reg_poly_v)


def load_poly_spice_params(cfg: VrefConfig) -> dict[str, float]:
    """Return ``.param LOADn=...`` values for orders 3 and above."""
    return _poly_spice_params("LOAD", cfg.load_reg_poly_v)


def fit_polynomial(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    *,
    max_order: int = 1,
) -> tuple[float, ...]:
    """Fit polynomial coefficients for ``y = sum_k c_k x^k``.

    Args:
        x: Independent variable samples.
        y: Dependent variable samples.
        max_order: Highest polynomial order to fit (minimum 1).

    Returns:
        Tuple ``(c1, c2, ..., cN)``.
    """
    order = max(int(max_order), 1)
    coeffs = np.polyfit(x, y, deg=order)
    ascending = coeffs[::-1]
    return tuple(float(ascending[i]) for i in range(1, order + 1))


def fit_temp_polynomial(
    temp_c: NDArray[np.float64],
    vout_v: NDArray[np.float64],
    t0_c: float,
    *,
    max_order: int = 2,
) -> tuple[float, ...]:
    """Fit polynomial temperature coefficients about ``t0_c``."""
    return fit_polynomial(temp_c - t0_c, vout_v, max_order=max_order)


def configured_temp_fit_order(cfg: VrefConfig) -> int:
    """Return the highest configured temperature polynomial order."""
    order = 2 if cfg.tc2_v_per_c2 != 0.0 else 1
    if cfg.tc_poly_v:
        order = max(order, 2 + len(cfg.tc_poly_v))
    return order
