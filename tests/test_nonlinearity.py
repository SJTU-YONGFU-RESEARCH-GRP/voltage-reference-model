"""Unit tests for high-order temperature nonlinearity."""

from __future__ import annotations

import pytest

from vref_model.config import VrefConfig
from vref_model.core import dc_vout
from vref_model.nonlinearity import (
    fit_temp_polynomial,
    line_delta_v,
    load_delta_v,
    temp_delta_v,
    temp_spice_expression,
)
from vref_model.temp import simulate_temp_sweep


def test_temp_delta_v_quadratic() -> None:
    """Quadratic curvature adds symmetric bow about t0."""
    cfg = VrefConfig(tc1_ppm_per_c=0.0, tc2_v_per_c2=-1.0e-6)
    assert temp_delta_v(cfg, 10.0) == pytest.approx(-1.0e-4, rel=1e-9)
    assert temp_delta_v(cfg, -10.0) == pytest.approx(-1.0e-4, rel=1e-9)
    assert temp_delta_v(cfg, 0.0) == pytest.approx(0.0, abs=0.0)


def test_temp_delta_v_cubic() -> None:
    """Third-order coefficient produces antisymmetric curvature."""
    cfg = VrefConfig(
        tc1_ppm_per_c=0.0,
        tc2_v_per_c2=0.0,
        tc_poly_v=(2.0e-9,),
    )
    assert temp_delta_v(cfg, 10.0) == pytest.approx(2.0e-6, rel=1e-9)
    assert temp_delta_v(cfg, -10.0) == pytest.approx(-2.0e-6, rel=1e-9)


def test_dc_vout_high_order_matches_polynomial() -> None:
    """Configured polynomial reproduces dc_vout at sample temperatures."""
    cfg = VrefConfig(
        offset_frac=0.0,
        tc1_ppm_per_c=20.0,
        tc2_v_per_c2=-5.0e-7,
        tc_poly_v=(1.0e-10, -2.0e-13),
    )
    for temp_c in (-40.0, 0.0, 25.0, 85.0, 125.0):
        delta_t = temp_c - cfg.t0_c
        expected = cfg.v_nom_v + temp_delta_v(cfg, delta_t)
        assert dc_vout(cfg, temp_c=temp_c) == pytest.approx(expected, rel=1e-12)


def test_temp_spice_expression_includes_high_order_terms() -> None:
    """Generated ngspice expression contains TC3 and TC4 parameters."""
    cfg = VrefConfig(tc_poly_v=(1.0e-9, 2.0e-12))
    expr = temp_spice_expression("temp-T0", cfg)
    assert "TC3" in expr
    assert "TC4" in expr


def test_temp_sweep_reports_high_order_fit() -> None:
    """Temperature sweep reports measured cubic coefficient when configured."""
    cfg = VrefConfig(
        tc1_ppm_per_c=0.0,
        tc2_v_per_c2=0.0,
        tc_poly_v=(5.0e-10,),
    )
    result = simulate_temp_sweep(cfg)
    assert result["tc_poly_measured_v"]
    assert result["tc_poly_measured_v"][0] == pytest.approx(5.0e-10, rel=0.05)


def test_fit_temp_polynomial_recovers_coefficients() -> None:
    """Polynomial fit recovers known coefficients on synthetic data."""
    import numpy as np

    cfg = VrefConfig(
        offset_frac=0.0,
        tc1_ppm_per_c=0.0,
        tc2_v_per_c2=-1.0e-6,
        tc_poly_v=(2.0e-9,),
    )
    temp_c = np.linspace(-40.0, 125.0, 100, dtype=np.float64)
    vout_v = np.array([dc_vout(cfg, temp_c=float(t)) for t in temp_c], dtype=np.float64)
    measured = fit_temp_polynomial(temp_c, vout_v, cfg.t0_c, max_order=3)
    assert measured[1] == pytest.approx(-1.0e-6, rel=0.01)
    assert measured[2] == pytest.approx(2.0e-9, rel=0.01)


def test_line_delta_v_quadratic() -> None:
    """Quadratic line regulation bows output vs supply."""
    cfg = VrefConfig(line_reg_v_per_v=0.0, line_reg2_v_per_v2=1.0e-3)
    assert line_delta_v(cfg, 0.1) == pytest.approx(1.0e-5, rel=1e-9)
    assert line_delta_v(cfg, -0.1) == pytest.approx(1.0e-5, rel=1e-9)


def test_load_delta_v_cubic() -> None:
    """Third-order load regulation increases droop with current cubed."""
    cfg = VrefConfig(
        load_reg_v_per_a=0.0,
        load_reg2_v_per_a2=0.0,
        load_reg_poly_v=(1.0e3,),
    )
    assert load_delta_v(cfg, 0.01) == pytest.approx(1.0e-3, rel=1e-9)


def test_dc_vout_line_load_nonlinearity() -> None:
    """Line and load polynomials combine in dc_vout."""
    cfg = VrefConfig(
        offset_frac=0.0,
        tc1_ppm_per_c=0.0,
        line_reg_v_per_v=1.0e-4,
        line_reg2_v_per_v2=1.0e-3,
        load_reg_v_per_a=0.5,
        load_reg2_v_per_a2=10.0,
    )
    vout = dc_vout(cfg, vdd_v=1.9, iload_a=2e-3)
    delta_vdd = 0.1
    iload = 2e-3
    expected = (
        cfg.v_nom_v
        + line_delta_v(cfg, delta_vdd)
        - load_delta_v(cfg, iload)
    )
    assert vout == pytest.approx(expected, rel=1e-12)
