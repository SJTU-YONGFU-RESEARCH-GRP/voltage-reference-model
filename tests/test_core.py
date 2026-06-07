"""Unit tests for vref_model core equations."""

from __future__ import annotations

import numpy as np
import pytest

from vref_model.config import RailMode, VrefConfig, VrefNoiseConfig
from vref_model.core import dc_vout, dual_rail_outputs, line_transfer
from vref_model.dropout import simulate_dropout
from vref_model.line_reg import simulate_line_reg
from vref_model.load_reg import simulate_load_reg
from vref_model.noise import flicker_corner_hz, simulate_noise
from vref_model.psrr import simulate_psrr
from vref_model.startup import simulate_startup
from vref_model.temp import simulate_temp_sweep


@pytest.fixture
def default_cfg() -> VrefConfig:
    """Return default reference configuration."""
    return VrefConfig()


def test_dc_vout_nominal(default_cfg: VrefConfig) -> None:
    """Nominal output includes trim offset."""
    expected = default_cfg.v_nom_v * (1.0 + default_cfg.offset_frac)
    assert dc_vout(default_cfg) == pytest.approx(expected, rel=1e-9)


def test_dc_vout_temperature(default_cfg: VrefConfig) -> None:
    """Linear TC shifts output with temperature."""
    v_cold = dc_vout(default_cfg, temp_c=0.0)
    v_hot = dc_vout(default_cfg, temp_c=50.0)
    assert v_hot > v_cold


def test_dc_vout_dropout(default_cfg: VrefConfig) -> None:
    """Output tracks headroom below Vdd_min."""
    v_low = dc_vout(default_cfg, vdd_v=1.0)
    assert v_low <= 1.0 - default_cfg.v_headroom_v + 1e-9


def test_dual_rail_single(default_cfg: VrefConfig) -> None:
    """Single-rail mode fixes voutn at vss."""
    vp, vn = dual_rail_outputs(default_cfg)
    assert vn == default_cfg.vss_v
    assert vp == pytest.approx(dc_vout(default_cfg), rel=1e-9)


def test_dual_rail_mismatch() -> None:
    """Dual-rail span mismatch splits rails asymmetrically."""
    cfg = VrefConfig(rail_mode=RailMode.DUAL, rail_mismatch_frac=0.1)
    vp, vn = dual_rail_outputs(cfg)
    assert vp > vn
    assert vp - vn > dc_vout(cfg) - cfg.vss_v


def test_psrr_dc(default_cfg: VrefConfig) -> None:
    """PSRR at DC matches configured value."""
    result = simulate_psrr(default_cfg)
    assert result["psrr_dc_db"] == pytest.approx(default_cfg.psrr_dc_db, rel=0.01)


def test_flicker_corner() -> None:
    """Flicker corner matches thermal/flicker equality."""
    noise = VrefNoiseConfig(
        en_white_v_per_sqrt_hz=10e-9,
        en_flicker_1hz_v_per_sqrt_hz=100e-9,
        en_flicker_ef=1.0,
    )
    assert flicker_corner_hz(noise) == pytest.approx(100.0, rel=0.01)


def test_startup_settling(default_cfg: VrefConfig) -> None:
    """Startup reaches final value within simulation window."""
    result = simulate_startup(default_cfg)
    assert result["vout_final_v"] == pytest.approx(dc_vout(default_cfg), rel=0.01)
    assert result["t_settle_s"] < default_cfg.sweep.startup_duration_s


def test_line_reg_sign(default_cfg: VrefConfig) -> None:
    """Line regulation increases Vout when Vdd increases."""
    result = simulate_line_reg(default_cfg)
    assert result["vout_v"][-1] > result["vout_v"][0]


def test_load_reg_sign(default_cfg: VrefConfig) -> None:
    """Load regulation decreases Vout with load current."""
    result = simulate_load_reg(default_cfg)
    assert result["vout_v"][-1] < result["vout_v"][0]


def test_temp_sweep_peak_error(default_cfg: VrefConfig) -> None:
    """Temperature sweep reports finite peak error."""
    result = simulate_temp_sweep(default_cfg)
    assert result["peak_error_v"] >= 0.0


def test_dropout_voltage(default_cfg: VrefConfig) -> None:
    """Dropout bench finds supply in dropout region."""
    result = simulate_dropout(default_cfg)
    assert result["dropout_v"] <= default_cfg.vdd_nom_v


def test_noise_integrated(default_cfg: VrefConfig) -> None:
    """Integrated noise is positive when enabled."""
    result = simulate_noise(default_cfg)
    assert result["integrated_noise_v"] > 0.0


def test_line_transfer_shape(default_cfg: VrefConfig) -> None:
    """Line transfer rolls off at high frequency."""
    f = np.array([1.0, 1e7], dtype=np.float64)
    h = line_transfer(default_cfg, f)
    assert abs(h[0]) > abs(h[1])
