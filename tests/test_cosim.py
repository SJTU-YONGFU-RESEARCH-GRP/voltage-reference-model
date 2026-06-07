"""Co-simulation adapter tests."""

from __future__ import annotations

import numpy as np
import pytest

from vref_model.config import VrefConfig, VrefNoiseConfig
from vref_model.cosim import (
    adc_static_with_vref,
    build_vref_waveform,
    comparator_trip_with_vref,
    dac_static_with_vref,
    impaired_adc_vrefs,
    pwl_vref_source,
    resolve_sibling_paths,
)
from vref_model.cosim_stimulus import build_uniform_time_axis, export_pwl_vref


@pytest.fixture
def cfg() -> VrefConfig:
    """Impaired reference configuration."""
    return VrefConfig(tc1_ppm_per_c=20.0, offset_frac=0.002)


def test_build_vref_waveform(cfg: VrefConfig) -> None:
    """Waveform builder returns aligned arrays."""
    time_s = build_uniform_time_axis(1.0, 50)
    wf = build_vref_waveform(cfg, time_s)
    assert len(wf["vout_v"]) == len(time_s)
    assert wf["vout_v"][0] >= cfg.v_init_v


def test_impaired_adc_refs_lsb(cfg: VrefConfig) -> None:
    """Impaired ADC refs produce positive LSB."""
    time_s = build_uniform_time_axis(1.0, 16)
    wf = build_vref_waveform(cfg, time_s)
    refs = impaired_adc_vrefs(wf, bits=10)
    assert np.all(refs["lsb_v"] > 0)


def test_pwl_export(cfg: VrefConfig) -> None:
    """PWL export produces SPICE fragment."""
    time_s = np.array([0.0, 1e-6, 2e-6])
    vout = np.array([0.0, 0.5, 1.0])
    frag = export_pwl_vref(time_s, vout)
    assert frag.startswith("PWL(")


def test_pwl_vref_source_alias(cfg: VrefConfig) -> None:
    """pwl_vref_source wraps export_pwl_vref."""
    time_s = build_uniform_time_axis(1e-6, 3)
    vout = build_vref_waveform(cfg, time_s)["vout_v"]
    assert "PWL(" in pwl_vref_source(time_s, vout)


def test_resolve_sibling_paths() -> None:
    """Sibling paths point to expected directories."""
    paths = resolve_sibling_paths()
    assert paths.adc_root.name == "adc-model"
    assert paths.dac_root.name == "dac-model"
    assert paths.comparator_root.name == "comparator-model"


@pytest.mark.skipif(
    not (resolve_sibling_paths().adc_root / "src" / "adc_model").is_dir(),
    reason="adc-model sibling not present",
)
def test_adc_static_cosim(cfg: VrefConfig) -> None:
    """ADC static cosim runs when adc-model is available."""
    result = adc_static_with_vref(cfg, bits=8)
    assert "peak_inl_lsb" in result


@pytest.mark.skipif(
    not (resolve_sibling_paths().dac_root / "src" / "dac_model").is_dir(),
    reason="dac-model sibling not present",
)
def test_dac_static_cosim(cfg: VrefConfig) -> None:
    """DAC static cosim runs when dac-model is available."""
    result = dac_static_with_vref(cfg, bits=8)
    assert result["peak_dnl_lsb"] >= 0.0


@pytest.mark.skipif(
    not (resolve_sibling_paths().comparator_root / "src" / "comparator_model").is_dir(),
    reason="comparator-model sibling not present",
)
def test_comparator_cosim(cfg: VrefConfig) -> None:
    """Comparator cosim reports offset when sibling present."""
    result = comparator_trip_with_vref(cfg)
    assert result["offset_error_peak_v"] >= 0.0


def test_ideal_ref_zero_tc() -> None:
    """Ideal config yields near-zero static linearity impact for DAC."""
    if not (resolve_sibling_paths().dac_root / "src" / "dac_model").is_dir():
        pytest.skip("dac-model sibling not present")
    ideal = VrefConfig(
        offset_frac=0.0,
        tc1_ppm_per_c=0.0,
        tc2_v_per_c2=0.0,
        noise=VrefNoiseConfig(enable_noise=False),
    )
    result = dac_static_with_vref(ideal, bits=8)
    assert result["peak_inl_lsb"] == pytest.approx(0.0, abs=1e-9)
