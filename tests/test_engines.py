"""Engine integration tests (optional binaries)."""

from __future__ import annotations

import shutil

import pytest

from vref_model.config import VrefConfig
from vref_model.ngspice_engine import NgspiceNotFoundError, find_ngspice_executable, simulate_temp_sweep_ngspice
from vref_model.spectre_engine import simulate_temp_sweep_spectre


@pytest.fixture
def cfg() -> VrefConfig:
    """Default configuration."""
    return VrefConfig()


def test_ngspice_find_or_skip() -> None:
    """ngspice discovery succeeds or raises cleanly."""
    if shutil.which("ngspice") is None:
        with pytest.raises(NgspiceNotFoundError):
            find_ngspice_executable()
    else:
        assert find_ngspice_executable()


def test_ngspice_temp_sweep(cfg: VrefConfig, tmp_path) -> None:
    """ngspice temp sweep returns tagged result."""
    if shutil.which("ngspice") is None:
        pytest.skip("ngspice not installed")
    result = simulate_temp_sweep_ngspice(cfg, tmp_path)
    assert result["source"] == "ngspice"
    assert len(result["temp_c"]) > 0


def test_spectre_temp_sweep(cfg: VrefConfig, tmp_path) -> None:
    """Spectre temp sweep falls back to macromodel."""
    result = simulate_temp_sweep_spectre(cfg, tmp_path)
    assert result["source"] == "spectre"
