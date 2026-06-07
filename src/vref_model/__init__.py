"""vref-model: configurable voltage reference behavioral models."""

from vref_model.config import BenchSweepConfig, RailMode, VrefConfig, VrefNoiseConfig
from vref_model.core import dc_vout, line_transfer, z_out_transfer
from vref_model.load_reg import LoadRegResult, simulate_load_reg
from vref_model.model import VrefStepResult, vref_step
from vref_model.noise import NoiseSimulationResult, flicker_corner_hz, simulate_noise
from vref_model.psrr import PsrrSimulationResult, simulate_psrr
from vref_model.startup import StartupResult, simulate_startup
from vref_model.temp import TempSweepResult, simulate_temp_sweep
from vref_model.dropout import DropoutResult, simulate_dropout
from vref_model.line_reg import LineRegResult, simulate_line_reg

__all__ = [
    "BenchSweepConfig",
    "DropoutResult",
    "LineRegResult",
    "LoadRegResult",
    "NoiseSimulationResult",
    "PsrrSimulationResult",
    "RailMode",
    "StartupResult",
    "TempSweepResult",
    "VrefConfig",
    "VrefNoiseConfig",
    "VrefStepResult",
    "dc_vout",
    "flicker_corner_hz",
    "line_transfer",
    "simulate_dropout",
    "simulate_line_reg",
    "simulate_load_reg",
    "simulate_noise",
    "simulate_psrr",
    "simulate_startup",
    "simulate_temp_sweep",
    "vref_step",
    "z_out_transfer",
]
