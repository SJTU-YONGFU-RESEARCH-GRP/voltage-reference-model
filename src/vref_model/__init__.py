"""vref-model: configurable voltage reference behavioral models."""

from vref_model.config import BenchSweepConfig, RailMode, VrefConfig, VrefNoiseConfig
from vref_model.core import (
    dc_iq,
    dc_temp_out,
    dc_vout,
    drift_delta_v,
    line_transfer,
    z_out_transfer,
)
from vref_model.dropout import DropoutResult, simulate_dropout
from vref_model.iq_shdn import IqShdnResult, simulate_iq_shdn
from vref_model.line_reg import LineRegResult, simulate_line_reg
from vref_model.load_reg import LoadRegResult, simulate_load_reg
from vref_model.load_step import LoadStepResult, simulate_load_step
from vref_model.model import VrefStepResult, vref_step
from vref_model.noise import NoiseSimulationResult, flicker_corner_hz, simulate_noise
from vref_model.psrr import PsrrSimulationResult, simulate_psrr
from vref_model.shunt import (
    ShuntIvResult,
    ShuntNoiseResult,
    ShuntSweepConfig,
    ShuntTempResult,
    ShuntVrefConfig,
    ShuntZoutResult,
    shunt_ik_dc,
    shunt_noise_density,
    shunt_z_ka_transfer,
    simulate_shunt_iv,
    simulate_shunt_noise,
    simulate_shunt_temp,
    simulate_shunt_zout,
    solve_shunt_vka,
)
from vref_model.startup import StartupResult, simulate_startup
from vref_model.temp import TempSweepResult, simulate_temp_sweep
from vref_model.zout import ZoutResult, closed_loop_zout_transfer, simulate_zout

__all__ = [
    "BenchSweepConfig",
    "DropoutResult",
    "IqShdnResult",
    "LineRegResult",
    "LoadRegResult",
    "LoadStepResult",
    "NoiseSimulationResult",
    "PsrrSimulationResult",
    "RailMode",
    "ShuntIvResult",
    "ShuntNoiseResult",
    "ShuntSweepConfig",
    "ShuntTempResult",
    "ShuntVrefConfig",
    "ShuntZoutResult",
    "StartupResult",
    "TempSweepResult",
    "VrefConfig",
    "VrefNoiseConfig",
    "VrefStepResult",
    "ZoutResult",
    "closed_loop_zout_transfer",
    "dc_iq",
    "dc_temp_out",
    "dc_vout",
    "drift_delta_v",
    "flicker_corner_hz",
    "line_transfer",
    "shunt_ik_dc",
    "shunt_noise_density",
    "shunt_z_ka_transfer",
    "simulate_dropout",
    "simulate_iq_shdn",
    "simulate_line_reg",
    "simulate_load_reg",
    "simulate_load_step",
    "simulate_noise",
    "simulate_psrr",
    "simulate_shunt_iv",
    "simulate_shunt_noise",
    "simulate_shunt_temp",
    "simulate_shunt_zout",
    "simulate_startup",
    "simulate_temp_sweep",
    "simulate_zout",
    "solve_shunt_vka",
    "vref_step",
    "z_out_transfer",
]
