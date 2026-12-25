"""Metric extraction helpers for bench scripts."""

from __future__ import annotations

from typing import Any

from vref_model.dropout import DropoutResult
from vref_model.iq_shdn import IqShdnResult
from vref_model.line_reg import LineRegResult
from vref_model.load_reg import LoadRegResult
from vref_model.load_step import LoadStepResult
from vref_model.noise import NoiseSimulationResult
from vref_model.psrr import PsrrSimulationResult
from vref_model.startup import StartupResult
from vref_model.temp import TempSweepResult
from vref_model.zout import ZoutResult


def temp_metrics(result: TempSweepResult) -> dict[str, Any]:
    """Extract temperature bench metrics."""
    metrics: dict[str, Any] = {
        "vout_at_t0_v": result["vout_at_t0_v"],
        "tc1_measured_v_per_c": result["tc1_measured_v_per_c"],
        "tc2_measured_v_per_c2": result["tc2_measured_v_per_c2"],
        "peak_error_v": result["peak_error_v"],
        "source": result["source"],
    }
    for idx, coeff in enumerate(result["tc_poly_measured_v"], start=3):
        metrics[f"tc{idx}_measured_v_per_c{idx}"] = coeff
    return metrics


def line_metrics(result: LineRegResult) -> dict[str, Any]:
    """Extract line regulation metrics."""
    return {
        "line_reg_v_per_v": result["line_reg_v_per_v"],
        "vout_at_vdd_nom_v": result["vout_at_vdd_nom_v"],
        "source": result["source"],
    }


def load_metrics(result: LoadRegResult) -> dict[str, Any]:
    """Extract load regulation metrics."""
    return {
        "load_reg_v_per_a": result["load_reg_v_per_a"],
        "r_out_ohm": result["r_out_ohm"],
        "source": result["source"],
    }


def psrr_metrics(result: PsrrSimulationResult) -> dict[str, Any]:
    """Extract PSRR metrics."""
    return {
        "psrr_dc_db": result["psrr_dc_db"],
        "psrr_f_start_hz": result["psrr_f_start_hz"],
        "psrr_f_start_db": result["psrr_f_start_db"],
        "psrr_1hz_db": result["psrr_1hz_db"],
        "psrr_1khz_db": result["psrr_1khz_db"],
        "line_pole_hz": result["line_pole_hz"],
        "source": result["source"],
    }


def noise_metrics(result: NoiseSimulationResult) -> dict[str, Any]:
    """Extract noise metrics."""
    return {
        "en_white_v_per_sqrt_hz": result["en_white_v_per_sqrt_hz"],
        "en_flicker_1hz_v_per_sqrt_hz": result["en_flicker_1hz_v_per_sqrt_hz"],
        "flicker_corner_hz": result["flicker_corner_hz"],
        "integrated_noise_v": result["integrated_noise_v"],
        "source": result["source"],
    }


def startup_metrics(result: StartupResult) -> dict[str, Any]:
    """Extract startup metrics."""
    return {
        "t_settle_s": result["t_settle_s"],
        "converged": result["converged"],
        "overshoot_v": result["overshoot_v"],
        "vout_final_v": result["vout_final_v"],
        "vout_target_v": result["vout_target_v"],
        "source": result["source"],
    }


def dropout_metrics(result: DropoutResult) -> dict[str, Any]:
    """Extract dropout metrics."""
    return {
        "dropout_v": result["dropout_v"],
        "vdd_min_v": result["vdd_min_v"],
        "source": result["source"],
    }


def zout_metrics(result: ZoutResult) -> dict[str, Any]:
    """Extract output impedance metrics."""
    return {
        "zout_dc_ohm": result["zout_dc_ohm"],
        "zout_peak_ohm": result["zout_peak_ohm"],
        "f_peak_hz": result["f_peak_hz"],
        "c_load_f": result["c_load_f"],
        "r_esr_ohm": result["r_esr_ohm"],
        "source": result["source"],
    }


def load_step_metrics(result: LoadStepResult) -> dict[str, Any]:
    """Extract load-step transient metrics."""
    return {
        "undershoot_v": result["undershoot_v"],
        "overshoot_v": result["overshoot_v"],
        "t_recover_s": result["t_recover_s"],
        "i_step_a": result["i_step_a"],
        "c_load_f": result["c_load_f"],
        "r_esr_ohm": result["r_esr_ohm"],
        "source": result["source"],
    }


def iq_shdn_metrics(result: IqShdnResult) -> dict[str, Any]:
    """Extract IQ and dynamic EN/SHDN metrics."""
    return {
        "iq_nom_a": result["iq_nom_a"],
        "iq_shdn_a": result["iq_shdn_a"],
        "t_on_s": result["t_on_s"],
        "t_off_s": result["t_off_s"],
        "source": result["source"],
    }
