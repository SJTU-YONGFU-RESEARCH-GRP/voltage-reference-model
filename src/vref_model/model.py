"""Time-stepping helpers for the voltage reference macromodel."""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from vref_model.config import VrefConfig
from vref_model.core import dc_vout, dual_rail_outputs


class VrefStepResult(TypedDict):
    """Single time-step reference output bundle."""

    vout_v: float
    voutp_v: float
    voutn_v: float
    vout_dc_v: float


def vref_step(
    cfg: VrefConfig,
    *,
    time_s: float,
    vdd_v: float | None = None,
    iload_a: float = 0.0,
    temp_c: float | None = None,
    enabled: bool = True,
    t_enable_s: float = 0.0,
) -> VrefStepResult:
    """Evaluate reference output at one time instant including startup.

    Args:
        cfg: Reference configuration.
        time_s: Simulation time (s).
        vdd_v: Supply voltage (V).
        iload_a: Load current (A).
        temp_c: Temperature (°C).
        enabled: When False, output remains at ``v_init_v``.
        t_enable_s: Time when enable rises.

    Returns:
        Step result with single and dual-rail outputs.
    """
    vout_dc = dc_vout(cfg, vdd_v=vdd_v, iload_a=iload_a, temp_c=temp_c)
    voutp_dc, voutn_dc = dual_rail_outputs(cfg, vdd_v=vdd_v, iload_a=iload_a, temp_c=temp_c)

    if not enabled or time_s < t_enable_s:
        return VrefStepResult(
            vout_v=cfg.v_init_v,
            voutp_v=cfg.v_init_v,
            voutn_v=cfg.vss_v,
            vout_dc_v=vout_dc,
        )

    tau = max(cfg.tau_start_s, 1.0e-30)
    t_rel = time_s - t_enable_s
    alpha = 1.0 - np.exp(-t_rel / tau)
    vout = vout_dc * alpha + cfg.v_init_v * (1.0 - alpha)
    voutp = voutp_dc * alpha + cfg.v_init_v * (1.0 - alpha)
    voutn = voutn_dc * alpha + cfg.vss_v * (1.0 - alpha)

    return VrefStepResult(
        vout_v=float(vout),
        voutp_v=float(voutp),
        voutn_v=float(voutn),
        vout_dc_v=vout_dc,
    )


def simulate_vout_waveform(
    cfg: VrefConfig,
    time_s: NDArray[np.float64],
    *,
    vdd_t: NDArray[np.float64] | None = None,
    iload_t: NDArray[np.float64] | None = None,
    temp_c_t: NDArray[np.float64] | None = None,
    enabled: bool = True,
    t_enable_s: float = 0.0,
) -> NDArray[np.float64]:
    """Vectorized reference output vs time."""
    n = len(time_s)
    vdd = np.full(n, cfg.vdd_nom_v, dtype=np.float64) if vdd_t is None else vdd_t
    iload = np.zeros(n, dtype=np.float64) if iload_t is None else iload_t
    temp = np.full(n, cfg.t0_c, dtype=np.float64) if temp_c_t is None else temp_c_t
    vout = np.empty(n, dtype=np.float64)
    for idx in range(n):
        step = vref_step(
            cfg,
            time_s=float(time_s[idx]),
            vdd_v=float(vdd[idx]),
            iload_a=float(iload[idx]),
            temp_c=float(temp[idx]),
            enabled=enabled,
            t_enable_s=t_enable_s,
        )
        vout[idx] = step["vout_v"]
    return vout
