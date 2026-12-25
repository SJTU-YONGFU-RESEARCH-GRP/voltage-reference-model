"""Time-stepping helpers for the voltage reference macromodel."""

from __future__ import annotations

import math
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


def dynamic_en_activation(v_en_rel_v: float, v_en_th_v: float) -> float:
    """Smooth enable activation ``en_act(V_en)`` matching Verilog-A and ngspice."""
    return 0.5 * (1.0 + math.tanh((v_en_rel_v - v_en_th_v) / 0.02))


def dynamic_en_tau_s(cfg: VrefConfig, en_act: float) -> float:
    """Effective enable RC time constant ``tau_eff(en_act)`` matching VA/ngspice."""
    tau_on = max(cfg.tau_start_s, 1.0e-30)
    tau_off = cfg.tau_shdn_s if cfg.tau_shdn_s > 0.0 else tau_on
    return float(en_act * tau_on + (1.0 - en_act) * tau_off)


def vref_step(
    cfg: VrefConfig,
    *,
    time_s: float,
    vdd_v: float | None = None,
    iload_a: float = 0.0,
    temp_c: float | None = None,
    enabled: bool = True,
    t_enable_s: float = 0.0,
    v_en_v: float | None = None,
) -> VrefStepResult:
    """Evaluate reference output at one time instant including startup/EN dynamics.

    Args:
        cfg: Reference configuration.
        time_s: Simulation time (s).
        vdd_v: Supply voltage (V).
        iload_a: Load current (A).
        temp_c: Temperature (°C).
        enabled: When False, output remains at off state.
        t_enable_s: Time when enable rises.
        v_en_v: Optional explicit enable pin voltage (V); defaults to ``vdd_nom_v``
            when ``enabled`` is True or ``vss_v`` when False.

    Returns:
        Step result with single and dual-rail outputs.
    """
    vout_dc = dc_vout(cfg, vdd_v=vdd_v, iload_a=iload_a, temp_c=temp_c)
    voutp_dc, voutn_dc = dual_rail_outputs(cfg, vdd_v=vdd_v, iload_a=iload_a, temp_c=temp_c)

    if v_en_v is not None:
        v_en_rel = float(v_en_v) - cfg.vss_v
    else:
        v_en_rel = (cfg.vdd_nom_v - cfg.vss_v) if enabled else 0.0

    if cfg.enable_dynamic_en:
        en_act_0 = dynamic_en_activation(0.0, cfg.v_en_th_v)
        if not enabled or time_s < t_enable_s:
            alpha = min(1.0, max(0.0, en_act_0))
        else:
            en_act = dynamic_en_activation(v_en_rel, cfg.v_en_th_v)
            tau_eff = dynamic_en_tau_s(cfg, en_act)
            t_rel = max(time_s - t_enable_s, 0.0)
            alpha_st = en_act + (en_act_0 - en_act) * math.exp(-t_rel / tau_eff)
            alpha = min(1.0, max(0.0, alpha_st))
    else:
        if not enabled or time_s < t_enable_s or v_en_rel <= cfg.v_en_th_v:
            return VrefStepResult(
                vout_v=cfg.v_init_v,
                voutp_v=cfg.v_init_v,
                voutn_v=cfg.vss_v,
                vout_dc_v=vout_dc,
            )
        tau = max(cfg.tau_start_s, 1.0e-30)
        t_rel = time_s - t_enable_s
        alpha = 1.0 - math.exp(-t_rel / tau)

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
    ven_t: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Vectorized reference output vs time."""
    n = len(time_s)
    vdd = np.full(n, cfg.vdd_nom_v, dtype=np.float64) if vdd_t is None else vdd_t
    iload = np.zeros(n, dtype=np.float64) if iload_t is None else iload_t
    temp = np.full(n, cfg.t0_c, dtype=np.float64) if temp_c_t is None else temp_c_t
    vout = np.empty(n, dtype=np.float64)

    if ven_t is not None and cfg.enable_dynamic_en:
        en_act = np.array(
            [dynamic_en_activation(float(v) - cfg.vss_v, cfg.v_en_th_v) for v in ven_t],
            dtype=np.float64,
        )
        tau_eff = np.array(
            [dynamic_en_tau_s(cfg, float(ea)) for ea in en_act],
            dtype=np.float64,
        )
        alpha = np.empty(n, dtype=np.float64)
        if n > 0:
            alpha[0] = en_act[0]
        for idx in range(n - 1):
            dt = float(time_s[idx + 1] - time_s[idx])
            r0 = 1.0 / float(tau_eff[idx])
            r1 = 1.0 / float(tau_eff[idx + 1])
            rhs = float(alpha[idx]) + 0.5 * dt * (
                r0 * (float(en_act[idx]) - float(alpha[idx])) + r1 * float(en_act[idx + 1])
            )
            alpha[idx + 1] = rhs / (1.0 + 0.5 * dt * r1)
        alpha_clamped = np.clip(alpha, 0.0, 1.0)
        for idx in range(n):
            v_dc = dc_vout(
                cfg,
                vdd_v=float(vdd[idx]),
                iload_a=float(iload[idx]),
                temp_c=float(temp[idx]),
            )
            a = float(alpha_clamped[idx])
            vout[idx] = v_dc * a + cfg.v_init_v * (1.0 - a)
        return vout

    for idx in range(n):
        step = vref_step(
            cfg,
            time_s=float(time_s[idx]),
            vdd_v=float(vdd[idx]),
            iload_a=float(iload[idx]),
            temp_c=float(temp[idx]),
            enabled=enabled,
            t_enable_s=t_enable_s,
            v_en_v=None if ven_t is None else float(ven_t[idx]),
        )
        vout[idx] = step["vout_v"]
    return vout
