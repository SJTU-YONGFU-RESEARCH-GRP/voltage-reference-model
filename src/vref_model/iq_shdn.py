"""Quiescent current IQ(T, Vdd) and dynamic EN/SHDN toggle bench."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from vref_model.config import VrefConfig
from vref_model.core import dc_iq, dc_vout
from vref_model.plot_style import FIGSIZE, LINE_COLORS, LINEWIDTH_MAIN, apply_rcparams, apply_style


class IqShdnResult(TypedDict):
    """IQ(T), IQ(Vdd), and dynamic EN/SHDN toggle simulation bundle."""

    temp_c: NDArray[np.float64]
    iq_vs_temp_a: NDArray[np.float64]
    vdd_v: NDArray[np.float64]
    iq_vs_vdd_a: NDArray[np.float64]
    time_s: NDArray[np.float64]
    ven_v: NDArray[np.float64]
    vout_v: NDArray[np.float64]
    idd_a: NDArray[np.float64]
    iq_nom_a: float
    iq_shdn_a: float
    t_on_s: float
    t_off_s: float
    source: str


def iq_shdn_timing(cfg: VrefConfig) -> tuple[float, float, float, float, int]:
    """Return shared ``(t_on_start, t_edge, t_off_start, t_stop, n_points)`` for EN toggle."""
    tau_on = max(cfg.tau_start_s, 1.0e-9)
    tau_off = cfg.tau_shdn_s if cfg.tau_shdn_s > 0.0 else tau_on
    t_on_start = max(2.0 * tau_off, 20.0e-6)
    t_edge = max(0.005 * min(tau_on, tau_off), 1.0e-9)
    t_on_dur = max(10.0 * tau_on, 100.0e-6)
    t_off_start = t_on_start + t_on_dur
    t_off_dur = max(10.0 * tau_off, 100.0e-6)
    t_stop = t_off_start + t_off_dur
    return t_on_start, t_edge, t_off_start, t_stop, 2001


def _en_pulse_waveform(
    time_s: NDArray[np.float64],
    *,
    v_high: float,
    t_on_start: float,
    t_edge: float,
    t_off_start: float,
) -> NDArray[np.float64]:
    """Evaluate piecewise-linear OFF -> ON -> OFF enable waveform."""
    knots_t = np.array(
        [0.0, t_on_start, t_on_start + t_edge, t_off_start, t_off_start + t_edge],
        dtype=np.float64,
    )
    knots_v = np.array([0.0, 0.0, v_high, v_high, 0.0], dtype=np.float64)
    return np.interp(time_s, knots_t, knots_v, left=0.0, right=0.0).astype(np.float64)


def _first_crossing_time(
    time_s: NDArray[np.float64],
    values: NDArray[np.float64],
    threshold: float,
    *,
    rising: bool,
) -> float:
    """Return linearly interpolated first crossing of ``threshold``."""
    if len(time_s) < 2:
        return float(time_s[0]) if len(time_s) else 0.0
    if rising:
        idx_arr = np.where(values >= threshold)[0]
    else:
        idx_arr = np.where(values <= threshold)[0]
    if len(idx_arr) == 0:
        return float(time_s[-1])
    i1 = int(idx_arr[0])
    if i1 == 0:
        return float(time_s[0])
    i0 = i1 - 1
    v0 = float(values[i0])
    v1 = float(values[i1])
    t0 = float(time_s[i0])
    t1 = float(time_s[i1])
    if abs(v1 - v0) <= 1.0e-30:
        return t1
    frac = (threshold - v0) / (v1 - v0)
    return float(t0 + frac * (t1 - t0))


def build_iq_shdn_result(
    cfg: VrefConfig,
    *,
    temp_c: NDArray[np.float64],
    iq_vs_temp_a: NDArray[np.float64],
    vdd_v: NDArray[np.float64],
    iq_vs_vdd_a: NDArray[np.float64],
    time_s: NDArray[np.float64],
    ven_v: NDArray[np.float64],
    vout_v: NDArray[np.float64],
    idd_a: NDArray[np.float64],
    source: str = "python",
) -> IqShdnResult:
    """Build an :class:`IqShdnResult` from simulated DC sweeps and EN toggle transient."""
    t_temp = np.asarray(temp_c, dtype=np.float64)
    iq_temp = np.asarray(iq_vs_temp_a, dtype=np.float64)
    ord_t = np.argsort(t_temp)
    t_temp = t_temp[ord_t]
    iq_temp = iq_temp[ord_t]

    v_vdd = np.asarray(vdd_v, dtype=np.float64)
    iq_vdd = np.asarray(iq_vs_vdd_a, dtype=np.float64)
    ord_v = np.argsort(v_vdd)
    v_vdd = v_vdd[ord_v]
    iq_vdd = iq_vdd[ord_v]

    t_tr = np.asarray(time_s, dtype=np.float64)
    ven = np.asarray(ven_v, dtype=np.float64)
    vout = np.asarray(vout_v, dtype=np.float64)
    idd = np.asarray(idd_a, dtype=np.float64)
    ord_tr = np.argsort(t_tr)
    t_tr = t_tr[ord_tr]
    ven = ven[ord_tr]
    vout = vout[ord_tr]
    idd = idd[ord_tr]

    t_on_start, t_edge, t_off_start, _t_stop, _n_pts = iq_shdn_timing(cfg)
    t_on_ref = t_on_start + t_edge * min(max(cfg.v_en_th_v / max(cfg.vdd_nom_v, 1.0e-9), 0.0), 1.0)
    t_off_ref = t_off_start + t_edge * (
        1.0 - min(max(cfg.v_en_th_v / max(cfg.vdd_nom_v, 1.0e-9), 0.0), 1.0)
    )

    on_win = (t_tr >= t_on_start) & (t_tr <= t_off_start)
    off_win = t_tr >= t_off_start

    v_off = float(vout[0])
    v_on = float(vout[on_win][-1]) if np.any(on_win) else float(np.max(vout))
    span = v_on - v_off

    if abs(span) > 1.0e-9 and np.any(on_win):
        v_90 = v_off + 0.9 * span
        t_cross_on = _first_crossing_time(t_tr[on_win], vout[on_win], v_90, rising=(span > 0.0))
        t_on_s = float(max(0.0, t_cross_on - t_on_ref))
    else:
        t_on_s = 0.0

    if abs(span) > 1.0e-9 and np.any(off_win):
        v_10 = v_off + 0.1 * span
        t_cross_off = _first_crossing_time(t_tr[off_win], vout[off_win], v_10, rising=(span < 0.0))
        t_off_s = float(max(0.0, t_cross_off - t_off_ref))
    else:
        t_off_s = 0.0

    iq_nom_a = float(np.interp(cfg.t0_c, t_temp, iq_temp))
    iq_shdn_a = float(idd[0])

    return IqShdnResult(
        temp_c=t_temp,
        iq_vs_temp_a=iq_temp,
        vdd_v=v_vdd,
        iq_vs_vdd_a=iq_vdd,
        time_s=t_tr,
        ven_v=ven,
        vout_v=vout,
        idd_a=idd,
        iq_nom_a=iq_nom_a,
        iq_shdn_a=iq_shdn_a,
        t_on_s=t_on_s,
        t_off_s=t_off_s,
        source=source,
    )


def simulate_iq_shdn(cfg: VrefConfig) -> IqShdnResult:
    """Simulate IQ(T), IQ(Vdd), and dynamic EN toggle (OFF -> ON -> OFF)."""
    temp_c = np.linspace(
        cfg.sweep.temp_start_c,
        cfg.sweep.temp_stop_c,
        cfg.sweep.temp_points,
        dtype=np.float64,
    )
    iq_vs_temp = np.array(
        [dc_iq(cfg, temp_c=float(t), v_en_v=cfg.vdd_nom_v) for t in temp_c],
        dtype=np.float64,
    )

    vdd_v = np.linspace(
        cfg.vdd_nom_v * cfg.sweep.vdd_scale_start,
        cfg.vdd_nom_v * cfg.sweep.vdd_scale_stop,
        cfg.sweep.vdd_points,
        dtype=np.float64,
    )
    iq_vs_vdd = np.array(
        [dc_iq(cfg, vdd_v=float(v), v_en_v=cfg.vdd_nom_v) for v in vdd_v],
        dtype=np.float64,
    )

    t_on_start, t_edge, t_off_start, t_stop, n_pts = iq_shdn_timing(cfg)
    time_s = np.linspace(0.0, t_stop, n_pts, dtype=np.float64)
    ven_v = _en_pulse_waveform(
        time_s,
        v_high=cfg.vdd_nom_v,
        t_on_start=t_on_start,
        t_edge=t_edge,
        t_off_start=t_off_start,
    )

    tau_on = max(cfg.tau_start_s, 1.0e-30)
    tau_off = cfg.tau_shdn_s if cfg.tau_shdn_s > 0.0 else tau_on
    v_lim = dc_vout(cfg)
    iq_on_nom = max(0.0, cfg.iq_a)
    iq_shdn_nom = max(0.0, cfg.iq_shdn_a)

    en_act = np.array(
        [0.5 * (1.0 + math.tanh((float(v) - cfg.v_en_th_v) / 0.02)) for v in ven_v],
        dtype=np.float64,
    )
    tau_eff = en_act * tau_on + (1.0 - en_act) * tau_off

    alpha = np.empty(n_pts, dtype=np.float64)
    alpha[0] = en_act[0]
    for idx in range(n_pts - 1):
        dt = float(time_s[idx + 1] - time_s[idx])
        r0 = 1.0 / float(tau_eff[idx])
        r1 = 1.0 / float(tau_eff[idx + 1])
        rhs = float(alpha[idx]) + 0.5 * dt * (
            r0 * (float(en_act[idx]) - float(alpha[idx])) + r1 * float(en_act[idx + 1])
        )
        alpha[idx + 1] = rhs / (1.0 + 0.5 * dt * r1)

    alpha_clamped = np.clip(alpha, 0.0, 1.0)
    vout_v = v_lim * alpha_clamped + cfg.v_init_v * (1.0 - alpha_clamped)
    idd_a = en_act * iq_on_nom + (1.0 - en_act) * iq_shdn_nom

    return build_iq_shdn_result(
        cfg,
        temp_c=temp_c,
        iq_vs_temp_a=iq_vs_temp,
        vdd_v=vdd_v,
        iq_vs_vdd_a=iq_vs_vdd,
        time_s=time_s,
        ven_v=ven_v,
        vout_v=vout_v,
        idd_a=idd_a,
        source="python",
    )


def plot_iq_shdn(result: IqShdnResult, path: Path) -> Path:
    """Plot IQ(T), IQ(Vdd), and dynamic EN toggle waveform."""
    apply_rcparams()
    fig, axes = plt.subplots(1, 3, figsize=(FIGSIZE[0] * 1.45, FIGSIZE[1]))

    axes[0].plot(
        result["temp_c"],
        result["iq_vs_temp_a"] * 1.0e6,
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
    )
    axes[0].set_xlabel("Temperature (°C)")
    axes[0].set_ylabel("IQ (µA)")
    axes[0].set_title("IQ vs Temperature")
    apply_style(axes[0])

    axes[1].plot(
        result["vdd_v"],
        result["iq_vs_vdd_a"] * 1.0e6,
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
    )
    axes[1].set_xlabel("Vdd (V)")
    axes[1].set_ylabel("IQ (µA)")
    axes[1].set_title("IQ vs Supply")
    apply_style(axes[1])

    t_us = result["time_s"] * 1.0e6
    axes[2].plot(
        t_us,
        result["vout_v"],
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
        label="Vout",
    )
    axes[2].set_xlabel("Time (µs)")
    axes[2].set_ylabel("Vout (V)")
    axes[2].set_title("EN Toggle (OFF → ON → OFF)")
    apply_style(axes[2])

    ax2_r = axes[2].twinx()
    ax2_r.plot(
        t_us,
        result["idd_a"] * 1.0e6,
        color=LINE_COLORS["secondary"],
        lw=LINEWIDTH_MAIN * 0.65,
        ls="--",
        label="Idd",
    )
    ax2_r.set_ylabel("Idd (µA)")

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
