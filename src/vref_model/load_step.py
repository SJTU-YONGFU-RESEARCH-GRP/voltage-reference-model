"""Transient load-step characterization bench (0 -> I_step -> 0 with C_LOAD + R_ESR)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from vref_model.config import VrefConfig
from vref_model.core import dc_vout
from vref_model.plot_style import FIGSIZE, LINE_COLORS, LINEWIDTH_MAIN, apply_rcparams, apply_style


class LoadStepResult(TypedDict):
    """Load-step transient simulation bundle."""

    time_s: NDArray[np.float64]
    iload_a: NDArray[np.float64]
    vout_v: NDArray[np.float64]
    vout_nom_v: float
    undershoot_v: float
    overshoot_v: float
    t_recover_s: float
    i_step_a: float
    c_load_f: float
    r_esr_ohm: float
    source: str


def load_step_stimulus(
    time_s: NDArray[np.float64],
    *,
    i_step_a: float,
    t_start_s: float,
    t_edge_s: float,
    t_pulse_s: float,
) -> NDArray[np.float64]:
    """Evaluate piecewise-linear load current pulse ``0 -> i_step_a -> 0``."""
    t_fall = t_start_s + t_pulse_s
    edge = max(t_edge_s, 1.0e-12)
    knots_t = np.array(
        [0.0, t_start_s, t_start_s + edge, t_fall, t_fall + edge],
        dtype=np.float64,
    )
    knots_i = np.array([0.0, 0.0, i_step_a, i_step_a, 0.0], dtype=np.float64)
    return np.interp(time_s, knots_t, knots_i, left=0.0, right=0.0).astype(np.float64)


def _compute_recovery_time(
    time_s: NDArray[np.float64],
    vout_v: NDArray[np.float64],
    *,
    t_start_s: float,
    t_fall_s: float,
    v_nom_v: float,
    undershoot_v: float,
) -> float:
    """Return linearly interpolated time after ``t_start_s`` to settle within 5% of step."""
    mask = (time_s >= t_start_s) & (time_s <= t_fall_s)
    t_win = time_s[mask]
    v_win = vout_v[mask]
    if len(t_win) < 2:
        return 0.0
    v_target = float(v_win[-1])
    dv_ref = max(abs(v_nom_v - v_target), undershoot_v, 1.0e-6)
    band = max(0.05 * dv_ref, 1.0e-6)
    err = np.abs(v_win - v_target)
    outside = np.where(err > band)[0]
    if len(outside) == 0:
        return 0.0
    last_out = int(outside[-1])
    if last_out + 1 >= len(t_win):
        return float(t_win[-1] - t_start_s)
    e0 = float(err[last_out])
    e1 = float(err[last_out + 1])
    t0 = float(t_win[last_out])
    t1 = float(t_win[last_out + 1])
    if abs(e0 - e1) <= 1.0e-30:
        return float(max(0.0, t1 - t_start_s))
    frac = (e0 - band) / (e0 - e1)
    return float(max(0.0, (t0 + frac * (t1 - t0)) - t_start_s))


def build_load_step_result(
    cfg: VrefConfig,
    time_s: NDArray[np.float64],
    vout_v: NDArray[np.float64],
    *,
    iload_a: NDArray[np.float64] | None = None,
    i_step_a: float | None = None,
    c_load_f: float | None = None,
    r_esr_ohm: float | None = None,
    source: str = "python",
) -> LoadStepResult:
    """Build a :class:`LoadStepResult` from simulated ``(time_s, vout_v)`` arrays."""
    t_arr = np.asarray(time_s, dtype=np.float64)
    v_arr = np.asarray(vout_v, dtype=np.float64)
    order = np.argsort(t_arr)
    t_arr = t_arr[order]
    v_arr = v_arr[order]

    i_step = cfg.sweep.load_step_i_a if i_step_a is None else float(i_step_a)
    c_load = cfg.sweep.load_step_c_load_f if c_load_f is None else float(c_load_f)
    r_esr = cfg.sweep.load_step_r_esr_ohm if r_esr_ohm is None else float(r_esr_ohm)
    t_start = cfg.sweep.load_step_t_start_s
    t_edge = cfg.sweep.load_step_t_edge_s
    t_pulse = cfg.sweep.load_step_t_pulse_s
    t_fall = t_start + t_pulse

    if iload_a is None:
        i_arr = load_step_stimulus(
            t_arr,
            i_step_a=i_step,
            t_start_s=t_start,
            t_edge_s=t_edge,
            t_pulse_s=t_pulse,
        )
    else:
        i_arr = np.asarray(iload_a, dtype=np.float64)[order]

    v_nom = float(v_arr[0])
    on_mask = (t_arr >= t_start) & (t_arr <= t_fall)
    off_mask = t_arr >= t_fall
    undershoot = float(max(0.0, v_nom - float(np.min(v_arr[on_mask])))) if np.any(on_mask) else 0.0
    overshoot = (
        float(max(0.0, float(np.max(v_arr[off_mask])) - v_nom)) if np.any(off_mask) else 0.0
    )
    t_recover = _compute_recovery_time(
        t_arr,
        v_arr,
        t_start_s=t_start,
        t_fall_s=t_fall,
        v_nom_v=v_nom,
        undershoot_v=undershoot,
    )
    return LoadStepResult(
        time_s=t_arr,
        iload_a=i_arr,
        vout_v=v_arr,
        vout_nom_v=v_nom,
        undershoot_v=undershoot,
        overshoot_v=overshoot,
        t_recover_s=t_recover,
        i_step_a=i_step,
        c_load_f=c_load,
        r_esr_ohm=r_esr,
        source=source,
    )


def _has_nonlinear_load(cfg: VrefConfig) -> bool:
    """Return True when DC load regulation departs from linear ``r_out_ohm * iload``."""
    return (
        abs(cfg.load_reg_v_per_a - cfg.effective_r_out_ohm()) > 1.0e-12
        or cfg.load_reg_sink_v_per_a >= 0.0
        or cfg.load_reg2_v_per_a2 != 0.0
        or bool(cfg.load_reg_poly_v)
        or cfg.isc_src_a > 0.0
        or cfg.isc_sink_a > 0.0
    )


def simulate_load_step(
    cfg: VrefConfig,
    *,
    i_step_a: float | None = None,
    c_load_f: float | None = None,
    r_esr_ohm: float | None = None,
) -> LoadStepResult:
    """Simulate transient ``0 -> I_step -> 0`` load step via exact trapezoidal ODE integration."""
    i_step = cfg.sweep.load_step_i_a if i_step_a is None else float(i_step_a)
    c_load = cfg.sweep.load_step_c_load_f if c_load_f is None else float(c_load_f)
    r_esr = cfg.sweep.load_step_r_esr_ohm if r_esr_ohm is None else float(r_esr_ohm)
    t_start = cfg.sweep.load_step_t_start_s
    t_edge = cfg.sweep.load_step_t_edge_s
    t_pulse = cfg.sweep.load_step_t_pulse_s
    t_stop = cfg.sweep.load_step_duration_s
    n_pts = max(int(cfg.sweep.load_step_points), 10)

    time_s = np.linspace(0.0, t_stop, n_pts, dtype=np.float64)
    i_ext = load_step_stimulus(
        time_s,
        i_step_a=i_step,
        t_start_s=t_start,
        t_edge_s=t_edge,
        t_pulse_s=t_pulse,
    )

    v_0 = dc_vout(cfg, iload_a=0.0)
    r_out = cfg.effective_r_out_ohm()
    wp = 2.0 * math.pi * max(cfg.load_pole_hz, 1.0)
    if cfg.z_out_zero_hz > 0.0:
        wz = 2.0 * math.pi * cfg.z_out_zero_hz
        k_z = (wp / wz) - 1.0
        r_inf = r_out * (wp / wz)
    else:
        k_z = -1.0
        r_inf = 0.0

    use_nl = _has_nonlinear_load(cfg)

    def v_nl(i_val: float) -> float:
        if not use_nl:
            return 0.0
        return (v_0 - dc_vout(cfg, iload_a=i_val)) - r_out * i_val

    vout = np.empty(n_pts, dtype=np.float64)

    if c_load <= 0.0:
        x_state = 0.0
        vout[0] = v_0
        for idx in range(n_pts - 1):
            dt = float(time_s[idx + 1] - time_s[idx])
            i0 = float(i_ext[idx])
            i1 = float(i_ext[idx + 1])
            half_w = 0.5 * dt * wp
            x_state = ((1.0 - half_w) * x_state + half_w * r_out * (i0 + i1)) / (1.0 + half_w)
            vout[idx + 1] = v_0 - v_nl(i1) - r_inf * i1 + k_z * x_state
        return build_load_step_result(
            cfg,
            time_s,
            vout,
            iload_a=i_ext,
            i_step_a=i_step,
            c_load_f=c_load,
            r_esr_ohm=r_esr,
            source="python",
        )

    r_sum = r_inf + r_esr
    if r_sum <= 1.0e-12:
        # Pure capacitive Z_out_int + lossless C_LOAD: 1st-order RC with C_tot = C_LOAD + C_int
        c_tot = c_load + 1.0 / max(wp * r_out, 1.0e-30)
        x_state = 0.0
        vout[0] = v_0
        for idx in range(n_pts - 1):
            dt = float(time_s[idx + 1] - time_s[idx])
            i0 = float(i_ext[idx])
            i1 = float(i_ext[idx + 1])
            a_c = 0.5 * dt / (c_tot * r_out)
            x_state = ((1.0 - a_c) * x_state + (0.5 * dt / c_tot) * (i0 + i1)) / (1.0 + a_c)
            vout[idx + 1] = v_0 - x_state
        return build_load_step_result(
            cfg,
            time_s,
            vout,
            iload_a=i_ext,
            i_step_a=i_step,
            c_load_f=c_load,
            r_esr_ohm=r_esr,
            source="python",
        )

    # General 2-state system y = [u_c, X]^T with trapezoidal rule
    a_mat = np.array(
        [
            [-1.0 / (c_load * r_sum), -k_z / (c_load * r_sum)],
            [wp * r_out / r_sum, -wp * (r_out + r_esr) / r_sum],
        ],
        dtype=np.float64,
    )
    b_vec = np.array(
        [
            r_inf / (c_load * r_sum),
            wp * r_out * r_esr / r_sum,
        ],
        dtype=np.float64,
    )
    eye2 = np.eye(2, dtype=np.float64)

    def _solve_ic(u_c_val: float, x_val: float, i_ext_val: float) -> float:
        i_c = (u_c_val + k_z * x_val - r_inf * i_ext_val) / r_sum
        if not use_nl:
            return i_c
        for _ in range(4):
            i_v = i_ext_val + i_c
            v_n = v_nl(i_v)
            dv = (v_nl(i_v + 1.0e-7) - v_n) / 1.0e-7
            f_val = r_sum * i_c + v_n - (u_c_val + k_z * x_val - r_inf * i_ext_val)
            df_val = r_sum + dv
            if abs(df_val) < 1.0e-12:
                break
            step = f_val / df_val
            i_c -= step
            if abs(step) < 1.0e-12:
                break
        return i_c

    y = np.zeros(2, dtype=np.float64)
    vout[0] = v_0
    dt_prev = -1.0
    lhs_inv = eye2
    rhs_mat = eye2

    for idx in range(n_pts - 1):
        dt = float(time_s[idx + 1] - time_s[idx])
        i0 = float(i_ext[idx])
        i1 = float(i_ext[idx + 1])
        if not use_nl:
            if abs(dt - dt_prev) > 1.0e-18:
                lhs_inv = np.linalg.inv(eye2 - 0.5 * dt * a_mat)
                rhs_mat = eye2 + 0.5 * dt * a_mat
                dt_prev = dt
            y = lhs_inv @ (rhs_mat @ y + 0.5 * dt * b_vec * (i0 + i1))
        else:
            # Predictor-corrector trapezoidal step with nonlinear DC load droop
            i_c0 = _solve_ic(float(y[0]), float(y[1]), i0)
            f0 = np.array(
                [-i_c0 / c_load, wp * (r_out * (i0 + i_c0) - float(y[1]))],
                dtype=np.float64,
            )
            if abs(dt - dt_prev) > 1.0e-18:
                lhs_inv = np.linalg.inv(eye2 - 0.5 * dt * a_mat)
                rhs_mat = eye2 + 0.5 * dt * a_mat
                dt_prev = dt
            y_pred = lhs_inv @ (rhs_mat @ y + 0.5 * dt * b_vec * (i0 + i1))
            for _ in range(3):
                i_c1 = _solve_ic(float(y_pred[0]), float(y_pred[1]), i1)
                f1 = np.array(
                    [-i_c1 / c_load, wp * (r_out * (i1 + i_c1) - float(y_pred[1]))],
                    dtype=np.float64,
                )
                y_new = y + 0.5 * dt * (f0 + f1)
                if np.max(np.abs(y_new - y_pred)) < 1.0e-12:
                    y_pred = y_new
                    break
                y_pred = y_new
            y = y_pred

        i_c_next = _solve_ic(float(y[0]), float(y[1]), i1)
        u_out = float(y[0]) - r_esr * i_c_next
        vout[idx + 1] = v_0 - u_out

    return build_load_step_result(
        cfg,
        time_s,
        vout,
        iload_a=i_ext,
        i_step_a=i_step,
        c_load_f=c_load,
        r_esr_ohm=r_esr,
        source="python",
    )


def plot_load_step(result: LoadStepResult, path: Path) -> Path:
    """Plot load-step output voltage deviation and load current pulse."""
    apply_rcparams()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(FIGSIZE[0], FIGSIZE[1] * 1.25), sharex=True)
    t_us = result["time_s"] * 1.0e6
    dv_mv = (result["vout_v"] - result["vout_nom_v"]) * 1.0e3
    ax1.plot(t_us, dv_mv, color=LINE_COLORS["primary"], lw=LINEWIDTH_MAIN)
    ax1.set_ylabel("ΔVout (mV)")
    ax1.set_title("Load-Step Transient Response")
    apply_style(ax1)

    ax2.plot(t_us, result["iload_a"] * 1.0e3, color=LINE_COLORS["secondary"], lw=LINEWIDTH_MAIN)
    ax2.set_xlabel("Time (µs)")
    ax2.set_ylabel("Iload (mA)")
    apply_style(ax2)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
