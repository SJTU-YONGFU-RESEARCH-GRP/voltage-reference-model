"""Transient load-step characterization bench (0 -> I_step -> 0 with C_LOAD + R_ESR)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from vref_model.config import VrefConfig
from vref_model.core import dc_vout, z_out_dc_and_ac_base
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
    """Return True when DC load droop departs from linear ``r_dc0 * iload``."""
    return (
        cfg.load_reg_sink_v_per_a >= 0.0
        or cfg.load_reg2_v_per_a2 != 0.0
        or bool(cfg.load_reg_poly_v)
        or cfg.isc_src_a > 0.0
        or cfg.isc_sink_a > 0.0
        or cfg.v_dropout_smooth_v > 0.0
        or cfg.vdd_nom_v < cfg.vdd_min_v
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
    r_dc0, r_ac_base = z_out_dc_and_ac_base(cfg)
    wp = 2.0 * math.pi * max(cfg.load_pole_hz, 1.0)
    if r_ac_base > 0.0 and cfg.load_pole_hz > 0.0:
        if cfg.z_out_zero_hz > 0.0:
            wz = 2.0 * math.pi * cfg.z_out_zero_hz
            k_z = (wp / wz) - 1.0
        else:
            k_z = -1.0
    else:
        k_z = 0.0

    use_nl = _has_nonlinear_load(cfg)

    def g_dc(i_val: float) -> float:
        if not use_nl:
            return r_dc0 * i_val
        return v_0 - dc_vout(cfg, iload_a=i_val)

    vout = np.empty(n_pts, dtype=np.float64)
    vout[0] = v_0

    if c_load <= 0.0:
        x_state = 0.0
        for idx in range(n_pts - 1):
            dt = float(time_s[idx + 1] - time_s[idx])
            i0 = float(i_ext[idx])
            i1 = float(i_ext[idx + 1])
            half_w = 0.5 * dt * wp
            x_state = (
                (1.0 - half_w) * x_state + half_w * r_ac_base * (i0 + i1)
            ) / (1.0 + half_w)
            vout[idx + 1] = v_0 - g_dc(i1) - k_z * (r_ac_base * i1 - x_state)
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

    # Exact implicit trapezoidal companion-model solver for all C_LOAD > 0
    # (including lossless R_ESR = 0 and Z_OUT_ZERO_HZ = 0, with full nonlinear DC droop & ISC clamp)
    def _solve_idev(
        i_guess: float,
        r_eff_step: float,
        rhs: float,
        i_scale: float,
    ) -> float:
        if not use_nl:
            denom = r_dc0 + r_eff_step
            return rhs / denom if abs(denom) > 1.0e-30 else i_guess

        def f_eval(i_val: float) -> float:
            return g_dc(i_val) + r_eff_step * i_val - rhs

        # Fast damped Newton first, with bracketed hybrid fallback for sharp ISC corners
        i_cur = i_guess
        f_cur = f_eval(i_cur)
        if abs(f_cur) <= 1.0e-13:
            return i_cur

        # Establish a monotone bracket [lo, hi] around i_cur if possible
        span = max(1.0e-4, 0.1 * i_scale)
        lo = i_cur
        hi = i_cur
        f_lo = f_cur
        f_hi = f_cur
        if f_cur < 0.0:
            for _ in range(50):
                hi = lo + span
                f_hi = f_eval(hi)
                if f_hi >= 0.0:
                    break
                lo = hi
                f_lo = f_hi
                span *= 2.0
        else:
            for _ in range(50):
                lo = hi - span
                f_lo = f_eval(lo)
                if f_lo <= 0.0:
                    break
                hi = lo
                f_hi = f_lo
                span *= 2.0

        bracketed = f_lo <= 0.0 <= f_hi
        if bracketed:
            i_cur = 0.5 * (lo + hi)
            for _ in range(80):
                f_cur = f_eval(i_cur)
                if abs(f_cur) <= 1.0e-13 or (hi - lo) <= 1.0e-13 * max(1.0, abs(i_cur)):
                    return i_cur
                if f_cur < 0.0:
                    lo = i_cur
                else:
                    hi = i_cur
                di = max(1.0e-9, 1.0e-6 * max(abs(i_cur), i_scale))
                df = (f_eval(i_cur + di) - f_eval(i_cur - di)) / (2.0 * di)
                if df > 1.0e-15:
                    cand = i_cur - f_cur / df
                    if lo < cand < hi:
                        i_cur = cand
                        continue
                i_cur = 0.5 * (lo + hi)
            if abs(f_eval(i_cur)) <= 1.0e-9 * max(1.0, abs(rhs)):
                return i_cur

        # Non-bracketed damped Newton fallback with strict residual verification
        res_tol = 1.0e-9 * max(1.0, abs(rhs))
        for _ in range(40):
            if abs(f_cur) <= 1.0e-13:
                return i_cur
            di = max(1.0e-9, 1.0e-6 * max(abs(i_cur), i_scale))
            df = (f_eval(i_cur + di) - f_eval(i_cur - di)) / (2.0 * di)
            if abs(df) <= 1.0e-15:
                break
            raw_step = f_cur / df
            alpha = 1.0
            improved = False
            while alpha >= 1.0 / 1024.0:
                cand_i = i_cur - alpha * raw_step
                cand_f = f_eval(cand_i)
                if abs(cand_f) < abs(f_cur):
                    i_cur = cand_i
                    f_cur = cand_f
                    improved = True
                    break
                alpha *= 0.5
            if not improved:
                break
            if abs(alpha * raw_step) <= 1.0e-13 and abs(f_cur) <= res_tol:
                return i_cur
        if abs(f_cur) > res_tol:
            raise RuntimeError(
                f"load_step implicit solver failed to converge "
                f"(residual={f_cur:.3e} V > {res_tol:.3e} V)"
            )
        return i_cur

    u_c = 0.0
    i_c = 0.0
    x_state = 0.0
    i_dev = 0.0
    i_scale = max(abs(i_step), 1.0e-3)

    for idx in range(n_pts - 1):
        dt = float(time_s[idx + 1] - time_s[idx])
        i1 = float(i_ext[idx + 1])
        r_c = 0.5 * dt / c_load
        h = 0.5 * dt * wp
        a_x = (h / (1.0 + h)) * r_ac_base

        u_c_hist = u_c - r_c * i_c
        x_hist = ((1.0 - h) * x_state + h * r_ac_base * i_dev) / (1.0 + h)

        r_eff_step = r_c + r_esr + (k_z * r_ac_base) / (1.0 + h)
        rhs = u_c_hist + (r_c + r_esr) * i1 + k_z * x_hist

        i_dev_next = _solve_idev(i_dev, r_eff_step, rhs, i_scale)
        i_c_next = i_dev_next - i1
        u_c_next = u_c_hist - r_c * i_c_next
        x_next = x_hist + a_x * i_dev_next
        u_out_next = u_c_next - r_esr * i_c_next

        u_c = u_c_next
        i_c = i_c_next
        x_state = x_next
        i_dev = i_dev_next
        vout[idx + 1] = v_0 - u_out_next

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
