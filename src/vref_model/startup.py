"""Startup transient characterization."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from vref_model.config import VrefConfig
from vref_model.model import simulate_vout_waveform
from vref_model.plot_style import FIGSIZE, LINE_COLORS, LINEWIDTH_MAIN, apply_rcparams, apply_style


class StartupResult(TypedDict):
    """Startup transient simulation bundle."""

    time_s: NDArray[np.float64]
    vout_v: NDArray[np.float64]
    vout_final_v: float
    t_settle_s: float
    overshoot_v: float
    source: str


def _compute_settle_time(
    time_s: NDArray[np.float64],
    vout_v: NDArray[np.float64],
    v_final: float,
    epsilon_frac: float,
) -> float:
    """Return linearly interpolated time when output enters ±epsilon band around final value."""
    band = max(abs(v_final) * epsilon_frac, 1.0e-9)
    error = np.abs(vout_v - v_final)
    outside = np.where(error > band)[0]
    if len(outside) == 0:
        return float(time_s[0])
    last_out = int(outside[-1])
    if last_out + 1 >= len(time_s):
        return float(time_s[-1])
    e0 = float(error[last_out])
    e1 = float(error[last_out + 1])
    t0 = float(time_s[last_out])
    t1 = float(time_s[last_out + 1])
    if abs(e0 - e1) <= 1.0e-30:
        return t1
    frac = (e0 - band) / (e0 - e1)
    return float(t0 + frac * (t1 - t0))


def build_startup_result(
    cfg: VrefConfig,
    time_s: NDArray[np.float64],
    vout_v: NDArray[np.float64],
    *,
    source: str = "python",
) -> StartupResult:
    """Build a :class:`StartupResult` from simulated ``(time_s, vout_v)`` arrays."""
    t_arr = np.asarray(time_s, dtype=np.float64)
    v_arr = np.asarray(vout_v, dtype=np.float64)
    order = np.argsort(t_arr)
    t_arr = t_arr[order]
    v_arr = v_arr[order]
    v_final = float(v_arr[-1])
    overshoot = float(max(0.0, float(np.max(v_arr)) - v_final))
    t_settle = _compute_settle_time(t_arr, v_arr, v_final, cfg.sweep.settle_epsilon_frac)
    return StartupResult(
        time_s=t_arr,
        vout_v=v_arr,
        vout_final_v=v_final,
        t_settle_s=t_settle,
        overshoot_v=overshoot,
        source=source,
    )


def simulate_startup(cfg: VrefConfig) -> StartupResult:
    """Simulate enable-step startup transient."""
    time_s = np.linspace(
        0.0,
        cfg.sweep.startup_duration_s,
        cfg.sweep.startup_points,
        dtype=np.float64,
    )
    vout_v = simulate_vout_waveform(cfg, time_s, enabled=True, t_enable_s=0.0)
    return build_startup_result(cfg, time_s, vout_v, source="python")


def plot_startup(result: StartupResult, path: Path) -> Path:
    """Plot startup waveform."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(
        result["time_s"] * 1e6,
        result["vout_v"],
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
    )
    ax.set_xlabel("Time (µs)")
    ax.set_ylabel("Vout (V)")
    ax.set_title("Startup Transient")
    apply_style(ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
