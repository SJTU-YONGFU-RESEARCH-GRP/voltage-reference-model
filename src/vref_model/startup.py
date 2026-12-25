"""Startup transient characterization."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from vref_model.config import VrefConfig
from vref_model.core import dc_vout
from vref_model.model import simulate_vout_waveform
from vref_model.plot_style import FIGSIZE, LINE_COLORS, LINEWIDTH_MAIN, apply_rcparams, apply_style


class StartupResult(TypedDict):
    """Startup transient simulation bundle."""

    time_s: NDArray[np.float64]
    vout_v: NDArray[np.float64]
    vout_final_v: float
    vout_target_v: float
    t_settle_s: float
    converged: bool
    overshoot_v: float
    source: str


def startup_target_vout(cfg: VrefConfig) -> float:
    """Return independent DC steady-state output target for startup at ``V(en) = Vdd``."""
    v_dc = dc_vout(cfg)
    v_en_rel = cfg.vdd_nom_v - cfg.vss_v
    if cfg.enable_dynamic_en:
        alpha_ss = 0.5 * (1.0 + math.tanh((v_en_rel - cfg.v_en_th_v) / 0.02))
    else:
        alpha_ss = 1.0 if v_en_rel > cfg.v_en_th_v else 0.0
    return float(v_dc * alpha_ss + cfg.v_init_v * (1.0 - alpha_ss))


def _compute_settle_time(
    time_s: NDArray[np.float64],
    vout_v: NDArray[np.float64],
    v_target: float,
    epsilon_frac: float,
) -> tuple[float, bool]:
    """Return ``(t_settle_s, converged)`` entering ±epsilon band around independent DC target."""
    if len(time_s) == 0 or not math.isfinite(v_target):
        return float("nan"), False
    band = max(abs(v_target) * epsilon_frac, 1.0e-9)
    error = np.abs(vout_v - v_target)
    outside = np.where(error > band)[0]
    if len(outside) == 0:
        return float(time_s[0]), True
    last_out = int(outside[-1])
    if last_out + 1 >= len(time_s):
        return float("nan"), False
    e0 = float(error[last_out])
    e1 = float(error[last_out + 1])
    t0 = float(time_s[last_out])
    t1 = float(time_s[last_out + 1])
    if abs(e0 - e1) <= 1.0e-30:
        return t1, True
    frac = (e0 - band) / (e0 - e1)
    return float(t0 + frac * (t1 - t0)), True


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
    v_target = startup_target_vout(cfg)
    overshoot = float(max(0.0, float(np.max(v_arr)) - v_target))
    t_settle, converged = _compute_settle_time(
        t_arr, v_arr, v_target, cfg.sweep.settle_epsilon_frac
    )
    return StartupResult(
        time_s=t_arr,
        vout_v=v_arr,
        vout_final_v=v_final,
        vout_target_v=v_target,
        t_settle_s=t_settle,
        converged=converged,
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
