"""Temperature coefficient sweeps."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from vref_model.config import VrefConfig
from vref_model.core import dc_vout
from vref_model.plot_style import FIGSIZE, LINE_COLORS, LINEWIDTH_MAIN, apply_rcparams, apply_style


class TempSweepResult(TypedDict):
    """Temperature sweep simulation bundle."""

    temp_c: NDArray[np.float64]
    vout_v: NDArray[np.float64]
    vout_ideal_v: NDArray[np.float64]
    vout_at_t0_v: float
    tc1_measured_v_per_c: float
    tc2_measured_v_per_c2: float
    peak_error_v: float
    source: str


def _linear_fit_tc(
    temp_c: NDArray[np.float64],
    vout_v: NDArray[np.float64],
    t0_c: float,
) -> tuple[float, float]:
    """Fit linear and quadratic TC coefficients about ``t0_c``."""
    delta_t = temp_c - t0_c
    coeffs = np.polyfit(delta_t, vout_v, deg=2)
    tc2 = float(coeffs[0])
    tc1 = float(coeffs[1])
    return tc1, tc2


def simulate_temp_sweep(cfg: VrefConfig) -> TempSweepResult:
    """Simulate output voltage vs temperature at nominal supply and zero load."""
    temp_c = np.linspace(
        cfg.sweep.temp_start_c,
        cfg.sweep.temp_stop_c,
        cfg.sweep.temp_points,
        dtype=np.float64,
    )
    vout_v = np.array(
        [dc_vout(cfg, temp_c=float(t)) for t in temp_c],
        dtype=np.float64,
    )
    vout_ideal = np.full_like(vout_v, cfg.v_nom_v)
    tc1, tc2 = _linear_fit_tc(temp_c, vout_v, cfg.t0_c)
    vout_t0 = dc_vout(cfg, temp_c=cfg.t0_c)
    peak_error = float(np.max(np.abs(vout_v - vout_ideal)))
    return TempSweepResult(
        temp_c=temp_c,
        vout_v=vout_v,
        vout_ideal_v=vout_ideal,
        vout_at_t0_v=vout_t0,
        tc1_measured_v_per_c=tc1,
        tc2_measured_v_per_c2=tc2,
        peak_error_v=peak_error,
        source="python",
    )


def plot_temp_sweep(result: TempSweepResult, path: Path) -> Path:
    """Plot Vout vs temperature and write SVG."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(result["temp_c"], result["vout_v"], color=LINE_COLORS["primary"], lw=LINEWIDTH_MAIN, label="Vout")
    ax.plot(
        result["temp_c"],
        result["vout_ideal_v"],
        color=LINE_COLORS["secondary"],
        lw=LINEWIDTH_MAIN,
        ls="--",
        label="Vnom",
    )
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Vout (V)")
    ax.set_title("Voltage Reference vs Temperature")
    ax.legend()
    apply_style(ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
