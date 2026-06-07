"""DC line regulation sweeps."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from vref_model.config import VrefConfig
from vref_model.core import dc_vout
from vref_model.plot_style import FIGSIZE, LINE_COLORS, LINEWIDTH_MAIN, apply_rcparams, apply_style


class LineRegResult(TypedDict):
    """Line regulation sweep bundle."""

    vdd_v: NDArray[np.float64]
    vout_v: NDArray[np.float64]
    line_reg_v_per_v: float
    vout_at_vdd_nom_v: float
    source: str


def simulate_line_reg(cfg: VrefConfig) -> LineRegResult:
    """Sweep supply voltage and report line regulation."""
    vdd_start = cfg.vdd_nom_v * cfg.sweep.vdd_scale_start
    vdd_stop = cfg.vdd_nom_v * cfg.sweep.vdd_scale_stop
    vdd_v = np.linspace(vdd_start, vdd_stop, cfg.sweep.vdd_points, dtype=np.float64)
    vout_v = np.array([dc_vout(cfg, vdd_v=float(v)) for v in vdd_v], dtype=np.float64)
    v_nom = dc_vout(cfg, vdd_v=cfg.vdd_nom_v)
    dvdd = vdd_v[-1] - vdd_v[0]
    dvout = vout_v[-1] - vout_v[0]
    line_reg = float(dvout / dvdd) if abs(dvdd) > 0.0 else cfg.line_reg_v_per_v
    return LineRegResult(
        vdd_v=vdd_v,
        vout_v=vout_v,
        line_reg_v_per_v=line_reg,
        vout_at_vdd_nom_v=v_nom,
        source="python",
    )


def plot_line_reg(result: LineRegResult, path: Path) -> Path:
    """Plot Vout vs Vdd."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(result["vdd_v"], result["vout_v"], color=LINE_COLORS["primary"], lw=LINEWIDTH_MAIN)
    ax.set_xlabel("Vdd (V)")
    ax.set_ylabel("Vout (V)")
    ax.set_title("Line Regulation")
    apply_style(ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
