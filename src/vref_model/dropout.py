"""Dropout voltage characterization."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from vref_model.config import VrefConfig
from vref_model.core import dc_vout
from vref_model.plot_style import FIGSIZE, LINE_COLORS, LINEWIDTH_MAIN, apply_rcparams, apply_style


class DropoutResult(TypedDict):
    """Dropout sweep bundle."""

    vdd_v: NDArray[np.float64]
    vout_v: NDArray[np.float64]
    dropout_v: float
    vdd_min_v: float
    source: str


def simulate_dropout(cfg: VrefConfig, *, dropout_threshold_v: float = 0.01) -> DropoutResult:
    """Sweep Vdd into dropout and find supply where Vout sags by threshold."""
    vdd_start = cfg.vdd_nom_v * cfg.sweep.vdd_dropout_start_scale
    vdd_stop = cfg.vdd_nom_v * cfg.sweep.vdd_dropout_stop_scale
    vdd_v = np.linspace(vdd_start, vdd_stop, cfg.sweep.vdd_dropout_points, dtype=np.float64)
    vout_v = np.array([dc_vout(cfg, vdd_v=float(v)) for v in vdd_v], dtype=np.float64)
    vout_high = dc_vout(cfg, vdd_v=cfg.vdd_nom_v)
    target = vout_high - dropout_threshold_v
    below = np.where(vout_v < target)[0]
    dropout_v = float(vdd_v[below[0]]) if len(below) > 0 else float(vdd_v[0])
    return DropoutResult(
        vdd_v=vdd_v,
        vout_v=vout_v,
        dropout_v=dropout_v,
        vdd_min_v=cfg.vdd_min_v,
        source="python",
    )


def plot_dropout(result: DropoutResult, path: Path) -> Path:
    """Plot Vout vs Vdd through dropout region."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(result["vdd_v"], result["vout_v"], color=LINE_COLORS["primary"], lw=LINEWIDTH_MAIN)
    ax.axvline(result["vdd_min_v"], color=LINE_COLORS["secondary"], ls="--", label="Vdd min")
    ax.set_xlabel("Vdd (V)")
    ax.set_ylabel("Vout (V)")
    ax.set_title("Dropout Characterization")
    ax.legend()
    apply_style(ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
