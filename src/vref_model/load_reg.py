"""DC load regulation sweeps."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from vref_model.config import VrefConfig
from vref_model.core import dc_vout
from vref_model.plot_style import FIGSIZE, LINE_COLORS, LINEWIDTH_MAIN, apply_rcparams, apply_style


class LoadRegResult(TypedDict):
    """Load regulation sweep bundle."""

    iload_a: NDArray[np.float64]
    vout_v: NDArray[np.float64]
    load_reg_v_per_a: float
    r_out_ohm: float
    source: str


def build_load_reg_result(
    cfg: VrefConfig,
    iload_a: NDArray[np.float64],
    vout_v: NDArray[np.float64],
    *,
    source: str = "python",
) -> LoadRegResult:
    """Build a :class:`LoadRegResult` from simulated ``(iload_a, vout_v)`` arrays."""
    iload = np.asarray(iload_a, dtype=np.float64)
    vout = np.asarray(vout_v, dtype=np.float64)
    order = np.argsort(iload)
    iload = iload[order]
    vout = vout[order]
    di = float(iload[-1] - iload[0])
    dv = float(vout[0] - vout[-1])
    load_reg = float(dv / di) if abs(di) > 0.0 else cfg.load_reg_v_per_a
    return LoadRegResult(
        iload_a=iload,
        vout_v=vout,
        load_reg_v_per_a=load_reg,
        r_out_ohm=cfg.effective_r_out_ohm(),
        source=source,
    )


def simulate_load_reg(cfg: VrefConfig) -> LoadRegResult:
    """Sweep load current and report load regulation."""
    iload_a = np.linspace(0.0, cfg.sweep.i_load_max_a, cfg.sweep.i_load_points, dtype=np.float64)
    vout_v = np.array([dc_vout(cfg, iload_a=float(i)) for i in iload_a], dtype=np.float64)
    return build_load_reg_result(cfg, iload_a, vout_v, source="python")


def plot_load_reg(result: LoadRegResult, path: Path) -> Path:
    """Plot Vout vs Iload."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(
        result["iload_a"] * 1e3,
        result["vout_v"],
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
    )
    ax.set_xlabel("Iload (mA)")
    ax.set_ylabel("Vout (V)")
    ax.set_title("Load Regulation")
    apply_style(ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
