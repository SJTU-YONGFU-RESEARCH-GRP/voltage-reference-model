"""Matplotlib styling aligned with sibling circuit-model packages."""

from __future__ import annotations

import matplotlib.pyplot as plt

FIGSIZE = (11, 5)
LINE_COLORS = {
    "primary": "#0033cc",
    "secondary": "#cc0000",
    "noise": "#0033cc",
    "psrr": "#0033cc",
}
LINEWIDTH_MAIN = 4.0
GRID_ALPHA = 0.35
TICK_SIZE = 10
SPINE_WIDTH = 2.0
GRID_LINEWIDTH = 1.1


def apply_rcparams() -> None:
    """Set global typography once per process."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["axes.titleweight"] = "bold"


def apply_style(ax: plt.Axes, *, grid_axis: str | None = None) -> None:
    """Apply consistent axis styling."""
    if grid_axis is None:
        ax.grid(alpha=GRID_ALPHA, linewidth=GRID_LINEWIDTH)
    else:
        ax.grid(axis=grid_axis, alpha=GRID_ALPHA, linewidth=GRID_LINEWIDTH)
    ax.tick_params(axis="both", labelsize=TICK_SIZE)
    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_WIDTH)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
