#!/usr/bin/env python3
"""Generate 3-engine (python vs ngspice vs spectre) SVG overlay plots into outputs/compare/."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLOR_SEQ = ("#0033cc", "#cc0000", "#7f3fbf")
STYLES = (("-", 3.6, 1.0), ("--", 2.8, 0.92), (":", 2.6, 0.95))
ENGINES = ("python", "ngspice", "spectre")

BENCHES = [
    (
        "temp_sweep",
        "temp_sweep.csv",
        "Temperature (°C)",
        "Vout (V)",
        "VREF Temperature Sweep",
        "linear",
    ),
    ("line_reg", "line_reg.csv", "VDD (V)", "Vout (V)", "VREF Line Regulation", "linear"),
    ("load_reg", "load_reg.csv", "Iload (A)", "Vout (V)", "VREF Load Regulation", "linear"),
    ("dropout", "dropout_sweep.csv", "VDD (V)", "Vout (V)", "VREF Dropout Sweep", "linear"),
    ("psrr", "psrr.csv", "Frequency (Hz)", "PSRR (dB)", "VREF PSRR vs Frequency", "semilogx"),
    (
        "noise_spectrum",
        "noise_spectrum.csv",
        "Frequency (Hz)",
        "Noise Density (V/√Hz)",
        "VREF Output Noise Spectrum",
        "loglog",
    ),
    (
        "startup",
        "startup_waveform.csv",
        "Time (s)",
        "Vout (V)",
        "VREF Enable Startup Transient",
        "linear",
    ),
]


def _load_xy(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    if not path.is_file():
        return None
    xs, ys = [], []
    with path.open(newline="", encoding="utf-8") as fp:
        r = csv.reader(fp)
        next(r, None)
        for row in r:
            if len(row) >= 2:
                try:
                    xs.append(float(row[0]))
                    ys.append(float(row[1]))
                except ValueError:
                    continue
    if not xs:
        return None
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_cmp = root / "outputs" / "compare"
    out_cmp.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
    })

    count = 0
    for stem, csv_name, xlabel, ylabel, title, scale in BENCHES:
        fig, ax = plt.subplots(figsize=(11, 5.0))
        plotted = 0
        for idx, eng in enumerate(ENGINES):
            xy = _load_xy(root / "outputs" / eng / csv_name)
            if xy is None:
                continue
            x, y = xy
            ls, lw, alpha = STYLES[idx]
            color = COLOR_SEQ[idx]
            if scale == "semilogx":
                ax.semilogx(x, y, linestyle=ls, linewidth=lw, color=color, alpha=alpha, label=eng)
            elif scale == "loglog":
                mask = (x > 0) & (y > 0)
                ax.loglog(
                    x[mask],
                    y[mask],
                    linestyle=ls,
                    linewidth=lw,
                    color=color,
                    alpha=alpha,
                    label=eng,
                )
            else:
                ax.plot(x, y, linestyle=ls, linewidth=lw, color=color, alpha=alpha, label=eng)
            plotted += 1
        if not plotted:
            plt.close(fig)
            continue
        ax.set_title(title, fontsize=17)
        ax.set_xlabel(xlabel, fontsize=13)
        ax.set_ylabel(ylabel, fontsize=13)
        ax.tick_params(axis="both", labelsize=10)
        ax.grid(True, which="both", alpha=0.35, linewidth=1.1)
        for sp in ax.spines.values():
            sp.set_linewidth(2.0)
            sp.set_visible(True)
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(out_cmp / f"{stem}.svg", format="svg", bbox_inches="tight")
        plt.close(fig)
        count += 1
        print(f"Wrote outputs/compare/{stem}.svg ({plotted} engines)")
    print(f"Generated {count} overlay SVGs -> {out_cmp}")


if __name__ == "__main__":
    main()
