"""AC power-supply rejection (PSRR) characterization."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from vref_model.config import VrefConfig
from vref_model.core import line_transfer, log_frequency_sweep
from vref_model.plot_style import FIGSIZE, LINE_COLORS, LINEWIDTH_MAIN, apply_rcparams, apply_style


class PsrrSimulationResult(TypedDict):
    """PSRR simulation bundle."""

    frequency_hz: NDArray[np.float64]
    psrr_db: NDArray[np.float64]
    psrr_dc_db: float
    psrr_f_start_hz: float
    psrr_f_start_db: float
    psrr_1hz_db: float
    psrr_1khz_db: float
    line_pole_hz: float
    source: str


def psrr_db_from_transfer(transfer: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Convert supply feedthrough to PSRR in dB."""
    return (-20.0 * np.log10(np.abs(transfer) + 1.0e-30)).astype(np.float64)


def psrr_db_from_scalar(transfer: float | complex) -> float:
    """Convert a scalar DC/AC supply feedthrough transfer value to PSRR in dB."""
    return float(-20.0 * math.log10(abs(transfer) + 1.0e-30))


def interpolate_at_frequency(
    frequency_hz: NDArray[np.float64],
    values: NDArray[np.float64],
    target_hz: float,
) -> float:
    """Interpolate a curve at ``target_hz`` in log-frequency space if within range."""
    if len(frequency_hz) == 0 or target_hz <= 0.0:
        return float("nan")
    f_min = float(frequency_hz[0])
    f_max = float(frequency_hz[-1])
    if target_hz < f_min * (1.0 - 1.0e-12) or target_hz > f_max * (1.0 + 1.0e-12):
        return float("nan")
    if f_min > 0.0:
        log_f = np.log10(frequency_hz)
        return float(np.interp(math.log10(target_hz), log_f, values))
    return float(np.interp(target_hz, frequency_hz, values))


def build_psrr_result(
    cfg: VrefConfig,
    frequency_hz: NDArray[np.float64],
    psrr_db: NDArray[np.float64],
    *,
    psrr_dc_db: float | None = None,
    source: str = "python",
) -> PsrrSimulationResult:
    """Build a :class:`PsrrSimulationResult` separating true DC from AC sweep frequency points."""
    f = np.asarray(frequency_hz, dtype=np.float64)
    p = np.asarray(psrr_db, dtype=np.float64)
    order = np.argsort(f)
    f = f[order]
    p = p[order]
    if psrr_dc_db is not None:
        dc_db = float(psrr_dc_db)
    elif len(f) > 0 and float(f[0]) == 0.0:
        dc_db = float(p[0])
    else:
        dc_db = float("nan")
    f_start_hz = float(f[0]) if len(f) > 0 else float("nan")
    f_start_db = float(p[0]) if len(p) > 0 else float("nan")
    return PsrrSimulationResult(
        frequency_hz=f,
        psrr_db=p,
        psrr_dc_db=dc_db,
        psrr_f_start_hz=f_start_hz,
        psrr_f_start_db=f_start_db,
        psrr_1hz_db=interpolate_at_frequency(f, p, 1.0),
        psrr_1khz_db=interpolate_at_frequency(f, p, 1.0e3),
        line_pole_hz=cfg.line_pole_hz,
        source=source,
    )


def simulate_psrr(cfg: VrefConfig) -> PsrrSimulationResult:
    """Simulate PSRR vs frequency from the line-regulation transfer."""
    f = log_frequency_sweep(cfg.sweep.f_start_hz, cfg.sweep.f_stop_hz, cfg.sweep.points_per_decade)
    h = line_transfer(cfg, f)
    psrr_db = psrr_db_from_transfer(h)
    h_dc = line_transfer(cfg, np.array([0.0], dtype=np.float64))
    dc_db = float(psrr_db_from_transfer(h_dc)[0])
    return build_psrr_result(cfg, f, psrr_db, psrr_dc_db=dc_db, source="python")


def plot_psrr(result: PsrrSimulationResult, path: Path) -> Path:
    """Plot PSRR vs frequency."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.semilogx(
        result["frequency_hz"],
        result["psrr_db"],
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
    )
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSRR (dB)")
    ax.set_title("Power-Supply Rejection Ratio")
    apply_style(ax, grid_axis="both")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
