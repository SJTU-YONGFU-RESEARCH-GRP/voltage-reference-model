"""Temperature coefficient sweeps."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from vref_model.config import VrefConfig
from vref_model.core import dc_vout
from vref_model.nonlinearity import configured_temp_fit_order, fit_temp_polynomial
from vref_model.plot_style import FIGSIZE, LINE_COLORS, LINEWIDTH_MAIN, apply_rcparams, apply_style


class TempSweepResult(TypedDict):
    """Temperature sweep simulation bundle."""

    temp_c: NDArray[np.float64]
    vout_v: NDArray[np.float64]
    vout_ideal_v: NDArray[np.float64]
    vout_at_t0_v: float
    tc1_measured_v_per_c: float
    tc2_measured_v_per_c2: float
    tc_poly_measured_v: tuple[float, ...]
    peak_error_v: float
    source: str


def build_temp_sweep_result(
    cfg: VrefConfig,
    temp_c: NDArray[np.float64],
    vout_v: NDArray[np.float64],
    *,
    source: str = "python",
) -> TempSweepResult:
    """Build a :class:`TempSweepResult` from simulated ``(temp_c, vout_v)`` arrays."""
    t_arr = np.asarray(temp_c, dtype=np.float64)
    v_arr = np.asarray(vout_v, dtype=np.float64)
    order = np.argsort(t_arr)
    t_arr = t_arr[order]
    v_arr = v_arr[order]
    vout_ideal = np.full_like(v_arr, cfg.v_nom_v)
    fit_order = configured_temp_fit_order(cfg)
    measured = fit_temp_polynomial(t_arr, v_arr, cfg.t0_c, max_order=fit_order)
    tc1 = measured[0] if measured else 0.0
    tc2 = measured[1] if len(measured) > 1 else 0.0
    tc_poly = measured[2:] if len(measured) > 2 else ()
    vout_t0 = float(np.interp(cfg.t0_c, t_arr, v_arr))
    peak_error = float(np.max(np.abs(v_arr - vout_ideal)))
    return TempSweepResult(
        temp_c=t_arr,
        vout_v=v_arr,
        vout_ideal_v=vout_ideal,
        vout_at_t0_v=vout_t0,
        tc1_measured_v_per_c=tc1,
        tc2_measured_v_per_c2=tc2,
        tc_poly_measured_v=tc_poly,
        peak_error_v=peak_error,
        source=source,
    )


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
    return build_temp_sweep_result(cfg, temp_c, vout_v, source="python")


def plot_temp_sweep(result: TempSweepResult, path: Path) -> Path:
    """Plot Vout vs temperature and write SVG."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(
        result["temp_c"],
        result["vout_v"],
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
        label="Vout",
    )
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
