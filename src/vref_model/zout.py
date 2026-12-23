"""Closed-loop output impedance Z_out(f) characterization bench."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from vref_model.config import VrefConfig
from vref_model.core import log_frequency_sweep, z_out_transfer
from vref_model.plot_style import FIGSIZE, LINE_COLORS, LINEWIDTH_MAIN, apply_rcparams, apply_style


class ZoutResult(TypedDict):
    """Output impedance simulation bundle."""

    frequency_hz: NDArray[np.float64]
    zout_mag_ohm: NDArray[np.float64]
    zout_phase_deg: NDArray[np.float64]
    zout_dc_ohm: float
    zout_peak_ohm: float
    f_peak_hz: float
    c_load_f: float
    r_esr_ohm: float
    source: str


def closed_loop_zout_transfer(
    cfg: VrefConfig,
    frequency_hz: NDArray[np.float64],
    *,
    c_load_f: float | None = None,
    r_esr_ohm: float | None = None,
) -> NDArray[np.complex128]:
    """Return closed-loop ``Z_out(s)`` in parallel with optional ``C_LOAD + R_ESR``."""
    c_load = cfg.sweep.c_load_f if c_load_f is None else c_load_f
    r_esr = cfg.sweep.r_esr_ohm if r_esr_ohm is None else r_esr_ohm
    z_int = z_out_transfer(cfg, frequency_hz)
    if c_load <= 0.0:
        return z_int
    s = 1j * 2.0 * np.pi * frequency_hz.astype(np.float64)
    z_ext = r_esr + 1.0 / (s * c_load)
    return ((z_int * z_ext) / (z_int + z_ext)).astype(np.complex128)


def build_zout_result(
    cfg: VrefConfig,
    frequency_hz: NDArray[np.float64],
    zout_complex: NDArray[np.complex128],
    *,
    c_load_f: float | None = None,
    r_esr_ohm: float | None = None,
    source: str = "python",
) -> ZoutResult:
    """Build a :class:`ZoutResult` from simulated ``(frequency_hz, Z_out(j*omega))``."""
    f = np.asarray(frequency_hz, dtype=np.float64)
    z = np.asarray(zout_complex, dtype=np.complex128)
    order = np.argsort(f)
    f = f[order]
    z = z[order]
    mag = np.abs(z).astype(np.float64)
    phase_deg = np.angle(z, deg=True).astype(np.float64)
    peak_idx = int(np.argmax(mag))
    c_load = cfg.sweep.c_load_f if c_load_f is None else float(c_load_f)
    r_esr = cfg.sweep.r_esr_ohm if r_esr_ohm is None else float(r_esr_ohm)
    return ZoutResult(
        frequency_hz=f,
        zout_mag_ohm=mag,
        zout_phase_deg=phase_deg,
        zout_dc_ohm=float(mag[0]),
        zout_peak_ohm=float(mag[peak_idx]),
        f_peak_hz=float(f[peak_idx]),
        c_load_f=c_load,
        r_esr_ohm=r_esr,
        source=source,
    )


def simulate_zout(
    cfg: VrefConfig,
    *,
    c_load_f: float | None = None,
    r_esr_ohm: float | None = None,
) -> ZoutResult:
    """Simulate closed-loop output impedance magnitude and phase vs frequency."""
    f = log_frequency_sweep(cfg.sweep.f_start_hz, cfg.sweep.f_stop_hz, cfg.sweep.points_per_decade)
    z = closed_loop_zout_transfer(cfg, f, c_load_f=c_load_f, r_esr_ohm=r_esr_ohm)
    return build_zout_result(
        cfg,
        f,
        z,
        c_load_f=c_load_f,
        r_esr_ohm=r_esr_ohm,
        source="python",
    )


def plot_zout(result: ZoutResult, path: Path) -> Path:
    """Plot output impedance magnitude vs frequency."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.loglog(
        result["frequency_hz"],
        np.maximum(result["zout_mag_ohm"], 1.0e-12),
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
    )
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("|Zout| (Ω)")
    ax.set_title("Closed-Loop Output Impedance")
    apply_style(ax, grid_axis="both")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
