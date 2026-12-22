"""Output noise spectrum for the voltage reference."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from vref_model.config import VrefConfig, VrefNoiseConfig
from vref_model.core import log_frequency_sweep
from vref_model.plot_style import FIGSIZE, LINE_COLORS, LINEWIDTH_MAIN, apply_rcparams, apply_style


class NoiseSimulationResult(TypedDict):
    """Noise spectrum simulation bundle."""

    frequency_hz: NDArray[np.float64]
    en_v_per_sqrt_hz: NDArray[np.float64]
    en_white_v_per_sqrt_hz: float
    en_flicker_1hz_v_per_sqrt_hz: float
    flicker_corner_hz: float
    integrated_noise_v: float
    source: str


def flicker_corner_hz(noise: VrefNoiseConfig) -> float:
    """Return flicker corner where thermal and flicker PSD are equal."""
    if noise.en_white_v_per_sqrt_hz <= 0.0 or noise.en_flicker_1hz_v_per_sqrt_hz <= 0.0:
        return 0.0
    ratio = noise.en_flicker_1hz_v_per_sqrt_hz / noise.en_white_v_per_sqrt_hz
    ef = max(noise.en_flicker_ef, 1.0e-30)
    return float(ratio ** (2.0 / ef))


def output_noise_density(
    frequency_hz: NDArray[np.float64],
    noise: VrefNoiseConfig,
) -> NDArray[np.float64]:
    """Return output-referred noise voltage density (V/√Hz)."""
    f = np.maximum(np.asarray(frequency_hz, dtype=np.float64), 1.0e-30)
    white = noise.en_white_v_per_sqrt_hz
    flicker = noise.en_flicker_1hz_v_per_sqrt_hz / f ** (noise.en_flicker_ef / 2.0)
    base_psd = white**2 + flicker**2
    if noise.en_peak_gain > 0.0 and noise.en_peak_f0_hz > 0.0 and noise.en_peak_q > 0.0:
        u = f / noise.en_peak_f0_hz
        # Coherent 1 + bandpass transfer: matches configurable_vref.va V(n_noi) + V(n_noi_pk)
        h_pk = (noise.en_peak_gain * 1j * u) / (1.0 - u**2 + 1j * u / noise.en_peak_q)
        base_psd = base_psd * (np.abs(1.0 + h_pk) ** 2)
    if noise.en_lp_pole_hz > 0.0:
        base_psd = base_psd / (1.0 + (f / noise.en_lp_pole_hz) ** 2)
    return np.sqrt(base_psd).astype(np.float64)


def integrate_noise_rms(
    frequency_hz: NDArray[np.float64],
    en_v_per_sqrt_hz: NDArray[np.float64],
) -> float:
    """Integrate noise density to RMS over the analysis band."""
    if len(frequency_hz) < 2:
        return 0.0
    df = np.diff(frequency_hz)
    mid = 0.5 * (en_v_per_sqrt_hz[:-1] ** 2 + en_v_per_sqrt_hz[1:] ** 2)
    power = float(np.sum(mid * df))
    return float(np.sqrt(max(power, 0.0)))


def simulate_noise(cfg: VrefConfig) -> NoiseSimulationResult:
    """Simulate output noise spectrum from configuration."""
    noise = cfg.noise
    f = log_frequency_sweep(cfg.sweep.f_start_hz, cfg.sweep.f_stop_hz, cfg.sweep.points_per_decade)
    en = output_noise_density(f, noise) if noise.enabled else np.zeros_like(f)
    return NoiseSimulationResult(
        frequency_hz=f,
        en_v_per_sqrt_hz=en,
        en_white_v_per_sqrt_hz=noise.en_white_v_per_sqrt_hz,
        en_flicker_1hz_v_per_sqrt_hz=noise.en_flicker_1hz_v_per_sqrt_hz,
        flicker_corner_hz=flicker_corner_hz(noise),
        integrated_noise_v=integrate_noise_rms(f, en),
        source="python",
    )


def plot_noise_spectrum(result: NoiseSimulationResult, path: Path) -> Path:
    """Plot noise spectral density vs frequency."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.loglog(
        result["frequency_hz"],
        result["en_v_per_sqrt_hz"] * 1e9,
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
    )
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("En (nV/√Hz)")
    ax.set_title("Reference Output Noise")
    apply_style(ax, grid_axis="both")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
