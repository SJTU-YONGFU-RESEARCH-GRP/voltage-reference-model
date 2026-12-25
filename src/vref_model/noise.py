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


def noise_shaping_magnitude(
    frequency_hz: NDArray[np.float64],
    noise: VrefNoiseConfig,
) -> NDArray[np.float64]:
    """Return magnitude ``|H_shape(f)|`` of configured peaking and low-pass noise shaping."""
    f = np.maximum(np.asarray(frequency_hz, dtype=np.float64), 1.0e-30)
    gain_sq = np.ones_like(f, dtype=np.float64)
    if noise.en_peak_gain > 0.0 and noise.en_peak_f0_hz > 0.0 and noise.en_peak_q > 0.0:
        u = f / noise.en_peak_f0_hz
        # Coherent 1 + bandpass transfer: matches configurable_vref.va V(n_noi) + V(n_noi_pk)
        h_pk = (noise.en_peak_gain * 1j * u) / (1.0 - u**2 + 1j * u / noise.en_peak_q)
        gain_sq = gain_sq * (np.abs(1.0 + h_pk) ** 2)
    if noise.en_lp_pole_hz > 0.0:
        gain_sq = gain_sq / (1.0 + (f / noise.en_lp_pole_hz) ** 2)
    return np.sqrt(gain_sq).astype(np.float64)


def output_noise_density(
    frequency_hz: NDArray[np.float64],
    noise: VrefNoiseConfig,
) -> NDArray[np.float64]:
    """Return output-referred noise voltage density (V/√Hz)."""
    f = np.maximum(np.asarray(frequency_hz, dtype=np.float64), 1.0e-30)
    white = noise.en_white_v_per_sqrt_hz
    flicker = noise.en_flicker_1hz_v_per_sqrt_hz / f ** (noise.en_flicker_ef / 2.0)
    base_en = np.sqrt(white**2 + flicker**2)
    return (base_en * noise_shaping_magnitude(f, noise)).astype(np.float64)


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


def _estimate_flicker_corner_from_curve(
    frequency_hz: NDArray[np.float64],
    en_v_per_sqrt_hz: NDArray[np.float64],
    en_white: float,
) -> float:
    """Extract flicker corner where ``en(f) = sqrt(2) * en_white`` in log-log space."""
    if en_white <= 0.0 or len(frequency_hz) < 2:
        return 0.0
    target = np.sqrt(2.0) * en_white
    if en_v_per_sqrt_hz[0] <= target:
        return 0.0
    for idx in range(len(frequency_hz) - 1):
        y0 = float(en_v_per_sqrt_hz[idx])
        y1 = float(en_v_per_sqrt_hz[idx + 1])
        if y0 >= target >= y1 and y0 > y1 > 0.0:
            lf0 = np.log10(max(float(frequency_hz[idx]), 1.0e-30))
            lf1 = np.log10(max(float(frequency_hz[idx + 1]), 1.0e-30))
            ly0, ly1, lyt = np.log10(y0), np.log10(y1), np.log10(target)
            frac = (lyt - ly0) / (ly1 - ly0)
            return float(10.0 ** (lf0 + frac * (lf1 - lf0)))
    return 0.0


def build_noise_result(
    cfg: VrefConfig,
    frequency_hz: NDArray[np.float64],
    en_v_per_sqrt_hz: NDArray[np.float64],
    *,
    source: str = "python",
) -> NoiseSimulationResult:
    """Build a :class:`NoiseSimulationResult` from simulated ``(frequency_hz, en)`` arrays."""
    f = np.asarray(frequency_hz, dtype=np.float64)
    en = np.asarray(en_v_per_sqrt_hz, dtype=np.float64)
    order = np.argsort(f)
    f = f[order]
    en = en[order]
    noise = cfg.noise
    if noise.enabled and np.any(en > 0.0):
        # De-embed configured LP / peaking shaping before extracting white floor & flicker corner
        h_shape = noise_shaping_magnitude(f, noise)
        en_unshaped = en / np.maximum(h_shape, 1.0e-30)
        valid_hf = np.where(h_shape >= 1.0e-6)[0]
        hf_idx = int(valid_hf[-1]) if len(valid_hf) > 0 else len(en_unshaped) - 1
        en_white = float(en_unshaped[hf_idx])
        log_f = np.log10(np.maximum(f, 1.0e-30))
        en_1hz_tot = float(np.interp(0.0, log_f, en_unshaped))
        en_flicker_1hz = float(np.sqrt(max(en_1hz_tot**2 - en_white**2, 0.0)))
        fc = _estimate_flicker_corner_from_curve(f, en_unshaped, en_white)
    else:
        en_white = 0.0
        en_flicker_1hz = 0.0
        fc = 0.0
    return NoiseSimulationResult(
        frequency_hz=f,
        en_v_per_sqrt_hz=en,
        en_white_v_per_sqrt_hz=en_white,
        en_flicker_1hz_v_per_sqrt_hz=en_flicker_1hz,
        flicker_corner_hz=fc,
        integrated_noise_v=integrate_noise_rms(f, en),
        source=source,
    )


def simulate_noise(cfg: VrefConfig) -> NoiseSimulationResult:
    """Simulate output noise spectrum from configuration."""
    noise = cfg.noise
    f = log_frequency_sweep(cfg.sweep.f_start_hz, cfg.sweep.f_stop_hz, cfg.sweep.points_per_decade)
    en = output_noise_density(f, noise) if noise.enabled else np.zeros_like(f)
    return build_noise_result(cfg, f, en, source="python")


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
