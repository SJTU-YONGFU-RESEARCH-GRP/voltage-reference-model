"""Stimulus builders for ngspice/Spectre co-simulation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def build_uniform_time_axis(duration_s: float, num_points: int) -> NDArray[np.float64]:
    """Return a uniform time axis."""
    if num_points < 2:
        msg = "num_points must be >= 2"
        raise ValueError(msg)
    return np.linspace(0.0, duration_s, num_points, dtype=np.float64)


def export_pwl_vref(time_s: NDArray[np.float64], vout_v: NDArray[np.float64]) -> str:
    """Export a PWL voltage source fragment for SPICE netlists."""
    pairs = [f"{t:.12g} {v:.12g}" for t, v in zip(time_s, vout_v, strict=True)]
    return "PWL(" + " ".join(pairs) + ")"


def constant_waveform(value: float, num_points: int) -> NDArray[np.float64]:
    """Return a constant waveform."""
    return np.full(num_points, value, dtype=np.float64)
