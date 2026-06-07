"""Waveform and CSV I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def write_csv(path: Path, columns: dict[str, NDArray[np.float64]]) -> None:
    """Write named columns to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(columns.keys())
    matrix = np.column_stack([columns[name] for name in names])
    header = ",".join(names)
    np.savetxt(path, matrix, delimiter=",", header=header, comments="")


def read_csv(path: Path) -> dict[str, NDArray[np.float64]]:
    """Read a CSV file into a column dictionary."""
    table = np.genfromtxt(path, delimiter=",", names=True)
    return {name: np.asarray(table[name], dtype=np.float64) for name in table.dtype.names}


def package_root() -> Path:
    """Return the voltage-reference-model repository root."""
    return Path(__file__).resolve().parents[2]
