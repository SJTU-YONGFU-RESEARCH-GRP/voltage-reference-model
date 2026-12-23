"""Waveform CSV, ngspice wrdata, and Cadence Spectre PSFASCII parsers."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_PSF_VALUE_RE = re.compile(
    r'^"([^"]+)"\s+(?:"[^"]+"\s+)?'
    r'(\([^\n]+\)|[-+\d.eE]+|[-+]?nan|[-+]?inf)(?:\s+PROP\()?\s*$'
)


def write_csv(path: Path, columns: dict[str, NDArray[np.float64]]) -> None:
    """Write named columns to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(columns.keys())
    matrix = np.column_stack([np.asarray(columns[name], dtype=np.float64) for name in names])
    header = ",".join(names)
    np.savetxt(path, matrix, delimiter=",", header=header, comments="")


def read_csv(path: Path) -> dict[str, NDArray[np.float64]]:
    """Read a CSV file into a column dictionary."""
    table = np.genfromtxt(path, delimiter=",", names=True)
    if table.dtype.names is None:
        raise ValueError(f"CSV file missing header columns: {path}")
    return {
        name: np.atleast_1d(np.asarray(table[name], dtype=np.float64))
        for name in table.dtype.names
    }


def package_root() -> Path:
    """Return the voltage-reference-model repository root."""
    return Path(__file__).resolve().parents[2]


def read_ngspice_wrdata_real(path: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Parse a 2-column ngspice ``wrdata`` file (scale, real value)."""
    if not path.is_file():
        raise FileNotFoundError(f"ngspice wrdata file missing: {path}")
    rows: list[list[float]] = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = raw_line.split()
        if len(parts) < 2:
            continue
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            continue
        rows.append(vals)
    if not rows:
        raise ValueError(f"no numeric rows in ngspice wrdata: {path}")
    arr = np.asarray(rows, dtype=np.float64)
    x = arr[:, 0]
    y = arr[:, -1]
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError(f"non-finite values in ngspice wrdata: {path}")
    return x, y


def read_ngspice_wrdata_multi(
    path: Path,
    num_signals: int,
) -> tuple[NDArray[np.float64], list[NDArray[np.float64]]]:
    """Parse a multi-signal ngspice ``wrdata`` file with ``wr_singlescale`` enabled."""
    if not path.is_file():
        raise FileNotFoundError(f"ngspice wrdata file missing: {path}")
    expected_cols = 1 + int(num_signals)
    rows: list[list[float]] = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = raw_line.split()
        if len(parts) < expected_cols:
            continue
        try:
            vals = [float(p) for p in parts[:expected_cols]]
        except ValueError:
            continue
        rows.append(vals)
    if not rows:
        raise ValueError(f"no numeric rows in ngspice wrdata: {path}")
    arr = np.asarray(rows, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"non-finite values in ngspice wrdata: {path}")
    x = arr[:, 0]
    signals = [arr[:, col] for col in range(1, expected_cols)]
    return x, signals


def read_ngspice_wrdata_complex(
    path: Path,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Parse a 3-column ngspice ``wrdata`` AC file (freq, re, im)."""
    if not path.is_file():
        raise FileNotFoundError(f"ngspice AC wrdata file missing: {path}")
    rows: list[tuple[float, float, float]] = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = raw_line.split()
        if len(parts) < 3:
            continue
        try:
            freq = float(parts[0])
            re_val = float(parts[-2])
            im_val = float(parts[-1])
        except ValueError:
            continue
        rows.append((freq, re_val, im_val))
    if not rows:
        raise ValueError(f"no complex AC rows in ngspice wrdata: {path}")
    arr = np.asarray(rows, dtype=np.float64)
    freq_hz = arr[:, 0]
    vals = arr[:, 1] + 1j * arr[:, 2]
    if not (
        np.all(np.isfinite(freq_hz))
        and np.all(np.isfinite(vals.real))
        and np.all(np.isfinite(vals.imag))
    ):
        raise ValueError(f"non-finite values in ngspice AC wrdata: {path}")
    return freq_hz, vals.astype(np.complex128)


def parse_psfascii(path: Path) -> dict[str, list[float | complex]]:
    """Parse a Cadence Spectre PSFASCII file into named scalar/complex trace lists."""
    if not path.is_file():
        raise FileNotFoundError(f"Spectre PSFASCII file missing: {path}")
    contents = path.read_text(encoding="utf-8", errors="replace")
    marker = "\nVALUE\n"
    if marker not in contents:
        raise ValueError(f"missing VALUE section in PSFASCII file: {path}")
    result: dict[str, list[float | complex]] = {}
    body = contents.split(marker, 1)[1]
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if line == "END":
            break
        match = _PSF_VALUE_RE.fullmatch(line)
        if not match:
            continue
        name, text = match.groups()
        if text.startswith("("):
            parts = text[1:-1].split()
            value: float | complex = complex(float(parts[0]), float(parts[1]))
            check_parts = (value.real, value.imag)
        else:
            value = float(text)
            check_parts = (value,)
        if not all(math.isfinite(v) for v in check_parts):
            raise ValueError(f"non-finite PSFASCII value for '{name}' in {path}")
        result.setdefault(name, []).append(value)
    if not result:
        raise ValueError(f"no scalar or complex vectors parsed from PSFASCII: {path}")
    return result


def extract_psf_real_trace(
    path: Path,
    *,
    sweep_key: str,
    signal_key: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Extract a real-valued ``(sweep, signal)`` pair from a Spectre PSFASCII file."""
    data = parse_psfascii(path)
    if sweep_key not in data:
        raise KeyError(f"sweep key '{sweep_key}' not in PSFASCII keys {sorted(data)} ({path})")
    if signal_key not in data:
        raise KeyError(f"signal key '{signal_key}' not in PSFASCII keys {sorted(data)} ({path})")
    x = np.asarray([float(np.real(v)) for v in data[sweep_key]], dtype=np.float64)
    y = np.asarray([float(np.real(v)) for v in data[signal_key]], dtype=np.float64)
    if len(x) != len(y) or len(x) == 0:
        raise ValueError(
            f"mismatched PSFASCII trace lengths for {sweep_key}/{signal_key}: {len(x)} vs {len(y)}"
        )
    return x, y


def extract_psf_complex_trace(
    path: Path,
    *,
    sweep_key: str,
    signal_key: str,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Extract a complex AC ``(freq, value)`` pair from a Spectre PSFASCII file."""
    data = parse_psfascii(path)
    if sweep_key not in data:
        raise KeyError(f"sweep key '{sweep_key}' not in PSFASCII keys {sorted(data)} ({path})")
    if signal_key not in data:
        raise KeyError(f"signal key '{signal_key}' not in PSFASCII keys {sorted(data)} ({path})")
    freq = np.asarray([float(np.real(v)) for v in data[sweep_key]], dtype=np.float64)
    vals = np.asarray([complex(v) for v in data[signal_key]], dtype=np.complex128)
    if len(freq) != len(vals) or len(freq) == 0:
        raise ValueError(f"mismatched PSFASCII AC lengths: {len(freq)} vs {len(vals)}")
    return freq, vals
