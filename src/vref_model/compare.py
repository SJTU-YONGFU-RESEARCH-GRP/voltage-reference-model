"""Cross-engine metric comparison."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_ENGINES = ("python", "ngspice", "spectre")
DEFAULT_REL_TOL = 0.02
REFERENCE_ENGINE = "python"
METRICS_FILENAME = "vref_metrics.json"


@dataclass(frozen=True)
class CompareRow:
    """One metric comparison vs the Python reference."""

    metric: str
    reference: float
    values: dict[str, float]
    spread: float
    passed: bool


@dataclass(frozen=True)
class CompareResult:
    """Engine comparison outcome."""

    rows: list[CompareRow]
    passed: bool
    engines_compared: tuple[str, ...]


def within_relative_tol(reference: float, actual: float, *, rtol: float = DEFAULT_REL_TOL) -> bool:
    """Return whether actual is within relative tolerance of reference."""
    if not np.isfinite(reference) and not np.isfinite(actual):
        return True
    if not np.isfinite(reference) or not np.isfinite(actual):
        return False
    ref_mag = max(abs(reference), 1.0e-30)
    return abs(actual - reference) / ref_mag <= rtol


def _metric_value(metrics: dict[str, Any], key: str) -> float | None:
    parts = key.split(".")
    node: Any = metrics
    for part in parts:
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    if node is None:
        return None
    return float(node)


def compare_engine_metrics(
    output_root: Path,
    *,
    engines: tuple[str, ...] = DEFAULT_ENGINES,
    metric_keys: tuple[str, ...] = (
        "temp.vout_at_t0_v",
        "line.line_reg_v_per_v",
        "load.load_reg_v_per_a",
        "psrr.psrr_dc_db",
        "noise.flicker_corner_hz",
        "startup.t_settle_s",
        "dropout.dropout_v",
        "zout.zout_dc_ohm",
        "load_step.undershoot_v",
        "iq_shdn.t_on_s",
        "shunt_iv.vka_at_10ma_v",
        "shunt_iv.z_ka_dc_ohm",
    ),
    rtol: float = DEFAULT_REL_TOL,
) -> CompareResult:
    """Compare bench metrics vs the Python reference engine."""
    rows: list[CompareRow] = []
    passed = True
    active = tuple(e for e in engines if (output_root / e / METRICS_FILENAME).is_file())
    candidates = tuple(e for e in active if e != REFERENCE_ENGINE)
    if REFERENCE_ENGINE not in active or not candidates:
        return CompareResult(rows=[], passed=True, engines_compared=active)

    ref_metrics = json.loads((output_root / REFERENCE_ENGINE / METRICS_FILENAME).read_text())
    for key in metric_keys:
        ref_val = _metric_value(ref_metrics, key)
        if ref_val is None:
            continue
        values: dict[str, float] = {REFERENCE_ENGINE: ref_val}
        for engine in candidates:
            metrics = json.loads((output_root / engine / METRICS_FILENAME).read_text())
            val = _metric_value(metrics, key)
            if val is not None:
                values[engine] = val
        if len(values) < 2:
            continue
        spread = max(values.values()) - min(values.values())
        row_passed = all(within_relative_tol(ref_val, v, rtol=rtol) for v in values.values())
        passed = passed and row_passed
        rows.append(
            CompareRow(
                metric=key,
                reference=ref_val,
                values=values,
                spread=spread,
                passed=row_passed,
            )
        )
    return CompareResult(rows=rows, passed=passed, engines_compared=active)


def format_compare_table(result: CompareResult) -> str:
    """Format comparison rows as Markdown."""
    lines = [
        "# vref-model — engine comparison",
        "",
        "| Metric | Reference | " + " | ".join(result.engines_compared) + " | Spread | Pass |",
        "| --- | --- | " + " | ".join(["---"] * len(result.engines_compared)) + " | --- | --- |",
    ]
    for row in result.rows:
        vals = " | ".join(f"{row.values.get(e, float('nan')):.6g}" for e in result.engines_compared)
        lines.append(
            f"| `{row.metric}` | {row.reference:.6g} | {vals} | {row.spread:.6g} | "
            f"{'yes' if row.passed else 'no'} |"
        )
    lines.append("")
    lines.append(f"Overall: **{'PASS' if result.passed else 'FAIL'}**")
    return "\n".join(lines)
