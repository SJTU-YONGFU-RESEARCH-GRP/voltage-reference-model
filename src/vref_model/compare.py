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
    missing_engines: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


def within_relative_tol(reference: float, actual: float, *, rtol: float = DEFAULT_REL_TOL) -> bool:
    """Return whether actual is finite and within relative tolerance of finite reference."""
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
    if node is None or isinstance(node, bool):
        return None
    try:
        return float(node)
    except (TypeError, ValueError):
        return None


def _section_source(metrics: dict[str, Any], key: str) -> str | None:
    section = key.split(".", 1)[0]
    block = metrics.get(section)
    if not isinstance(block, dict):
        return None
    src = block.get("source")
    return str(src) if src is not None else None


def compare_engine_metrics(
    output_root: Path,
    *,
    engines: tuple[str, ...] = DEFAULT_ENGINES,
    metric_keys: tuple[str, ...] = (
        "temp.vout_at_t0_v",
        "line.line_reg_v_per_v",
        "load.load_reg_v_per_a",
        "psrr.psrr_dc_db",
        "psrr.psrr_1hz_db",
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
    strict: bool = True,
) -> CompareResult:
    """Compare bench metrics vs the Python reference engine.

    In strict mode (default), all requested engines must be present, every
    requested metric must exist and be finite with matching ``source``
    provenance for every engine, and empty (0-row) comparisons always fail.
    """
    requested = tuple(dict.fromkeys(engines))
    active = tuple(e for e in requested if (output_root / e / METRICS_FILENAME).is_file())
    missing = tuple(e for e in requested if e not in active)
    errors: list[str] = []
    passed = True

    if REFERENCE_ENGINE not in requested:
        errors.append(f"Reference engine '{REFERENCE_ENGINE}' not in requested engines.")
        return CompareResult(
            rows=[],
            passed=False,
            engines_compared=active,
            missing_engines=missing,
            errors=tuple(errors),
        )

    if REFERENCE_ENGINE not in active:
        errors.append(f"Missing metrics for reference engine '{REFERENCE_ENGINE}'.")
        return CompareResult(
            rows=[],
            passed=False,
            engines_compared=active,
            missing_engines=missing,
            errors=tuple(errors),
        )

    requested_candidates = tuple(e for e in requested if e != REFERENCE_ENGINE)
    active_candidates = tuple(e for e in active if e != REFERENCE_ENGINE)
    if strict and missing:
        errors.append(f"Missing metrics for requested engines: {', '.join(missing)}.")
        passed = False
    if not requested_candidates or not active_candidates:
        errors.append("No candidate engines available for comparison.")
        return CompareResult(
            rows=[],
            passed=False,
            engines_compared=active,
            missing_engines=missing,
            errors=tuple(errors),
        )

    loaded: dict[str, dict[str, Any]] = {}
    for engine in active:
        loaded[engine] = json.loads((output_root / engine / METRICS_FILENAME).read_text())

    rows: list[CompareRow] = []
    table_engines = requested if strict else active
    candidates_to_check = requested_candidates if strict else active_candidates

    for key in metric_keys:
        ref_val = _metric_value(loaded[REFERENCE_ENGINE], key)
        ref_src = _section_source(loaded[REFERENCE_ENGINE], key)
        values: dict[str, float] = {}
        row_ok = True

        if ref_val is None or not np.isfinite(ref_val):
            if not strict:
                continue
            row_ok = False
            values[REFERENCE_ENGINE] = float("nan") if ref_val is None else ref_val
            errors.append(f"Metric '{key}' missing or non-finite for '{REFERENCE_ENGINE}'.")
        else:
            values[REFERENCE_ENGINE] = ref_val

        if ref_src is not None and ref_src != REFERENCE_ENGINE:
            row_ok = False
            errors.append(
                f"Source mismatch for '{key}' in '{REFERENCE_ENGINE}': got '{ref_src}'."
            )
        elif strict and ref_src != REFERENCE_ENGINE:
            row_ok = False
            errors.append(f"Missing source provenance for '{key}' in '{REFERENCE_ENGINE}'.")

        for engine in candidates_to_check:
            if engine not in loaded:
                row_ok = False
                values[engine] = float("nan")
                continue
            val = _metric_value(loaded[engine], key)
            src = _section_source(loaded[engine], key)
            if val is None or not np.isfinite(val):
                if strict:
                    row_ok = False
                    values[engine] = float("nan") if val is None else val
                    errors.append(f"Metric '{key}' missing or non-finite for '{engine}'.")
                continue
            values[engine] = val
            if src is not None and src != engine:
                row_ok = False
                errors.append(f"Source mismatch for '{key}' in '{engine}': got '{src}'.")
            elif strict and src != engine:
                row_ok = False
                errors.append(f"Missing source provenance for '{key}' in '{engine}'.")

        if not strict and len(values) < 2:
            continue

        finite_vals = [v for v in values.values() if np.isfinite(v)]
        if len(finite_vals) == len(values) and len(finite_vals) >= 2 and ref_val is not None:
            spread = max(finite_vals) - min(finite_vals)
            tol_ok = all(within_relative_tol(ref_val, v, rtol=rtol) for v in finite_vals)
            row_passed = row_ok and tol_ok
        else:
            spread = float("nan")
            row_passed = False

        passed = passed and row_passed
        rows.append(
            CompareRow(
                metric=key,
                reference=float("nan") if ref_val is None else ref_val,
                values=values,
                spread=spread,
                passed=row_passed,
            )
        )

    if not rows:
        passed = False
        errors.append("No comparable metric rows found.")

    return CompareResult(
        rows=rows,
        passed=passed,
        engines_compared=table_engines,
        missing_engines=missing,
        errors=tuple(errors),
    )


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
    if result.missing_engines:
        lines.append("")
        lines.append(f"Missing engines: {', '.join(result.missing_engines)}")
    if result.errors:
        lines.append("")
        for err in result.errors:
            lines.append(f"- Error: {err}")
    lines.append("")
    lines.append(f"Overall: **{'PASS' if result.passed else 'FAIL'}**")
    return "\n".join(lines)
