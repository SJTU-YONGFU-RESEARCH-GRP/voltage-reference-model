"""Shared bench execution helpers for run_*.py scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from vref_model.cli_helpers import resolve_engine_label
from vref_model.config import VrefConfig
from vref_model.io import write_csv
from vref_model.ngspice_engine import NgspiceNotFoundError
from vref_model.report import METRICS_JSON_NAME, write_bench_report, write_metrics_json
from vref_model.spectre_engine import SpectreNotFoundError

METRICS_FILENAME = METRICS_JSON_NAME


def merge_metrics_section(output_dir: Path, section: str, payload: dict[str, Any]) -> None:
    """Merge a bench section into ``vref_metrics.json``."""
    path = output_dir / METRICS_FILENAME
    existing: dict[str, Any] = {}
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
    existing[section] = payload
    write_metrics_json(path, existing)


def run_bench(
    cfg: VrefConfig,
    *,
    simulator: str,
    output_dir: Path,
    section: str,
    report_title: str,
    report_stem: str,
    report_name: str,
    simulate_python: Callable[[VrefConfig], dict[str, Any]],
    simulate_ngspice: Callable[[VrefConfig, Path], dict[str, Any]] | None = None,
    simulate_spectre: Callable[[VrefConfig, Path], dict[str, Any]] | None = None,
    write_csv_fn: Callable[[Path, dict[str, Any]], None] | None = None,
    plot_fn: Callable[[dict[str, Any], Path], Path] | None = None,
    metrics_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Execute one bench for the selected simulator."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if simulator == "python":
        result = simulate_python(cfg)
    elif simulator == "ngspice":
        if simulate_ngspice is None:
            raise NgspiceNotFoundError("ngspice bench not implemented")
        try:
            result = simulate_ngspice(cfg, output_dir)
        except NgspiceNotFoundError:
            raise
    elif simulator == "spectre":
        if simulate_spectre is None:
            raise SpectreNotFoundError("spectre bench not implemented")
        try:
            result = simulate_spectre(cfg, output_dir)
        except SpectreNotFoundError:
            raise
    else:
        msg = f"Unknown simulator: {simulator}"
        raise ValueError(msg)

    if write_csv_fn is not None:
        write_csv_fn(output_dir / f"{report_stem}.csv", result)
    svg_path = output_dir / f"{report_stem}.svg"
    if plot_fn is not None:
        plot_fn(result, svg_path)

    metrics = metrics_fn(result)
    merge_metrics_section(output_dir, section, metrics)
    write_bench_report(
        output_dir / report_name,
        title=report_title,
        metrics=metrics,
        engine=resolve_engine_label(simulator),
        figures=((svg_path.name, report_title),) if plot_fn is not None else (),
    )
    return result
