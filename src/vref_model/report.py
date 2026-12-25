"""Markdown and JSON report helpers."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vref_model.cli_helpers import resolve_engine_label
from vref_model.compare import DEFAULT_REL_TOL

METRICS_JSON_NAME = "vref_metrics.json"

BENCH_FIGURES: tuple[tuple[str, str], ...] = (
    ("temp_sweep.svg", "Temperature coefficient"),
    ("line_reg.svg", "Line regulation"),
    ("load_reg.svg", "Load regulation"),
    ("psrr.svg", "PSRR vs frequency"),
    ("noise_spectrum.svg", "Output noise spectrum"),
    ("startup_waveform.svg", "Startup transient"),
    ("dropout_sweep.svg", "Dropout voltage"),
    ("zout.svg", "Output impedance"),
    ("load_step.svg", "Load-step transient"),
    ("iq_shdn.svg", "IQ and dynamic EN/SHDN"),
    ("shunt_iv.svg", "Shunt cathode I-V"),
)

METRIC_SECTIONS: tuple[str, ...] = (
    "temp",
    "line",
    "load",
    "psrr",
    "noise",
    "startup",
    "dropout",
    "zout",
    "load_step",
    "iq_shdn",
    "shunt_iv",
)


def _utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _figure_block(rel_path: str, caption: str) -> str:
    """Markdown image block using a path relative to the report file."""
    return f"![{caption}]({rel_path})\n\n*{caption}*\n"


def read_metrics_json(path: Path) -> dict[str, Any] | None:
    """Load metrics JSON if present."""
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_metrics_json(path: Path, metrics: dict[str, Any]) -> Path:
    """Write metrics dict as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return path


def format_section_metrics(section: str, metrics: dict[str, Any]) -> str:
    """Render one bench metrics section as Markdown."""
    heading = section.replace("_", " ").title()
    lines = [f"### {heading}", "", "| Metric | Value |", "| --- | --- |"]
    for key, value in sorted(metrics.items()):
        if isinstance(value, float):
            lines.append(f"| `{key}` | {value:.6g} |")
        else:
            lines.append(f"| `{key}` | {value} |")
    lines.append("")
    return "\n".join(lines)


def write_bench_report(
    path: Path,
    *,
    title: str,
    metrics: dict[str, Any],
    engine: str = "python",
    figures: tuple[tuple[str, str], ...] = (),
) -> Path:
    """Write a per-bench Markdown report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# {title}",
        "",
        f"- **Generated:** {_utc_timestamp()}",
        f"- **Engine:** {engine}",
        "",
        "## Metrics",
        "",
        "| Key | Value |",
        "| --- | --- |",
    ]
    for key, value in sorted(metrics.items()):
        if isinstance(value, float):
            lines.append(f"| `{key}` | {value:.6g} |")
        else:
            lines.append(f"| `{key}` | {value} |")
    if figures:
        lines.extend(["", "## Figures", ""])
        for rel_path, caption in figures:
            lines.append(_figure_block(rel_path, caption))
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_engine_report(output_dir: Path, *, engine: str) -> Path | None:
    """Write top-level ``REPORT.md`` linking bench reports, figures, and metrics."""
    bench_reports = sorted(output_dir.glob("*_REPORT.md"))
    bench_reports = [p for p in bench_reports if p.name != "REPORT.md"]
    metrics_path = output_dir / METRICS_JSON_NAME

    if not bench_reports and not metrics_path.is_file():
        return None

    engine_label = resolve_engine_label(engine)
    lines = [
        f"# voltage-reference-model — {engine_label}",
        "",
        f"- **Engine:** `{engine}`",
        f"- **Generated:** {_utc_timestamp()}",
        f"- **Output directory:** `{output_dir.name}/`",
        "",
    ]

    if bench_reports:
        lines.extend(["## Bench reports", ""])
        for report in bench_reports:
            label = report.stem.replace("_REPORT", "").replace("_", " ")
            lines.append(f"- [{label}]({report.name})")
        lines.append("")

    present_figs = [(name, cap) for name, cap in BENCH_FIGURES if (output_dir / name).is_file()]
    if present_figs:
        lines.extend(["## Figures", ""])
        for name, caption in present_figs:
            lines.append(_figure_block(name, caption))

    compare_report = output_dir.parent / "COMPARE_REPORT.md"
    if compare_report.is_file():
        lines.extend(
            [
                "## Cross-engine comparison",
                "",
                "Peer spread across simulation engines is summarized in "
                "[COMPARE_REPORT.md](../COMPARE_REPORT.md) "
                f"(default **{DEFAULT_REL_TOL * 100:.0g}%** relative tolerance vs Python).",
                "",
            ]
        )

    report = read_metrics_json(metrics_path)
    if report is not None:
        lines.extend(["## Combined metrics", ""])
        for section in METRIC_SECTIONS:
            block = report.get(section)
            if isinstance(block, dict) and block:
                lines.append(format_section_metrics(section, block))

    lines.extend(
        [
            "## Data files",
            "",
            "| File | Description |",
            "| --- | --- |",
            f"| `{METRICS_JSON_NAME}` | All scalar metrics |",
            "| `*.csv` | Bench sweep data |",
            "| `logs/` | Simulation logs and netlists |",
            "",
        ]
    )

    path = output_dir / "REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_output_root_report(output_root: Path, *, reference_engine: str = "python") -> Path | None:
    """Write ``outputs/REPORT.md`` indexing per-engine reports and key figures."""
    engines = ("python", "ngspice", "spectre")
    engine_reports = [
        (engine, output_root / engine / "REPORT.md")
        for engine in engines
        if (output_root / engine).is_dir()
    ]
    compare_path = output_root / "COMPARE_REPORT.md"

    if not engine_reports and not compare_path.is_file():
        return None

    lines = [
        "# voltage-reference-model — simulation report",
        "",
        f"- **Generated:** {_utc_timestamp()}",
        f"- **Output root:** `{output_root}`",
        f"- **Reference engine:** `{reference_engine}`",
        "",
    ]

    if engine_reports:
        lines.extend(["## Engine reports", ""])
        for engine, report_path in engine_reports:
            if report_path.is_file():
                lines.append(f"- [{engine}]({engine}/REPORT.md)")
            else:
                lines.append(f"- `{engine}/` (no REPORT.md yet)")
        lines.append("")

    if compare_path.is_file():
        lines.extend(
            [
                "## Cross-engine comparison",
                "",
                "[COMPARE_REPORT.md](COMPARE_REPORT.md)",
                "",
            ]
        )

    ref_dir = output_root / reference_engine
    present_figs = [(name, cap) for name, cap in BENCH_FIGURES if (ref_dir / name).is_file()]
    if present_figs:
        lines.extend([f"## Figures ({reference_engine})", ""])
        for name, caption in present_figs:
            lines.append(_figure_block(f"{reference_engine}/{name}", caption))

    cosim_root = output_root / "cosim"
    if cosim_root.is_dir():
        lines.extend(["## Cosim reports", ""])
        for target in ("adc", "dac", "comparator"):
            cosim_report = cosim_root / target / "COSIM_REPORT.md"
            if cosim_report.is_file():
                lines.append(f"- [{target}](cosim/{target}/COSIM_REPORT.md)")
        lines.append("")

    path = output_root / "REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
