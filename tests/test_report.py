"""Tests for REPORT.md generation."""

from __future__ import annotations

from pathlib import Path

from vref_model.report import write_engine_report, write_output_root_report


def test_write_engine_report(tmp_path: Path) -> None:
    """Engine report includes figures and metrics when artifacts exist."""
    engine_dir = tmp_path / "python"
    engine_dir.mkdir()
    (engine_dir / "temp_sweep.svg").write_text("<svg></svg>", encoding="utf-8")
    (engine_dir / "shunt_iv.svg").write_text("<svg></svg>", encoding="utf-8")
    (engine_dir / "TEMP_REPORT.md").write_text("# temp", encoding="utf-8")
    (engine_dir / "SHUNT_IV_REPORT.md").write_text("# shunt", encoding="utf-8")
    (engine_dir / "vref_metrics.json").write_text(
        '{"temp": {"vout_at_t0_v": 1.025, "source": "python"}, '
        '"shunt_iv": {"vka_at_10ma_v": 2.497, "source": "python"}}',
        encoding="utf-8",
    )
    path = write_engine_report(engine_dir, engine="python")
    assert path is not None
    text = path.read_text(encoding="utf-8")
    assert "temp_sweep.svg" in text
    assert "shunt_iv.svg" in text
    assert "Combined metrics" in text
    assert "vout_at_t0_v" in text
    assert "vka_at_10ma_v" in text


def test_write_output_root_report(tmp_path: Path) -> None:
    """Root report links engine reports and embeds reference figures."""
    python_dir = tmp_path / "python"
    python_dir.mkdir()
    (python_dir / "REPORT.md").write_text("# python", encoding="utf-8")
    (python_dir / "psrr.svg").write_text("<svg></svg>", encoding="utf-8")
    (python_dir / "shunt_iv.svg").write_text("<svg></svg>", encoding="utf-8")
    (tmp_path / "COMPARE_REPORT.md").write_text("# compare", encoding="utf-8")
    path = write_output_root_report(tmp_path)
    assert path is not None
    text = path.read_text(encoding="utf-8")
    assert "python/REPORT.md" in text
    assert "python/psrr.svg" in text
    assert "python/shunt_iv.svg" in text
    assert "COMPARE_REPORT.md" in text
