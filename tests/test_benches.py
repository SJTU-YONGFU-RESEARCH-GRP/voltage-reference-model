"""Smoke tests for bench scripts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


@pytest.mark.parametrize(
    "script",
    [
        "run_temp_sweep.py",
        "run_line_reg.py",
        "run_load_reg.py",
        "run_psrr.py",
        "run_noise.py",
        "run_startup.py",
        "run_dropout.py",
    ],
)
def test_bench_script_python(tmp_path: Path, script: str) -> None:
    """Each bench script runs with --simulator python."""
    out = tmp_path / script.replace(".py", "")
    cmd = [
        sys.executable,
        str(SCRIPTS / script),
        "--simulator",
        "python",
        "--output-dir",
        str(out),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
    assert (out / "vref_metrics.json").is_file()
