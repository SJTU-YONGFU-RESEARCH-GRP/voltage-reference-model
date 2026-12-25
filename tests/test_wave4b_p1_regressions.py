"""Regression tests for Wave 4B R1 GPT review P1 items #1-#8."""

from __future__ import annotations

import argparse
import json
import math
import os
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vref_model.bench_runner import merge_metrics_section, run_bench
from vref_model.cli_helpers import add_output_args, resolve_output_dir
from vref_model.compare import compare_engine_metrics, within_relative_tol
from vref_model.config import BenchSweepConfig, VrefConfig, VrefNoiseConfig
from vref_model.core import dc_vout
from vref_model.ngspice_engine import (
    NgspiceNotFoundError,
    find_ngspice_executable,
    simulate_noise_ngspice,
    simulate_psrr_ngspice,
    simulate_startup_ngspice,
)
from vref_model.noise import simulate_noise
from vref_model.psrr import build_psrr_result, simulate_psrr
from vref_model.shunt import (
    ShuntSweepConfig,
    ShuntVrefConfig,
    plot_shunt_iv,
    simulate_shunt_iv,
    solve_shunt_vka,
)
from vref_model.spectre_engine import (
    SpectreNotFoundError,
    find_spectre_executable,
    simulate_startup_spectre,
)
from vref_model.startup import simulate_startup

ROOT = Path(__file__).resolve().parents[1]


def _has_ngspice() -> bool:
    try:
        find_ngspice_executable()
        return True
    except NgspiceNotFoundError:
        return False


def _has_spectre() -> bool:
    try:
        find_spectre_executable()
        return True
    except SpectreNotFoundError:
        return False


# ---------------------------------------------------------------------------
# #1: compare.py strict mode — require all engines, finite values, never PASS on 0 rows
# ---------------------------------------------------------------------------


def test_p1_1_compare_rejects_empty_missing_nonfinite_and_bad_source(tmp_path: Path) -> None:
    """compare_engine_metrics never passes on 0 rows, missing engines, NaN/inf, or bad source."""
    # Non-finite values must fail within_relative_tol even when both are NaN/inf
    assert not within_relative_tol(float("nan"), float("nan"))
    assert not within_relative_tol(float("inf"), float("inf"))
    assert not within_relative_tol(1.0, float("nan"))

    # Empty output root -> 0 rows -> FAIL
    res_empty = compare_engine_metrics(tmp_path)
    assert res_empty.rows == []
    assert not res_empty.passed

    # Helper to write metrics JSON for one engine
    def _write_metrics(engine: str, payload: dict[str, dict[str, object]]) -> None:
        d = tmp_path / engine
        d.mkdir(parents=True, exist_ok=True)
        (d / "vref_metrics.json").write_text(json.dumps(payload), encoding="utf-8")

    # Python only (no candidates) -> FAIL
    _write_metrics("python", {"temp": {"vout_at_t0_v": 1.025, "source": "python"}})
    res_py_only = compare_engine_metrics(tmp_path, metric_keys=("temp.vout_at_t0_v",))
    assert not res_py_only.passed

    # Python + ngspice present, spectre missing -> strict mode FAIL, non-strict PASS
    _write_metrics("ngspice", {"temp": {"vout_at_t0_v": 1.025, "source": "ngspice"}})
    res_missing_sp = compare_engine_metrics(
        tmp_path,
        engines=("python", "ngspice", "spectre"),
        metric_keys=("temp.vout_at_t0_v",),
        strict=True,
    )
    assert not res_missing_sp.passed
    assert res_missing_sp.missing_engines == ("spectre",)

    # Non-strict mode with 0 matching keys -> STILL FAIL
    res_zero_rows = compare_engine_metrics(
        tmp_path,
        engines=("python", "ngspice"),
        metric_keys=("nonexistent.metric",),
        strict=False,
    )
    assert res_zero_rows.rows == []
    assert not res_zero_rows.passed

    # Add spectre with matching source -> strict PASS
    _write_metrics("spectre", {"temp": {"vout_at_t0_v": 1.025, "source": "spectre"}})
    res_ok = compare_engine_metrics(
        tmp_path,
        engines=("python", "ngspice", "spectre"),
        metric_keys=("temp.vout_at_t0_v",),
        strict=True,
    )
    assert res_ok.passed
    assert len(res_ok.rows) == 1

    # Both reference and candidate NaN -> FAIL
    _write_metrics("python", {"temp": {"vout_at_t0_v": float("nan"), "source": "python"}})
    _write_metrics("ngspice", {"temp": {"vout_at_t0_v": float("nan"), "source": "ngspice"}})
    res_nan = compare_engine_metrics(
        tmp_path,
        engines=("python", "ngspice"),
        metric_keys=("temp.vout_at_t0_v",),
        strict=True,
    )
    assert not res_nan.passed

    # Mismatched source provenance (python metrics inside ngspice folder) -> FAIL
    _write_metrics("python", {"temp": {"vout_at_t0_v": 1.025, "source": "python"}})
    _write_metrics("ngspice", {"temp": {"vout_at_t0_v": 1.025, "source": "python"}})
    res_bad_src = compare_engine_metrics(
        tmp_path,
        engines=("python", "ngspice"),
        metric_keys=("temp.vout_at_t0_v",),
        strict=True,
    )
    assert not res_bad_src.passed

    # CLI --check-parity on empty directory must exit non-zero
    empty_dir = tmp_path / "empty_cli"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "compare_engines.py"),
            "--output-root",
            str(empty_dir),
            "--check-parity",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1


# ---------------------------------------------------------------------------
# #2: scripts/run_all_simulations.sh --skip-missing must NEVER swallow bench failures
# ---------------------------------------------------------------------------


def test_p1_2_run_all_skip_missing_propagates_bench_failure(tmp_path: Path) -> None:
    """--skip-missing only skips missing binaries and never swallows a failing bench."""
    fake_py = tmp_path / "fake_python.sh"
    fake_py.write_text(
        "#!/usr/bin/env bash\n"
        "echo 'Simulated bench failure' >&2\n"
        "exit 42\n",
        encoding="utf-8",
    )
    fake_py.chmod(fake_py.stat().st_mode | stat.S_IXUSR)

    env = os.environ.copy()
    env["PYTHON"] = str(fake_py)
    proc = subprocess.run(
        [
            "bash",
            str(ROOT / "scripts" / "run_all_simulations.sh"),
            "--skip-missing",
            "--output-root",
            str(tmp_path / "out"),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 42


# ---------------------------------------------------------------------------
# #3: cli_helpers.py & bench_runner.py per-engine output dir & source provenance
# ---------------------------------------------------------------------------


def test_p1_3_per_engine_output_dir_and_source_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Native engines default to outputs/<engine> and refuse mismatched source provenance."""
    parser = argparse.ArgumentParser()
    add_output_args(parser)
    args = parser.parse_args([])
    assert args.output_dir is None
    assert resolve_output_dir(args.output_dir, "python") == Path("outputs/python")
    assert resolve_output_dir(args.output_dir, "ngspice") == Path("outputs/ngspice")
    assert resolve_output_dir(args.output_dir, "spectre") == Path("outputs/spectre")
    assert resolve_output_dir(str(tmp_path / "custom"), "ngspice") == tmp_path / "custom"

    monkeypatch.chdir(tmp_path)
    cfg = VrefConfig()
    run_bench(
        cfg,
        simulator="ngspice",
        output_dir=None,
        section="temp",
        report_title="Temp",
        report_stem="temp_sweep",
        report_name="TEMP_REPORT.md",
        simulate_python=lambda _c: {"source": "python"},
        simulate_ngspice=lambda _c, _d: {"vout_at_t0_v": 1.025, "source": "ngspice"},
        metrics_fn=lambda r: {"vout_at_t0_v": r["vout_at_t0_v"], "source": r["source"]},
    )
    assert (tmp_path / "outputs" / "ngspice" / "vref_metrics.json").is_file()
    assert not (tmp_path / "outputs" / "python").exists()

    # Mismatched source returned by simulator function must raise ValueError
    with pytest.raises(ValueError, match="unexpected source"):
        run_bench(
            cfg,
            simulator="ngspice",
            output_dir=tmp_path / "bad_src",
            section="temp",
            report_title="Temp",
            report_stem="temp_sweep",
            report_name="TEMP_REPORT.md",
            simulate_python=lambda _c: {"source": "python"},
            simulate_ngspice=lambda _c, _d: {"vout_at_t0_v": 1.025, "source": "python"},
            metrics_fn=lambda r: {"vout_at_t0_v": r["vout_at_t0_v"], "source": r["source"]},
        )

    # Mixing a second engine's metrics into an existing engine directory must raise ValueError
    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    merge_metrics_section(
        mixed_dir,
        "temp",
        {"vout_at_t0_v": 1.025, "source": "python"},
        expected_source="python",
    )
    with pytest.raises(ValueError, match="Refusing to mix simulator"):
        merge_metrics_section(
            mixed_dir,
            "line",
            {"line_reg_v_per_v": 1e-4, "source": "ngspice"},
            expected_source="ngspice",
        )


# ---------------------------------------------------------------------------
# #4: startup.py independent DC steady-state target and non-convergence flag
# ---------------------------------------------------------------------------


def test_p1_4_startup_uses_independent_dc_target_and_flags_non_convergence() -> None:
    """Startup settling uses independent DC target (~345.388 us) and flags short windows."""
    cfg = VrefConfig()
    res = simulate_startup(cfg)
    expected_t_settle = cfg.tau_start_s * math.log(1.0 / cfg.sweep.settle_epsilon_frac)
    assert res["converged"] is True
    assert res["vout_target_v"] == pytest.approx(dc_vout(cfg), rel=1e-12)
    assert res["t_settle_s"] == pytest.approx(expected_t_settle, rel=1e-3)
    # Must NOT report the biased 343.170 us last-sample value
    assert res["t_settle_s"] > 344.5e-6

    # Truncated startup window (2 * tau) never enters ±0.1% band -> non-converged + NaN
    cfg_short = VrefConfig(
        tau_start_s=50.0e-6,
        sweep=BenchSweepConfig(startup_duration_s=100.0e-6, startup_points=500),
    )
    res_short = simulate_startup(cfg_short)
    assert res_short["converged"] is False
    assert math.isnan(res_short["t_settle_s"])


# ---------------------------------------------------------------------------
# #5: Unified dynamic EN state equation across Python / ngspice / Verilog-A
# ---------------------------------------------------------------------------


def test_p1_5_dynamic_en_threshold_state_equation_python() -> None:
    """At V(en) == V_EN_TH with dynamic EN, Python settles to half-amplitude with tau_eff."""
    cfg = VrefConfig(
        v_nom_v=1.024,
        vdd_nom_v=1.8,
        v_en_th_v=1.8,
        tau_start_s=50.0e-6,
        tau_shdn_s=20.0e-6,
        v_init_v=0.0,
        enable_dynamic_en=True,
        noise=VrefNoiseConfig(enable_noise=False),
    )
    res = simulate_startup(cfg)
    expected_target = 0.5 * dc_vout(cfg)
    expected_tau = 0.5 * (cfg.tau_start_s + cfg.tau_shdn_s)
    expected_t_settle = expected_tau * math.log(1.0 / cfg.sweep.settle_epsilon_frac)

    assert res["converged"] is True
    assert res["vout_target_v"] == pytest.approx(expected_target, rel=1e-6)
    assert res["vout_final_v"] == pytest.approx(expected_target, rel=1e-3)
    assert res["t_settle_s"] == pytest.approx(expected_t_settle, rel=2e-3)


@pytest.mark.skipif(not _has_ngspice(), reason="ngspice not available")
def test_p1_5_dynamic_en_threshold_parity_ngspice(tmp_path: Path) -> None:
    """ngspice dynamic EN startup matches Python half-amplitude and tau_eff at threshold."""
    cfg = VrefConfig(
        v_nom_v=1.024,
        vdd_nom_v=1.8,
        v_en_th_v=1.8,
        tau_start_s=50.0e-6,
        tau_shdn_s=20.0e-6,
        v_init_v=0.0,
        enable_dynamic_en=True,
        noise=VrefNoiseConfig(enable_noise=False),
    )
    py_res = simulate_startup(cfg)
    ng_res = simulate_startup_ngspice(cfg, tmp_path / "ng_en")
    assert ng_res["converged"] is True
    assert ng_res["vout_final_v"] == pytest.approx(py_res["vout_final_v"], rel=1e-3)
    assert ng_res["t_settle_s"] == pytest.approx(py_res["t_settle_s"], rel=0.01)


@pytest.mark.skipif(not _has_spectre(), reason="Cadence Spectre not available")
def test_p1_5_dynamic_en_threshold_parity_spectre(tmp_path: Path) -> None:
    """Spectre VA dynamic EN startup matches Python half-amplitude and tau_eff at threshold."""
    cfg = VrefConfig(
        v_nom_v=1.024,
        vdd_nom_v=1.8,
        v_en_th_v=1.8,
        tau_start_s=50.0e-6,
        tau_shdn_s=20.0e-6,
        v_init_v=0.0,
        enable_dynamic_en=True,
        noise=VrefNoiseConfig(enable_noise=False),
    )
    py_res = simulate_startup(cfg)
    sp_res = simulate_startup_spectre(cfg, tmp_path / "sp_en")
    assert sp_res["converged"] is True
    assert sp_res["vout_final_v"] == pytest.approx(py_res["vout_final_v"], rel=1e-3)
    assert sp_res["t_settle_s"] == pytest.approx(py_res["t_settle_s"], rel=0.01)
    assert list(tmp_path.rglob("*ahdlSimDB*")) == []


# ---------------------------------------------------------------------------
# #6: noise.py de-embeds LP / peaking shaping before extracting flicker corner
# ---------------------------------------------------------------------------


def test_p1_6_noise_deembeds_lp_and_peaking_for_flicker_corner(tmp_path: Path) -> None:
    """100 Hz LP and resonance peaking do not corrupt extracted 100 Hz flicker corner."""
    cfg_lp = VrefConfig(
        noise=VrefNoiseConfig(
            en_white_v_per_sqrt_hz=10.0e-9,
            en_flicker_1hz_v_per_sqrt_hz=100.0e-9,
            en_flicker_ef=1.0,
            en_lp_pole_hz=100.0,
            enable_noise=True,
        )
    )
    res_lp = simulate_noise(cfg_lp)
    # True corner is 100 Hz (must NOT be miscomputed as ~58.83 Hz)
    assert res_lp["flicker_corner_hz"] == pytest.approx(100.0, rel=0.01)
    assert res_lp["en_white_v_per_sqrt_hz"] == pytest.approx(10.0e-9, rel=0.01)
    assert res_lp["en_flicker_1hz_v_per_sqrt_hz"] == pytest.approx(100.0e-9, rel=0.01)

    # Combined peaking at 100 Hz + 100 Hz LP still recovers 100 Hz flicker corner
    cfg_both = VrefConfig(
        noise=VrefNoiseConfig(
            en_white_v_per_sqrt_hz=10.0e-9,
            en_flicker_1hz_v_per_sqrt_hz=100.0e-9,
            en_flicker_ef=1.0,
            en_peak_gain=3.0,
            en_peak_f0_hz=100.0,
            en_peak_q=2.0,
            en_lp_pole_hz=100.0,
            enable_noise=True,
        )
    )
    res_both = simulate_noise(cfg_both)
    assert res_both["flicker_corner_hz"] == pytest.approx(100.0, rel=0.01)
    assert res_both["integrated_noise_v"] > res_lp["integrated_noise_v"]

    if _has_ngspice():
        ng_lp = simulate_noise_ngspice(cfg_lp, tmp_path / "ng_lp")
        assert ng_lp["flicker_corner_hz"] == pytest.approx(100.0, rel=0.02)


# ---------------------------------------------------------------------------
# #7: psrr.py separates true DC (0 Hz) from 1 Hz / f_start AC frequency points
# ---------------------------------------------------------------------------


def test_p1_7_psrr_separates_dc_and_1hz_labels(tmp_path: Path) -> None:
    """3rd-order split PSRR separates DC (112.04 dB) from 1 Hz (140 dB) cleanly."""
    cfg_o3 = VrefConfig(
        v_nom_v=2.5,
        vdd_nom_v=5.0,
        line_reg_v_per_v=2.5e-6,
        psrr_dc_db=140.0,
        psrr_zero_hz=1.2e3,
        line_pole_hz=450.0e3,
        psrr_order=3,
        line_psrr_split_hz=1.0e-3,
    )
    py_p = simulate_psrr(cfg_o3)
    expected_dc_db = -20.0 * math.log10(2.5e-6)  # 112.0412 dB
    assert py_p["psrr_dc_db"] == pytest.approx(expected_dc_db, rel=1e-4)
    assert py_p["psrr_1hz_db"] == pytest.approx(140.0, abs=0.05)
    assert py_p["psrr_f_start_hz"] == pytest.approx(1.0)
    assert py_p["psrr_f_start_db"] == pytest.approx(140.0, abs=0.05)

    if _has_ngspice():
        ng_p = simulate_psrr_ngspice(cfg_o3, tmp_path / "ng_psrr")
        assert ng_p["psrr_dc_db"] == pytest.approx(expected_dc_db, rel=1e-3)
        assert ng_p["psrr_1hz_db"] == pytest.approx(140.0, abs=0.05)

    # Without explicit DC value and starting above 1 Hz, DC and 1 Hz must be NaN (never mislabeled)
    raw = build_psrr_result(
        cfg_o3,
        np.array([100.0, 1000.0], dtype=np.float64),
        np.array([135.0, 125.0], dtype=np.float64),
    )
    assert math.isnan(raw["psrr_dc_db"])
    assert math.isnan(raw["psrr_1hz_db"])
    assert raw["psrr_f_start_hz"] == pytest.approx(100.0)
    assert raw["psrr_f_start_db"] == pytest.approx(135.0)
    assert raw["psrr_1khz_db"] == pytest.approx(125.0)


# ---------------------------------------------------------------------------
# #8: shunt.py fixed 10 mA lookup and out-of-range check
# ---------------------------------------------------------------------------


def test_p1_8_shunt_vka_10ma_fixed_lookup_and_range_check(tmp_path: Path) -> None:
    """vka_at_10ma_v always looks up 10 mA (not ik_bias_a=8 uA) and returns NaN if out of range."""
    cfg_low_bias = ShuntVrefConfig(
        v_ref_v=2.495,
        i_k_min_a=0.4e-3,
        i_k_max_a=0.1,
        v_knee_v=0.28,
        sweep=ShuntSweepConfig(ik_start_scale=0.01, ik_points=81, ik_bias_a=8.0e-6),
    )
    iv = simulate_shunt_iv(cfg_low_bias)
    vka_10ma_exact = solve_shunt_vka(cfg_low_bias, 10.0e-3)
    vka_8ua_exact = solve_shunt_vka(cfg_low_bias, 8.0e-6)
    assert abs(vka_10ma_exact - vka_8ua_exact) > 0.5
    assert iv["vka_at_10ma_v"] == pytest.approx(vka_10ma_exact, rel=1e-3)
    assert iv["vka_at_bias_v"] == pytest.approx(vka_8ua_exact, rel=1e-2)

    # Sweep capped at 5 mA (< 10 mA) -> vka_at_10ma_v must be NaN, not silently clamped to 5 mA
    cfg_no_10ma = ShuntVrefConfig(
        v_ref_v=2.495,
        i_k_min_a=0.4e-3,
        i_k_max_a=5.0e-3,
        sweep=ShuntSweepConfig(ik_start_scale=0.01, ik_points=41, ik_bias_a=2.0e-3),
    )
    iv_oor = simulate_shunt_iv(cfg_no_10ma)
    assert math.isnan(iv_oor["vka_at_10ma_v"])
    assert iv_oor["vka_at_bias_v"] == pytest.approx(solve_shunt_vka(cfg_no_10ma, 2.0e-3), rel=1e-3)
    svg = plot_shunt_iv(iv_oor, tmp_path / "shunt_oor.svg")
    assert svg.is_file() and svg.stat().st_size > 100
