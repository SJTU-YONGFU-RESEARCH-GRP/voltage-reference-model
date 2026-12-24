"""Unit and 3-engine zero-replay parity tests for the shunt voltage reference macromodel."""

from __future__ import annotations

import ast
import inspect
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vref_model import shunt_engines
from vref_model.ngspice_engine import NgspiceNotFoundError, find_ngspice_executable
from vref_model.shunt import (
    ShuntVrefConfig,
    plot_shunt_iv,
    plot_shunt_noise,
    plot_shunt_temp,
    plot_shunt_zout,
    shunt_ik_dc,
    shunt_noise_density,
    shunt_vref_eff,
    shunt_z_ka_transfer,
    simulate_shunt_iv,
    simulate_shunt_noise,
    simulate_shunt_temp,
    simulate_shunt_zout,
    solve_shunt_vka,
)
from vref_model.shunt_engines import (
    shunt_veriloga_source_path,
    simulate_shunt_iv_ngspice,
    simulate_shunt_iv_spectre,
    simulate_shunt_noise_ngspice,
    simulate_shunt_noise_spectre,
    simulate_shunt_temp_ngspice,
    simulate_shunt_temp_spectre,
    simulate_shunt_zout_ngspice,
    simulate_shunt_zout_spectre,
)
from vref_model.spectre_engine import SpectreNotFoundError, find_spectre_executable

_PYTHON_SHUNT_SIM_FUNCS = frozenset(
    {
        "simulate_shunt_iv",
        "simulate_shunt_temp",
        "simulate_shunt_zout",
        "simulate_shunt_noise",
    }
)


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


@pytest.fixture
def tl431_unity_cfg() -> ShuntVrefConfig:
    """Rich non-ideal TI TL431 unity-gain (2.5 V) configuration."""
    return ShuntVrefConfig(
        v_ref_v=2.495,
        offset_frac=0.002,
        t0_c=25.0,
        tc1_ppm_per_c=25.0,
        tc2_v_per_c2=-6.0e-7,
        tc_poly_v=(2.0e-9,),
        shunt_fixed_mode=False,
        v_ratio_v_per_v=-1.4e-3,
        v_ka_nom_v=2.495,
        i_ref_a=2.0e-6,
        i_k_min_a=0.4e-3,
        i_off_a=0.1e-6,
        z_ka_ohm=0.22,
        z_ka_zero_hz=200.0e3,
        z_ka_pole_hz=2.0e6,
        v_knee_v=0.005,
        i_k_max_a=0.1,
        r1_ohm=0.0,
        r2_ohm=0.0,
        en_white_v_per_sqrt_hz=48.0e-9,
        en_flicker_1hz_v_per_sqrt_hz=200.0e-9,
        en_flicker_ef=1.0,
        enable_noise=True,
    )


@pytest.fixture
def tl431_divider_5v_cfg() -> ShuntVrefConfig:
    """TI TL431 configured for ~5.0 V with R1 = R2 = 10 kΩ divider."""
    return ShuntVrefConfig(
        v_ref_v=2.495,
        offset_frac=0.001,
        t0_c=25.0,
        tc1_ppm_per_c=30.0,
        tc2_v_per_c2=-5.0e-7,
        tc_poly_v=(1.5e-9,),
        shunt_fixed_mode=False,
        v_ratio_v_per_v=-1.4e-3,
        v_ka_nom_v=2.495,
        i_ref_a=2.0e-6,
        i_k_min_a=0.4e-3,
        i_off_a=0.1e-6,
        z_ka_ohm=0.22,
        z_ka_zero_hz=200.0e3,
        z_ka_pole_hz=2.0e6,
        v_knee_v=0.005,
        i_k_max_a=0.1,
        r1_ohm=10.0e3,
        r2_ohm=10.0e3,
        en_white_v_per_sqrt_hz=48.0e-9,
        en_flicker_1hz_v_per_sqrt_hz=200.0e-9,
        en_flicker_ef=1.0,
        enable_noise=True,
    )


@pytest.fixture
def lm4040_fixed_cfg() -> ShuntVrefConfig:
    """TI LM4040 2-pin fixed 2.500 V shunt reference configuration."""
    return ShuntVrefConfig(
        v_ref_v=2.500,
        offset_frac=0.0,
        t0_c=25.0,
        tc1_ppm_per_c=20.0,
        tc2_v_per_c2=-3.0e-7,
        shunt_fixed_mode=True,
        v_ratio_v_per_v=0.0,
        v_ka_nom_v=2.500,
        i_ref_a=0.0,
        i_k_min_a=0.06e-3,
        i_off_a=0.05e-6,
        z_ka_ohm=0.30,
        z_ka_zero_hz=150.0e3,
        z_ka_pole_hz=1.5e6,
        v_knee_v=0.004,
        i_k_max_a=0.015,
        en_white_v_per_sqrt_hz=35.0e-9,
        en_flicker_1hz_v_per_sqrt_hz=150.0e-9,
        en_flicker_ef=1.0,
        enable_noise=True,
    )


# ---------------------------------------------------------------------------
# Static Anti-Replay & Structural Checks
# ---------------------------------------------------------------------------


def test_zero_python_replay_static_shunt() -> None:
    """Confirm shunt_engines.py never imports or calls Python simulate_shunt_* functions."""
    source = inspect.getsource(shunt_engines)
    tree = ast.parse(source)

    imported_names: set[str] = set()
    called_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported_names.add(alias.name)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                called_names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                called_names.add(node.func.attr)

    assert imported_names.isdisjoint(_PYTHON_SHUNT_SIM_FUNCS), (
        f"shunt_engines must not import Python simulate_shunt_*: "
        f"{sorted(imported_names & _PYTHON_SHUNT_SIM_FUNCS)}"
    )
    assert called_names.isdisjoint(_PYTHON_SHUNT_SIM_FUNCS), (
        f"shunt_engines must not call Python simulate_shunt_*: "
        f"{sorted(called_names & _PYTHON_SHUNT_SIM_FUNCS)}"
    )


def test_veriloga_shunt_source_exists() -> None:
    """Verify configurable_vref_shunt.va exists and declares instance_parameter_list."""
    va_path = shunt_veriloga_source_path()
    assert va_path.is_file()
    text = va_path.read_text(encoding="utf-8")
    assert "module configurable_vref_shunt(cathode, anode, ref);" in text
    assert "instance_parameter_list" in text
    assert "laplace_nd" in text


# ---------------------------------------------------------------------------
# Python Unit Tests (Unity-Gain, Divider, Fixed 2-Pin, Knee, V_RATIO, Plots)
# ---------------------------------------------------------------------------


def test_shunt_unity_gain_physics() -> None:
    """Unity-gain TL431 regulates near 2.495 V with dynamic impedance ~0.22 Ω."""
    cfg = ShuntVrefConfig()
    iv = simulate_shunt_iv(cfg)
    assert iv["source"] == "python"
    assert iv["vka_at_10ma_v"] == pytest.approx(2.495 + 0.010 * 0.22, abs=0.002)
    assert iv["z_ka_dc_ohm"] == pytest.approx(0.22, rel=0.02)

    # Below knee (V_KA = 1.0 V): cathode current equals off-state leakage I_OFF_A
    assert shunt_ik_dc(cfg, 1.0) == pytest.approx(cfg.i_off_a, rel=1e-3)
    assert shunt_ik_dc(cfg, 0.0) == pytest.approx(0.0, abs=1e-12)

    # At knee current I_K = I_K_MIN_A: V_KA is near V_REF_V and below V_KA(10 mA)
    assert iv["vka_knee_v"] < iv["vka_at_10ma_v"]
    assert abs(iv["vka_knee_v"] - cfg.v_ref_v) < 0.015


def test_shunt_divider_5v_iref_and_vratio_shift() -> None:
    """R1=R2=10 kΩ yields ~5 V with exact +I_REF*R1 and V_RATIO*(V_KA - V_KA_NOM) shifts."""
    base = ShuntVrefConfig(
        v_ref_v=2.495,
        v_ratio_v_per_v=0.0,
        i_ref_a=0.0,
        r1_ohm=10.0e3,
        r2_ohm=10.0e3,
    )
    with_iref = ShuntVrefConfig(
        v_ref_v=2.495,
        v_ratio_v_per_v=0.0,
        i_ref_a=2.0e-6,
        r1_ohm=10.0e3,
        r2_ohm=10.0e3,
    )
    with_vratio = ShuntVrefConfig(
        v_ref_v=2.495,
        v_ratio_v_per_v=-1.4e-3,
        v_ka_nom_v=2.495,
        i_ref_a=2.0e-6,
        r1_ohm=10.0e3,
        r2_ohm=10.0e3,
    )

    v_base = solve_shunt_vka(base, 10.0e-3)
    v_iref = solve_shunt_vka(with_iref, 10.0e-3)
    v_vratio = solve_shunt_vka(with_vratio, 10.0e-3)

    # Ideal 2 * (2.495 + 10m * 0.22) ≈ 4.994 V
    assert v_base == pytest.approx(2.0 * 2.495, abs=0.01)
    # I_REF * R1 = 2 uA * 10 kOhm = +20 mV exact shift
    assert (v_iref - v_base) == pytest.approx(2.0e-6 * 10.0e3, rel=0.01)
    # Negative V_RATIO (-1.4 mV/V over +2.5 V) pulls V_ref down by ~3.5 mV -> V_KA down ~7 mV
    expected_vratio_shift = 2.0 * (-1.4e-3) * (v_vratio - 2.495)
    assert (v_vratio - v_iref) == pytest.approx(expected_vratio_shift, rel=0.02)

    # Dynamic impedance doubles to (1 + R1/R2) * Z_KA_OHM ≈ 0.44 Ω
    iv_div = simulate_shunt_iv(with_vratio)
    assert iv_div["z_ka_dc_ohm"] == pytest.approx(2.0 * 0.22, rel=0.02)

    # Noise density doubles with divider gain (1 + R1/R2) = 2x
    f = np.array([1.0e6], dtype=np.float64)
    en_unity = shunt_noise_density(ShuntVrefConfig(v_ratio_v_per_v=0.0), f)[0]
    en_div = shunt_noise_density(with_iref, f)[0]
    assert en_div / en_unity == pytest.approx(2.0, rel=0.01)


def test_shunt_fixed_2pin_mode_ignores_divider_and_iref() -> None:
    """In SHUNT_FIXED_MODE=True (LM4040), V_sense=V_KA and I_REF/divider have no effect."""
    cfg_plain = ShuntVrefConfig(v_ref_v=2.500, shunt_fixed_mode=True, i_ref_a=0.0)
    cfg_extra = ShuntVrefConfig(
        v_ref_v=2.500,
        shunt_fixed_mode=True,
        i_ref_a=50.0e-6,
        r1_ohm=10.0e3,
        r2_ohm=10.0e3,
    )
    assert not cfg_extra.has_divider
    assert solve_shunt_vka(cfg_plain, 10.0e-3) == pytest.approx(
        solve_shunt_vka(cfg_extra, 10.0e-3), rel=1e-12
    )
    assert shunt_vref_eff(cfg_plain, 5.0) == pytest.approx(
        2.500 + cfg_plain.v_ratio_v_per_v * (5.0 - cfg_plain.v_ka_nom_v), rel=1e-12
    )


def test_shunt_zout_inductive_rise_and_plots(
    tmp_path: Path,
    tl431_unity_cfg: ShuntVrefConfig,
) -> None:
    """AC impedance rises above Z_KA_ZERO_HZ and clamps near Z_KA_POLE_HZ; all 4 SVGs write."""
    zout = simulate_shunt_zout(tl431_unity_cfg)
    assert zout["z_ka_100hz_ohm"] == pytest.approx(0.22, rel=0.02)
    assert zout["z_ka_1mhz_ohm"] > 3.0 * zout["z_ka_100hz_ohm"]

    # Flat impedance when Z_KA_ZERO_HZ == 0
    flat_cfg = ShuntVrefConfig(z_ka_zero_hz=0.0)
    z_flat = np.abs(shunt_z_ka_transfer(flat_cfg, np.array([100.0, 1.0e6])))
    assert z_flat[0] == pytest.approx(z_flat[1], rel=1e-6)

    iv = simulate_shunt_iv(tl431_unity_cfg)
    temp = simulate_shunt_temp(tl431_unity_cfg)
    noi = simulate_shunt_noise(tl431_unity_cfg)
    for svg in (
        plot_shunt_iv(iv, tmp_path / "shunt_iv.svg"),
        plot_shunt_temp(temp, tmp_path / "shunt_temp.svg"),
        plot_shunt_zout(zout, tmp_path / "shunt_zout.svg"),
        plot_shunt_noise(noi, tmp_path / "shunt_noise.svg"),
    ):
        assert svg.is_file() and svg.stat().st_size > 100


def test_run_shunt_iv_cli_smoke(tmp_path: Path) -> None:
    """CLI scripts/run_shunt_iv.py writes CSV, SVG, report, and vref_metrics.json."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_shunt_iv.py"
    out_dir = tmp_path / "cli_out"
    cmd = [
        sys.executable,
        str(script),
        "--simulator",
        "python",
        "--r1-ohm",
        "10000",
        "--r2-ohm",
        "10000",
        "--output-dir",
        str(out_dir),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert (out_dir / "shunt_iv.csv").is_file()
    assert (out_dir / "shunt_iv.svg").is_file()
    assert (out_dir / "SHUNT_IV_REPORT.md").is_file()
    metrics = json.loads((out_dir / "vref_metrics.json").read_text(encoding="utf-8"))
    assert "shunt_iv" in metrics
    assert metrics["shunt_iv"]["vka_at_10ma_v"] == pytest.approx(5.007, abs=0.02)
    assert metrics["shunt_iv"]["z_ka_dc_ohm"] == pytest.approx(0.44, rel=0.03)


# ---------------------------------------------------------------------------
# 3-Engine Zero-Replay Parity Tests (Python vs ngspice vs Cadence Spectre)
# ---------------------------------------------------------------------------


def _assert_bench_parity(
    cfg: ShuntVrefConfig,
    tmp_path: Path,
    *,
    run_ngspice: bool,
    run_spectre: bool,
) -> None:
    """Run all 4 shunt benches across available engines and verify <= 2% parity vs Python."""
    py_iv = simulate_shunt_iv(cfg)
    py_temp = simulate_shunt_temp(cfg)
    py_zout = simulate_shunt_zout(cfg)
    py_noi = simulate_shunt_noise(cfg)

    if run_ngspice:
        ng_dir = tmp_path / "ngspice"
        ng_iv = simulate_shunt_iv_ngspice(cfg, ng_dir)
        assert ng_iv["source"] == "ngspice"
        assert (ng_dir / "logs" / "ngspice" / "shunt_iv.wrdata").is_file()
        assert ng_iv["vka_at_10ma_v"] == pytest.approx(py_iv["vka_at_10ma_v"], rel=0.02)
        assert ng_iv["vka_knee_v"] == pytest.approx(py_iv["vka_knee_v"], rel=0.02)
        assert ng_iv["z_ka_dc_ohm"] == pytest.approx(py_iv["z_ka_dc_ohm"], rel=0.02)

        ng_temp = simulate_shunt_temp_ngspice(cfg, ng_dir)
        assert ng_temp["source"] == "ngspice"
        assert (ng_dir / "logs" / "ngspice" / "shunt_temp.wrdata").is_file()
        assert ng_temp["vka_at_t0_v"] == pytest.approx(py_temp["vka_at_t0_v"], rel=0.02)
        assert ng_temp["tc_box_ppm_per_c"] == pytest.approx(py_temp["tc_box_ppm_per_c"], rel=0.02)

        ng_zout = simulate_shunt_zout_ngspice(cfg, ng_dir)
        assert ng_zout["source"] == "ngspice"
        assert (ng_dir / "logs" / "ngspice" / "shunt_zout.wrdata").is_file()
        assert ng_zout["z_ka_100hz_ohm"] == pytest.approx(py_zout["z_ka_100hz_ohm"], rel=0.02)
        assert ng_zout["z_ka_1mhz_ohm"] == pytest.approx(py_zout["z_ka_1mhz_ohm"], rel=0.02)

        ng_noi = simulate_shunt_noise_ngspice(cfg, ng_dir)
        assert ng_noi["source"] == "ngspice"
        assert (ng_dir / "logs" / "ngspice" / "shunt_noise.wrdata").is_file()
        assert ng_noi["en_white_v_per_sqrt_hz"] == pytest.approx(
            py_noi["en_white_v_per_sqrt_hz"], rel=0.02
        )
        assert ng_noi["flicker_corner_hz"] == pytest.approx(py_noi["flicker_corner_hz"], rel=0.02)
        assert ng_noi["integrated_noise_v"] == pytest.approx(py_noi["integrated_noise_v"], rel=0.02)

    if run_spectre:
        sp_dir = tmp_path / "spectre"
        sp_logs = sp_dir / "logs" / "spectre"

        sp_iv = simulate_shunt_iv_spectre(cfg, sp_dir)
        assert sp_iv["source"] == "spectre"
        assert (sp_logs / "shunt_iv.raw" / "dc1.dc").is_file()
        assert sp_iv["vka_at_10ma_v"] == pytest.approx(py_iv["vka_at_10ma_v"], rel=0.02)
        assert sp_iv["vka_knee_v"] == pytest.approx(py_iv["vka_knee_v"], rel=0.02)
        assert sp_iv["z_ka_dc_ohm"] == pytest.approx(py_iv["z_ka_dc_ohm"], rel=0.02)

        sp_temp = simulate_shunt_temp_spectre(cfg, sp_dir)
        assert sp_temp["source"] == "spectre"
        assert (sp_logs / "shunt_temp.raw" / "dc1.dc").is_file()
        assert sp_temp["vka_at_t0_v"] == pytest.approx(py_temp["vka_at_t0_v"], rel=0.02)
        assert sp_temp["tc_box_ppm_per_c"] == pytest.approx(py_temp["tc_box_ppm_per_c"], rel=0.02)

        sp_zout = simulate_shunt_zout_spectre(cfg, sp_dir)
        assert sp_zout["source"] == "spectre"
        assert (sp_logs / "shunt_zout.raw" / "ac1.ac").is_file()
        assert sp_zout["z_ka_100hz_ohm"] == pytest.approx(py_zout["z_ka_100hz_ohm"], rel=0.02)
        assert sp_zout["z_ka_1mhz_ohm"] == pytest.approx(py_zout["z_ka_1mhz_ohm"], rel=0.02)

        sp_noi = simulate_shunt_noise_spectre(cfg, sp_dir)
        assert sp_noi["source"] == "spectre"
        assert (sp_logs / "shunt_noise.raw" / "noise1.noise").is_file()
        assert sp_noi["en_white_v_per_sqrt_hz"] == pytest.approx(
            py_noi["en_white_v_per_sqrt_hz"], rel=0.02
        )
        assert sp_noi["flicker_corner_hz"] == pytest.approx(py_noi["flicker_corner_hz"], rel=0.02)
        assert sp_noi["integrated_noise_v"] == pytest.approx(py_noi["integrated_noise_v"], rel=0.02)

        # Zero *ahdlSimDB* leftovers
        assert list(sp_dir.rglob("*ahdlSimDB*")) == []


@pytest.mark.skipif(
    not (_has_ngspice() or _has_spectre()),
    reason="Neither ngspice nor Cadence Spectre is available",
)
def test_shunt_3engine_parity_tl431_unity_2p5v(
    tl431_unity_cfg: ShuntVrefConfig,
    tmp_path: Path,
) -> None:
    """3-engine parity (<= 2%) for TL431 unity-gain (2.5 V) across all 4 benches."""
    _assert_bench_parity(
        tl431_unity_cfg,
        tmp_path,
        run_ngspice=_has_ngspice(),
        run_spectre=_has_spectre(),
    )


@pytest.mark.skipif(
    not (_has_ngspice() or _has_spectre()),
    reason="Neither ngspice nor Cadence Spectre is available",
)
def test_shunt_3engine_parity_tl431_divider_5v(
    tl431_divider_5v_cfg: ShuntVrefConfig,
    tmp_path: Path,
) -> None:
    """3-engine parity (<= 2%) for TL431 5.0 V divider (R1=R2=10 kΩ) across all 4 benches."""
    _assert_bench_parity(
        tl431_divider_5v_cfg,
        tmp_path,
        run_ngspice=_has_ngspice(),
        run_spectre=_has_spectre(),
    )


@pytest.mark.skipif(
    not (_has_ngspice() or _has_spectre()),
    reason="Neither ngspice nor Cadence Spectre is available",
)
def test_shunt_3engine_parity_lm4040_fixed_2pin(
    lm4040_fixed_cfg: ShuntVrefConfig,
    tmp_path: Path,
) -> None:
    """3-engine parity (<= 2%) for LM4040 2-pin fixed shunt across all 4 benches."""
    _assert_bench_parity(
        lm4040_fixed_cfg,
        tmp_path,
        run_ngspice=_has_ngspice(),
        run_spectre=_has_spectre(),
    )


@pytest.mark.skipif(
    not (_has_ngspice() and _has_spectre()),
    reason="Both ngspice and Cadence Spectre are required",
)
def test_shunt_r1_unity_low_ik_iref_kcl_and_disabled_noise(tmp_path: Path) -> None:
    """R1 #1 & #17: unity-gain shorted REF bias current at 8 uA (< 0.01%) and native zero noise."""
    from vref_model.shunt import ShuntSweepConfig

    # R1 #1: TL431 unity-gain at low I_K = 8 uA with I_REF = 2 uA, V_KNEE = 0.28 V
    cfg_low_ik = ShuntVrefConfig(
        v_ref_v=2.495,
        shunt_fixed_mode=False,
        i_ref_a=2.0e-6,
        i_k_min_a=0.4e-3,
        i_off_a=0.1e-6,
        z_ka_ohm=0.22,
        v_knee_v=0.28,
        r1_ohm=0.0,
        r2_ohm=0.0,
        enable_noise=False,
        sweep=ShuntSweepConfig(
            ik_start_scale=0.01,
            ik_points=41,
            ik_bias_a=8.0e-6,
        ),
    )

    py_vka_8ua = solve_shunt_vka(cfg_low_ik, 8.0e-6)
    ng_iv = simulate_shunt_iv_ngspice(cfg_low_ik, tmp_path / "ng_low")
    sp_iv = simulate_shunt_iv_spectre(cfg_low_ik, tmp_path / "sp_low")

    # Compare at exact simulated I_K grid points (zero interpolation curvature error)
    py_ng_grid = np.array([solve_shunt_vka(cfg_low_ik, float(ik)) for ik in ng_iv["ik_a"]])
    py_sp_grid = np.array([solve_shunt_vka(cfg_low_ik, float(ik)) for ik in sp_iv["ik_a"]])
    assert np.max(np.abs(ng_iv["vka_v"] - py_ng_grid) / py_ng_grid) < 1.0e-4
    assert np.max(np.abs(sp_iv["vka_v"] - py_sp_grid) / py_sp_grid) < 1.0e-4

    # Direct exact DC operating point at I_K = 8 uA via temp sweep at T0
    ng_t = simulate_shunt_temp_ngspice(cfg_low_ik, tmp_path / "ng_low")
    sp_t = simulate_shunt_temp_spectre(cfg_low_ik, tmp_path / "sp_low")
    assert ng_t["vka_at_t0_v"] == pytest.approx(py_vka_8ua, rel=1.0e-4)
    assert sp_t["vka_at_t0_v"] == pytest.approx(py_vka_8ua, rel=1.0e-4)

    # Also verify small-signal Z_KA at 8 uA includes g_ref conductance
    py_z = simulate_shunt_zout(cfg_low_ik)
    ng_z = simulate_shunt_zout_ngspice(cfg_low_ik, tmp_path / "ng_low")
    sp_z = simulate_shunt_zout_spectre(cfg_low_ik, tmp_path / "sp_low")
    assert ng_z["z_ka_100hz_ohm"] == pytest.approx(py_z["z_ka_100hz_ohm"], rel=1.0e-3)
    assert sp_z["z_ka_100hz_ohm"] == pytest.approx(py_z["z_ka_100hz_ohm"], rel=1.0e-3)

    # R1 #17: disabled noise returns native simulator <= 1e-18 without Python masking
    ng_noi = simulate_shunt_noise_ngspice(cfg_low_ik, tmp_path / "ng_low")
    sp_noi = simulate_shunt_noise_spectre(cfg_low_ik, tmp_path / "sp_low")
    assert float(np.max(ng_noi["en_v_per_sqrt_hz"])) <= 1.0e-18
    assert float(np.max(sp_noi["en_v_per_sqrt_hz"])) <= 1.0e-18
    assert list(tmp_path.rglob("*ahdlSimDB*")) == []
