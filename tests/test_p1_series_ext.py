"""P1.1 verification tests: Series 4-pin enhancements, 7-pin ext VA, and 3 new 3-engine benches."""

from __future__ import annotations

import ast
import inspect
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vref_model import ngspice_engine, spectre_engine
from vref_model.config import BenchSweepConfig, RailMode, VrefConfig, VrefNoiseConfig
from vref_model.core import dc_iq, dc_temp_out, dc_vout, drift_delta_v
from vref_model.dropout import simulate_dropout
from vref_model.io import extract_psf_real_trace, read_ngspice_wrdata_real
from vref_model.iq_shdn import simulate_iq_shdn
from vref_model.load_step import simulate_load_step
from vref_model.ngspice_engine import (
    NgspiceNotFoundError,
    find_ngspice_executable,
    render_vref_dc_netlist,
    run_ngspice_netlist,
    simulate_dropout_ngspice,
    simulate_iq_shdn_ngspice,
    simulate_load_step_ngspice,
    simulate_zout_ngspice,
)
from vref_model.noise import simulate_noise
from vref_model.spectre_engine import (
    SpectreNotFoundError,
    _instance_param_block,
    _instance_param_block_ext,
    find_spectre_executable,
    run_spectre_deck,
    simulate_dropout_spectre,
    simulate_iq_shdn_spectre,
    simulate_load_step_spectre,
    simulate_zout_spectre,
    veriloga_ext_source_path,
    veriloga_source_path,
)
from vref_model.zout import simulate_zout

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

_ALL_PYTHON_SIM_FUNCS = frozenset(
    {
        "simulate_temp_sweep",
        "simulate_line_reg",
        "simulate_load_reg",
        "simulate_dropout",
        "simulate_psrr",
        "simulate_noise",
        "simulate_startup",
        "simulate_zout",
        "simulate_load_step",
        "simulate_iq_shdn",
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


@pytest.mark.parametrize("engine_mod", [ngspice_engine, spectre_engine])
def test_zero_python_replay_all_10_benches_static(engine_mod) -> None:
    """Neither ngspice_engine nor spectre_engine imports or calls any Python simulate_* bench."""
    tree = ast.parse(inspect.getsource(engine_mod))
    imported: set[str] = set()
    called: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                called.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                called.add(node.func.attr)
    assert imported.isdisjoint(_ALL_PYTHON_SIM_FUNCS)
    assert called.isdisjoint(_ALL_PYTHON_SIM_FUNCS)


def test_backward_compat_default_vref_and_bridge_schema() -> None:
    """Default VrefConfig and bgr-model bridge_vref.py payload preserve exact v0.5.0 behavior."""
    cfg = VrefConfig()
    assert cfg.load_reg_sink_v_per_a == -1.0
    assert cfg.isc_src_a == 0.0
    assert cfg.isc_sink_a == 0.0
    assert cfg.v_dropout_smooth_v == 0.0
    assert cfg.enable_dynamic_en is False
    assert cfg.thermal_hyst_ppm == 0.0
    assert cfg.ltd_ppm_per_sqrt_khr == 0.0
    assert cfg.z_out_zero_hz == 0.0
    assert drift_delta_v(cfg) == 0.0

    # Exact v0.5.0 symmetric load reg and hard dropout
    v_nom = cfg.v_nom_v * (1.0 + cfg.offset_frac)
    assert dc_vout(cfg, iload_a=2.0e-3) == pytest.approx(v_nom - 0.5 * 2.0e-3, rel=1e-12)
    assert dc_vout(cfg, iload_a=-2.0e-3) == pytest.approx(v_nom + 0.5 * 2.0e-3, rel=1e-12)
    assert dc_vout(cfg, vdd_v=1.2) == pytest.approx(1.2 - cfg.v_headroom_v, rel=1e-12)

    # Exact v0.5.0 bgr-model/bridge_vref.py construction schema (no P1 fields passed)
    bridge_payload = {
        "v_nom_v": 1.215,
        "vdd_nom_v": 1.8,
        "vss_v": 0.0,
        "t0_c": 25.0,
        "offset_frac": 0.0,
        "tc1_ppm_per_c": 5.0,
        "tc2_v_per_c2": -1.0e-7,
        "tc_poly_v": (1.0e-10, -2.0e-13),
        "line_reg_v_per_v": 1.0e-4,
        "line_reg2_v_per_v2": 0.0,
        "line_reg_poly_v": (),
        "load_reg_v_per_a": 0.5,
        "load_reg2_v_per_a2": 0.0,
        "load_reg_poly_v": (),
        "psrr_dc_db": 80.0,
        "line_pole_hz": 100.0,
        "psrr_zero_hz": 0.0,
        "psrr_order": 1,
        "iq_a": 50.0e-6,
        "iq_tc_a_per_c": 100.0e-9,
        "r_out_ohm": 0.5,
        "load_pole_hz": 1.0e6,
        "vdd_min_v": 1.5,
        "v_headroom_v": 0.3,
        "tau_start_s": 50.0e-6,
        "v_init_v": 0.0,
    }
    bridged = VrefConfig(
        **bridge_payload,
        rail_mode=RailMode.SINGLE,
        rail_mismatch_frac=0.0,
        sweep=BenchSweepConfig(),
        noise=VrefNoiseConfig(),
    )
    assert dc_vout(bridged) == pytest.approx(1.215, rel=1e-12)
    assert dc_iq(bridged) == pytest.approx(50.0e-6, rel=1e-12)

    # Live bgr-model bridge_vref.py check when sibling repo is present
    bgr_src = Path("/projects/linminwei/bgr-model/src")
    if bgr_src.is_dir():
        if str(bgr_src) not in sys.path:
            sys.path.insert(0, str(bgr_src))
        from bgr_model.bridge_vref import to_vref_config
        from bgr_model.config import get_preset

        live_cfg = to_vref_config(get_preset("kuijk"), vref_model_src=ROOT / "src")
        assert isinstance(live_cfg, VrefConfig)
        assert dc_vout(live_cfg) == pytest.approx(live_cfg.v_nom_v, rel=1e-6)


def test_series_enhancements_python_physics() -> None:
    """Verify asymmetric load reg, ISC clamping, smooth dropout, drift, and IQ(Vdd,T,EN)."""
    # 1. Asymmetric source/sink load regulation
    cfg_asym = VrefConfig(
        v_nom_v=2.5,
        vdd_nom_v=5.0,
        offset_frac=0.0,
        load_reg_v_per_a=0.5,
        load_reg_sink_v_per_a=2.5,
    )
    dv_src = cfg_asym.v_nom_v - dc_vout(cfg_asym, iload_a=5.0e-3)
    dv_sink = dc_vout(cfg_asym, iload_a=-5.0e-3) - cfg_asym.v_nom_v
    assert dv_src == pytest.approx(0.5 * 5.0e-3, rel=1e-4)
    assert dv_sink == pytest.approx(2.5 * 5.0e-3, rel=1e-4)

    # 2. Smooth short-circuit current limits (source + sink)
    cfg_isc = VrefConfig(
        v_nom_v=2.5,
        vdd_nom_v=5.0,
        offset_frac=0.0,
        load_reg_v_per_a=0.5,
        isc_src_a=15.0e-3,
        isc_sink_a=10.0e-3,
    )
    # Normal region untouched
    assert dc_vout(cfg_isc, iload_a=5.0e-3) == pytest.approx(2.5 - 0.5 * 5.0e-3, rel=1e-6)
    # Source overload collapses smoothly and clamps >= 0
    v_over_src = dc_vout(cfg_isc, iload_a=17.0e-3)
    assert 0.0 < v_over_src < 2.0
    assert dc_vout(cfg_isc, iload_a=30.0e-3) == pytest.approx(0.0, abs=1e-12)
    # Sink overload rises smoothly and caps <= Vdd
    v_over_sink = dc_vout(cfg_isc, iload_a=-12.0e-3)
    assert 3.0 < v_over_sink < 5.0
    assert dc_vout(cfg_isc, iload_a=-30.0e-3) == pytest.approx(5.0, abs=1e-12)

    # 3. C-infinity smooth dropout
    cfg_do = VrefConfig(
        v_nom_v=2.5,
        vdd_nom_v=5.0,
        vdd_min_v=2.8,
        v_headroom_v=0.3,
        v_dropout_smooth_v=0.05,
        offset_frac=0.0,
        line_reg_v_per_v=0.0,
    )
    # At knee Vdd = 2.8 (v_dc == v_ceil == 2.5), softmin = 2.5 - 0.05 * ln(2)
    assert dc_vout(cfg_do, vdd_v=2.8) == pytest.approx(
        2.5 - 0.05 * math.log(2.0), rel=1e-5
    )
    # Far above knee, essentially 2.5 V
    assert dc_vout(cfg_do, vdd_v=5.0) == pytest.approx(2.5, rel=1e-9)

    # 4. Thermal hysteresis + LTD
    cfg_drift = VrefConfig(
        v_nom_v=2.5,
        offset_frac=0.0,
        thermal_hyst_ppm=40.0,
        thermal_hyst_dir=-1.0,
        ltd_ppm_per_sqrt_khr=30.0,
        operating_hours=4000.0,
    )
    # (-40 + 30*sqrt(4)) ppm = +20 ppm -> +50 uV
    assert drift_delta_v(cfg_drift) == pytest.approx(20.0e-6 * 2.5, rel=1e-12)
    assert dc_vout(cfg_drift) == pytest.approx(2.5 + 50.0e-6, rel=1e-12)

    # 5. IQ(Vdd, T) + IQ_SHDN_A
    cfg_iq = VrefConfig(
        vdd_nom_v=5.0,
        iq_a=1.0e-3,
        iq_tc_a_per_c=2.0e-6,
        iq_vdd_a_per_v=50.0e-6,
        iq_shdn_a=1.5e-6,
    )
    assert dc_iq(cfg_iq, vdd_v=6.0, temp_c=75.0, enabled=True) == pytest.approx(
        1.0e-3 + 2.0e-6 * 50.0 + 50.0e-6 * 1.0, rel=1e-12
    )
    assert dc_iq(cfg_iq, enabled=False) == pytest.approx(1.5e-6, rel=1e-12)


@pytest.mark.parametrize(
    ("script", "stem", "report_name"),
    [
        ("run_zout.py", "zout", "ZOUT_REPORT.md"),
        ("run_load_step.py", "load_step", "LOAD_STEP_REPORT.md"),
        ("run_iq_shdn.py", "iq_shdn", "IQ_SHDN_REPORT.md"),
    ],
)
def test_new_bench_scripts_python(
    tmp_path: Path,
    script: str,
    stem: str,
    report_name: str,
) -> None:
    """All 3 new bench CLI scripts execute cleanly with --simulator python."""
    out = tmp_path / stem
    cmd = [
        sys.executable,
        str(SCRIPTS / script),
        "--simulator",
        "python",
        "--output-dir",
        str(out),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
    assert (out / f"{stem}.csv").is_file()
    assert (out / f"{stem}.svg").is_file()
    assert (out / report_name).is_file()
    assert (out / "vref_metrics.json").is_file()


@pytest.fixture
def p1_rich_cfg() -> VrefConfig:
    """Rich P1 configuration exercising inductive Z_out, smooth dropout, drift, and IQ/EN."""
    return VrefConfig(
        v_nom_v=2.5,
        vdd_nom_v=5.0,
        vdd_min_v=2.9,
        v_headroom_v=0.4,
        v_dropout_smooth_v=0.05,
        offset_frac=0.001,
        load_reg_v_per_a=0.5,
        r_out_ohm=0.5,
        load_pole_hz=200.0e3,
        z_out_zero_hz=2.0e3,
        iq_a=1.0e-3,
        iq_tc_a_per_c=2.5e-6,
        iq_vdd_a_per_v=60.0e-6,
        iq_shdn_a=2.0e-6,
        tau_start_s=50.0e-6,
        tau_shdn_s=20.0e-6,
        v_en_th_v=0.5,
        thermal_hyst_ppm=50.0,
        thermal_hyst_dir=1.0,
        ltd_ppm_per_sqrt_khr=25.0,
        operating_hours=4000.0,
        sweep=BenchSweepConfig(
            c_load_f=1.0e-6,
            r_esr_ohm=0.2,
            load_step_i_a=5.0e-3,
            load_step_c_load_f=1.0e-6,
            load_step_r_esr_ohm=0.2,
        ),
    )


@pytest.mark.skipif(not _has_ngspice(), reason="ngspice not available")
def test_p1_benches_and_features_ngspice_parity(
    p1_rich_cfg: VrefConfig,
    tmp_path: Path,
) -> None:
    """Verify <= 2% parity between Python and ngspice for zout, load_step, iq_shdn, and DC."""
    # 1. zout with inductive zero + external C_LOAD + R_ESR
    py_z = simulate_zout(p1_rich_cfg)
    ng_z = simulate_zout_ngspice(p1_rich_cfg, tmp_path)
    assert ng_z["source"] == "ngspice"
    assert py_z["zout_peak_ohm"] > py_z["zout_dc_ohm"] * 5.0
    assert ng_z["zout_dc_ohm"] == pytest.approx(py_z["zout_dc_ohm"], rel=0.02)
    assert ng_z["zout_peak_ohm"] == pytest.approx(py_z["zout_peak_ohm"], rel=0.02)
    assert ng_z["f_peak_hz"] == pytest.approx(py_z["f_peak_hz"], rel=0.02)

    # 2. load_step with inductive Z_out + C_LOAD + R_ESR
    py_ls = simulate_load_step(p1_rich_cfg)
    ng_ls = simulate_load_step_ngspice(p1_rich_cfg, tmp_path)
    assert ng_ls["source"] == "ngspice"
    assert py_ls["undershoot_v"] > 1.0e-3
    assert py_ls["overshoot_v"] > 1.0e-3
    assert py_ls["t_recover_s"] > 1.0e-6
    assert ng_ls["undershoot_v"] == pytest.approx(py_ls["undershoot_v"], rel=0.02)
    assert ng_ls["overshoot_v"] == pytest.approx(py_ls["overshoot_v"], rel=0.02)
    assert ng_ls["t_recover_s"] == pytest.approx(py_ls["t_recover_s"], rel=0.02)

    # 3. iq_shdn (IQ(T), IQ(Vdd), dynamic EN toggle)
    py_iq = simulate_iq_shdn(p1_rich_cfg)
    ng_iq = simulate_iq_shdn_ngspice(p1_rich_cfg, tmp_path)
    assert ng_iq["source"] == "ngspice"
    assert ng_iq["iq_nom_a"] == pytest.approx(py_iq["iq_nom_a"], rel=0.02)
    assert ng_iq["iq_shdn_a"] == pytest.approx(py_iq["iq_shdn_a"], rel=0.02)
    assert ng_iq["t_on_s"] == pytest.approx(py_iq["t_on_s"], rel=0.02)
    assert ng_iq["t_off_s"] == pytest.approx(py_iq["t_off_s"], rel=0.02)
    assert np.allclose(ng_iq["iq_vs_temp_a"], py_iq["iq_vs_temp_a"], rtol=0.02)
    assert np.allclose(ng_iq["iq_vs_vdd_a"], py_iq["iq_vs_vdd_a"], rtol=0.02)

    # 4. Smooth dropout + drift parity in ngspice
    py_do = simulate_dropout(p1_rich_cfg)
    ng_do = simulate_dropout_ngspice(p1_rich_cfg, tmp_path)
    assert np.allclose(ng_do["vout_v"], py_do["vout_v"], rtol=0.02, atol=1e-4)

    # 5. Asymmetric load reg + ISC clamping in ngspice bipolar sweep (-20 mA .. +25 mA)
    cfg_clamp = VrefConfig(
        v_nom_v=2.5,
        vdd_nom_v=5.0,
        offset_frac=0.0,
        load_reg_v_per_a=0.5,
        load_reg_sink_v_per_a=2.0,
        isc_src_a=15.0e-3,
        isc_sink_a=10.0e-3,
    )
    net = render_vref_dc_netlist(cfg_clamp, sweep_kind="load", wrdata_name="bipolar.wrdata")
    net = net.replace(
        "dc Iload 0 0.01",
        "dc Iload -0.02 0.025",
    )
    # Use explicit clean sweep command
    lines = [
        "  dc Iload -0.02 0.025 0.001" if line.strip().startswith("dc Iload") else line
        for line in net.splitlines()
    ]
    wr_path, _ = run_ngspice_netlist(
        "\n".join(lines) + "\n",
        work_dir=tmp_path / "logs" / "ngspice",
        stem="bipolar_isc",
        wrdata_name="bipolar.wrdata",
    )
    i_ng, v_ng = read_ngspice_wrdata_real(wr_path)
    v_py = np.array([dc_vout(cfg_clamp, iload_a=float(i)) for i in i_ng], dtype=np.float64)
    assert np.max(np.abs(v_ng - v_py)) < 1.0e-4


@pytest.mark.skipif(not _has_spectre(), reason="Cadence Spectre not available")
def test_p1_benches_and_features_spectre_parity(
    p1_rich_cfg: VrefConfig,
    tmp_path: Path,
) -> None:
    """Verify <= 2% parity between Python and Spectre for zout, load_step, iq_shdn, and DC."""
    sp_dir = tmp_path / "logs" / "spectre"

    # 1. zout with inductive zero + external C_LOAD + R_ESR
    py_z = simulate_zout(p1_rich_cfg)
    sp_z = simulate_zout_spectre(p1_rich_cfg, tmp_path)
    assert sp_z["source"] == "spectre"
    assert sp_z["zout_dc_ohm"] == pytest.approx(py_z["zout_dc_ohm"], rel=0.02)
    assert sp_z["zout_peak_ohm"] == pytest.approx(py_z["zout_peak_ohm"], rel=0.02)
    assert sp_z["f_peak_hz"] == pytest.approx(py_z["f_peak_hz"], rel=0.02)

    # 2. load_step with inductive Z_out + C_LOAD + R_ESR
    py_ls = simulate_load_step(p1_rich_cfg)
    sp_ls = simulate_load_step_spectre(p1_rich_cfg, tmp_path)
    assert sp_ls["source"] == "spectre"
    assert sp_ls["undershoot_v"] == pytest.approx(py_ls["undershoot_v"], rel=0.02)
    assert sp_ls["overshoot_v"] == pytest.approx(py_ls["overshoot_v"], rel=0.02)
    assert sp_ls["t_recover_s"] == pytest.approx(py_ls["t_recover_s"], rel=0.02)

    # 3. iq_shdn (IQ(T), IQ(Vdd), dynamic EN toggle)
    py_iq = simulate_iq_shdn(p1_rich_cfg)
    sp_iq = simulate_iq_shdn_spectre(p1_rich_cfg, tmp_path)
    assert sp_iq["source"] == "spectre"
    assert sp_iq["iq_nom_a"] == pytest.approx(py_iq["iq_nom_a"], rel=0.02)
    assert sp_iq["iq_shdn_a"] == pytest.approx(py_iq["iq_shdn_a"], rel=0.02)
    assert sp_iq["t_on_s"] == pytest.approx(py_iq["t_on_s"], rel=0.02)
    assert sp_iq["t_off_s"] == pytest.approx(py_iq["t_off_s"], rel=0.02)
    py_iq_t_interp = np.interp(sp_iq["temp_c"], py_iq["temp_c"], py_iq["iq_vs_temp_a"])
    py_iq_v_interp = np.interp(sp_iq["vdd_v"], py_iq["vdd_v"], py_iq["iq_vs_vdd_a"])
    assert np.allclose(sp_iq["iq_vs_temp_a"], py_iq_t_interp, rtol=0.02)
    assert np.allclose(sp_iq["iq_vs_vdd_a"], py_iq_v_interp, rtol=0.02)

    # 4. Smooth dropout + drift parity in Spectre
    py_do = simulate_dropout(p1_rich_cfg)
    sp_do = simulate_dropout_spectre(p1_rich_cfg, tmp_path)
    py_do_interp = np.interp(sp_do["vdd_v"], py_do["vdd_v"], py_do["vout_v"])
    assert np.allclose(sp_do["vout_v"], py_do_interp, rtol=0.02, atol=1e-4)

    # 5. Asymmetric load reg + ISC clamping in Spectre bipolar sweep
    cfg_clamp = VrefConfig(
        v_nom_v=2.5,
        vdd_nom_v=5.0,
        offset_frac=0.0,
        load_reg_v_per_a=0.5,
        load_reg_sink_v_per_a=2.0,
        isc_src_a=15.0e-3,
        isc_sink_a=10.0e-3,
    )
    clamp_deck = (
        "// Bipolar asymmetric load reg + ISC clamping verification\n"
        "simulator lang=spectre\n"
        "global 0\n"
        f'ahdl_include "{veriloga_source_path()}"\n'
        f"opts options temp={cfg_clamp.t0_c} tnom={cfg_clamp.t0_c}\n"
        "parameters iload_sweep=0\n"
        f"Vdd (vdd 0) vsource dc={cfg_clamp.vdd_nom_v}\n"
        f"Ven (en 0) vsource dc={cfg_clamp.vdd_nom_v}\n"
        f"I_vref (vout vdd 0 en) configurable_vref\n{_instance_param_block(cfg_clamp)}\n"
        "Iload (vout 0) isource dc=iload_sweep\n"
        "save vout\n"
        "saveOptions options save=selected\n"
        "dc1 dc param=iload_sweep start=-0.02 stop=0.025 lin=46\n"
    )
    raw_c, _ = run_spectre_deck(clamp_deck, work_dir=sp_dir, stem="bipolar_isc")
    i_sp, v_sp = extract_psf_real_trace(
        raw_c / "dc1.dc", sweep_key="iload_sweep", signal_key="vout"
    )
    v_py = np.array([dc_vout(cfg_clamp, iload_a=float(i)) for i in i_sp], dtype=np.float64)
    assert np.max(np.abs(v_sp - v_py)) < 1.0e-4

    # Zero ahdlSimDB leftovers
    assert list(tmp_path.rglob("*ahdlSimDB*")) == []


@pytest.mark.skipif(not _has_spectre(), reason="Cadence Spectre not available")
def test_spectre_7pin_ext_temp_trim_and_nr_cap(tmp_path: Path) -> None:
    """Native Spectre verification of 7-pin configurable_vref_ext (TEMP, TRIM, and NR + C_NR)."""
    sp_dir = tmp_path / "logs" / "spectre_ext"
    va_ext = veriloga_ext_source_path()

    cfg_ext = VrefConfig(
        v_nom_v=2.5,
        vdd_nom_v=5.0,
        offset_frac=0.0,
        tc1_ppm_per_c=0.0,
        v_temp_t0_v=0.575,
        v_temp_tc_v_per_c=2.64e-3,
        r_temp_ohm=1.0e3,
        r_trim_ohm=100.0e3,
        v_trim_nom_v=1.25,
        trim_sens_v_per_v=0.1,
        trim_max_frac=0.05,
        r_nr_ohm=10.0e3,
        noise=VrefNoiseConfig(
            en_white_v_per_sqrt_hz=20.0e-9,
            en_flicker_1hz_v_per_sqrt_hz=200.0e-9,
            en_flicker_ef=1.0,
            enable_noise=True,
        ),
    )

    # 1. TEMP pin vs temperature + floating TRIM produces 0 V shift
    temp_deck = (
        "// configurable_vref_ext TEMP pin + floating TRIM verification\n"
        "simulator lang=spectre\n"
        "global 0\n"
        f'ahdl_include "{va_ext}"\n'
        f"opts options temp={cfg_ext.t0_c} tnom={cfg_ext.t0_c}\n"
        f"Vdd (vdd 0) vsource dc={cfg_ext.vdd_nom_v}\n"
        f"Ven (en 0) vsource dc={cfg_ext.vdd_nom_v}\n"
        "I_vref (vout vdd 0 en trim temp_out nr) configurable_vref_ext\n"
        f"{_instance_param_block_ext(cfg_ext)}\n"
        "save vout temp_out trim\n"
        "saveOptions options save=selected\n"
        "dc1 dc param=temp start=-40 stop=125 lin=34\n"
    )
    raw_t, _ = run_spectre_deck(temp_deck, work_dir=sp_dir, stem="ext_temp")
    temps, v_temp_sp = extract_psf_real_trace(
        raw_t / "dc1.dc", sweep_key="temp", signal_key="temp_out"
    )
    _, v_out_sp = extract_psf_real_trace(raw_t / "dc1.dc", sweep_key="temp", signal_key="vout")
    _, v_trim_sp = extract_psf_real_trace(raw_t / "dc1.dc", sweep_key="temp", signal_key="trim")
    v_temp_py = np.array([dc_temp_out(cfg_ext, temp_c=float(t)) for t in temps], dtype=np.float64)
    assert np.max(np.abs(v_temp_sp - v_temp_py) / np.abs(v_temp_py)) < 1.0e-3
    assert np.allclose(v_trim_sp, cfg_ext.v_trim_nom_v, rtol=1e-6)
    assert np.allclose(v_out_sp, cfg_ext.v_nom_v, rtol=1e-6)

    # 2. TRIM pin sweep: linear sensitivity + clamp at +/- TRIM_MAX_FRAC * V_NOM_V (+/-0.125 V)
    trim_deck = (
        "// configurable_vref_ext TRIM sensitivity & clamp verification\n"
        "simulator lang=spectre\n"
        "global 0\n"
        f'ahdl_include "{va_ext}"\n'
        f"opts options temp={cfg_ext.t0_c} tnom={cfg_ext.t0_c}\n"
        "parameters vtrim_sw=1.25\n"
        f"Vdd (vdd 0) vsource dc={cfg_ext.vdd_nom_v}\n"
        f"Ven (en 0) vsource dc={cfg_ext.vdd_nom_v}\n"
        "Vtrim (trim 0) vsource dc=vtrim_sw\n"
        "I_vref (vout vdd 0 en trim temp_out nr) configurable_vref_ext\n"
        f"{_instance_param_block_ext(cfg_ext)}\n"
        "save vout\n"
        "saveOptions options save=selected\n"
        "dc1 dc param=vtrim_sw start=-1.0 stop=3.5 lin=46\n"
    )
    raw_tr, _ = run_spectre_deck(trim_deck, work_dir=sp_dir, stem="ext_trim")
    vt_sp, vo_sp = extract_psf_real_trace(
        raw_tr / "dc1.dc", sweep_key="vtrim_sw", signal_key="vout"
    )
    vo_py = np.array([dc_vout(cfg_ext, v_trim_v=float(vt)) for vt in vt_sp], dtype=np.float64)
    assert np.max(np.abs(vo_sp - vo_py) / np.abs(vo_py)) < 1.0e-3
    # Confirm clamping occurred at both ends
    assert vo_sp[0] == pytest.approx(2.5 - 0.125, rel=1e-4)
    assert vo_sp[-1] == pytest.approx(2.5 + 0.125, rel=1e-4)

    # 3. NR pin with external C_NR = 1 uF -> exact RC pole f_nr = 1 / (2*pi*R_NR*C_NR) (< 0.1%)
    c_nr_f = 1.0e-6
    f_nr_hz = 1.0 / (2.0 * math.pi * cfg_ext.r_nr_ohm * c_nr_f)
    nr_deck = (
        "// configurable_vref_ext NR pin external C_NR=1uF noise attenuation verification\n"
        "simulator lang=spectre\n"
        "global 0\n"
        f'ahdl_include "{va_ext}"\n'
        f"opts options temp={cfg_ext.t0_c} tnom={cfg_ext.t0_c}\n"
        f"Vdd (vdd 0) vsource dc={cfg_ext.vdd_nom_v}\n"
        f"Ven (en 0) vsource dc={cfg_ext.vdd_nom_v}\n"
        "I_vref (vout vdd 0 en trim temp_out nr) configurable_vref_ext\n"
        f"{_instance_param_block_ext(cfg_ext)}\n"
        f"Cnr (nr 0) capacitor c={c_nr_f:.12g}\n"
        "noise1 (vout 0) noise start=1 stop=1e5 dec=10\n"
    )
    raw_nr, _ = run_spectre_deck(nr_deck, work_dir=sp_dir, stem="ext_nr_cap")
    f_nr_sp, en_nr_sp = extract_psf_real_trace(
        raw_nr / "noise1.noise", sweep_key="freq", signal_key="out"
    )
    # Analytical noise with physical RC pole f_nr
    py_base_noi = simulate_noise(cfg_ext)
    # Evaluate exact PSD at exact Spectre frequency points
    en_w = cfg_ext.noise.en_white_v_per_sqrt_hz
    en_f = cfg_ext.noise.en_flicker_1hz_v_per_sqrt_hz
    en_raw = np.sqrt(en_w**2 + (en_f**2) / (f_nr_sp ** cfg_ext.noise.en_flicker_ef))
    h_nr = 1.0 / np.sqrt(1.0 + (f_nr_sp / f_nr_hz) ** 2)
    en_expected = en_raw * h_nr
    rel_err = np.max(np.abs(en_nr_sp - en_expected) / en_expected)
    assert rel_err < 1.0e-3, f"NR cap noise pole mismatch: max rel err = {rel_err:.4e}"
    # Confirm significant attenuation well above f_nr (~15.9 Hz)
    assert en_nr_sp[-1] < 1.0e-3 * py_base_noi["en_white_v_per_sqrt_hz"]

    # Zero ahdlSimDB leftovers
    assert list(tmp_path.rglob("*ahdlSimDB*")) == []


@pytest.mark.skipif(
    not (_has_ngspice() and _has_spectre()),
    reason="Both ngspice and Cadence Spectre are required",
)
def test_r1_zout_and_load_step_3engine_edge_cases(tmp_path: Path) -> None:
    """R1 #2, #3, #4, #6: asymmetric+indep R_OUT, lossless C_LOAD NL, and ISC overload clamp."""
    # 1. R1 #2 & #6: asymmetric load reg AND independent r_out_ohm != load_reg_v_per_a
    cfg_asym_indep = VrefConfig(
        v_nom_v=2.5,
        vdd_nom_v=5.0,
        offset_frac=0.0,
        load_reg_v_per_a=0.5,
        load_reg_sink_v_per_a=2.5,
        r_out_ohm=0.8,
        load_pole_hz=200.0e3,
        z_out_zero_hz=2.0e3,
        sweep=BenchSweepConfig(
            c_load_f=1.0e-6,
            r_esr_ohm=0.2,
            load_step_i_a=5.0e-3,
            load_step_c_load_f=1.0e-6,
            load_step_r_esr_ohm=0.2,
        ),
    )
    py_z = simulate_zout(cfg_asym_indep)
    ng_z = simulate_zout_ngspice(cfg_asym_indep, tmp_path / "asym_ng")
    sp_z = simulate_zout_spectre(cfg_asym_indep, tmp_path / "asym_sp")
    # DC impedance at I=0 is r_dc0 = 0.5*(0.5 + 2.5) = 1.5 Ohm (not 0.8 Ohm)
    assert py_z["zout_dc_ohm"] == pytest.approx(1.5, rel=1.0e-3)
    assert ng_z["zout_dc_ohm"] == pytest.approx(py_z["zout_dc_ohm"], rel=5.0e-3)
    assert sp_z["zout_dc_ohm"] == pytest.approx(py_z["zout_dc_ohm"], rel=5.0e-3)
    assert ng_z["zout_peak_ohm"] == pytest.approx(py_z["zout_peak_ohm"], rel=5.0e-3)
    assert sp_z["zout_peak_ohm"] == pytest.approx(py_z["zout_peak_ohm"], rel=5.0e-3)
    assert ng_z["f_peak_hz"] == pytest.approx(py_z["f_peak_hz"], rel=5.0e-3)
    assert sp_z["f_peak_hz"] == pytest.approx(py_z["f_peak_hz"], rel=5.0e-3)

    py_ls = simulate_load_step(cfg_asym_indep)
    ng_ls = simulate_load_step_ngspice(cfg_asym_indep, tmp_path / "asym_ng")
    sp_ls = simulate_load_step_spectre(cfg_asym_indep, tmp_path / "asym_sp")
    assert ng_ls["undershoot_v"] == pytest.approx(py_ls["undershoot_v"], rel=5.0e-3)
    assert sp_ls["undershoot_v"] == pytest.approx(py_ls["undershoot_v"], rel=5.0e-3)
    assert ng_ls["overshoot_v"] == pytest.approx(py_ls["overshoot_v"], rel=5.0e-3)
    assert sp_ls["overshoot_v"] == pytest.approx(py_ls["overshoot_v"], rel=5.0e-3)

    # 2. R1 #3: lossless C_LOAD (r_esr=0, z_out_zero_hz=0) with nonlinear/asymmetric load reg
    cfg_lossless_nl = VrefConfig(
        v_nom_v=2.5,
        vdd_nom_v=5.0,
        offset_frac=0.0,
        load_reg_v_per_a=1.5,
        load_reg_sink_v_per_a=0.5,
        load_reg2_v_per_a2=40.0,
        r_out_ohm=0.5,
        load_pole_hz=200.0e3,
        z_out_zero_hz=0.0,
        sweep=BenchSweepConfig(
            load_step_i_a=10.0e-3,
            load_step_c_load_f=1.0e-6,
            load_step_r_esr_ohm=0.0,
        ),
    )
    py_ll = simulate_load_step(cfg_lossless_nl)
    ng_ll = simulate_load_step_ngspice(cfg_lossless_nl, tmp_path / "ll_ng")
    sp_ll = simulate_load_step_spectre(cfg_lossless_nl, tmp_path / "ll_sp")
    # Nonlinear load droop at 10 mA = 1.5*10m + 40*(10m)^2 = 19.0 mV (vs 5.0 mV linear r_out)
    assert py_ll["undershoot_v"] == pytest.approx(19.0e-3, rel=1.0e-2)
    assert ng_ll["undershoot_v"] == pytest.approx(py_ll["undershoot_v"], rel=1.0e-2)
    assert sp_ll["undershoot_v"] == pytest.approx(py_ll["undershoot_v"], rel=1.0e-2)

    # 3. R1 #4: ISC overload (I_step = 30 mA > ISC_SRC_A = 20 mA) clamps >= 0 V across all 3 engines
    cfg_isc_step = VrefConfig(
        v_nom_v=2.5,
        vdd_nom_v=5.0,
        offset_frac=0.0,
        load_reg_v_per_a=0.5,
        r_out_ohm=0.5,
        load_pole_hz=200.0e3,
        z_out_zero_hz=2.0e3,
        isc_src_a=20.0e-3,
        sweep=BenchSweepConfig(
            load_step_i_a=30.0e-3,
            load_step_c_load_f=0.1e-6,
            load_step_r_esr_ohm=0.2,
        ),
    )
    py_ov = simulate_load_step(cfg_isc_step)
    ng_ov = simulate_load_step_ngspice(cfg_isc_step, tmp_path / "ov_ng")
    sp_ov = simulate_load_step_spectre(cfg_isc_step, tmp_path / "ov_sp")
    # Mid-pulse steady plateau (~80 us) clamps cleanly at 0.0 V (no -0.502 V DC excursion)
    t_mid = 80.0e-6
    py_mid = float(np.interp(t_mid, py_ov["time_s"], py_ov["vout_v"]))
    ng_mid = float(np.interp(t_mid, ng_ov["time_s"], ng_ov["vout_v"]))
    sp_mid = float(np.interp(t_mid, sp_ov["time_s"], sp_ov["vout_v"]))
    assert py_mid == pytest.approx(0.0, abs=1.0e-3)
    assert ng_mid == pytest.approx(0.0, abs=1.0e-3)
    assert sp_mid == pytest.approx(0.0, abs=1.0e-3)
    assert ng_ov["undershoot_v"] == pytest.approx(py_ov["undershoot_v"], rel=0.01)
    assert sp_ov["undershoot_v"] == pytest.approx(py_ov["undershoot_v"], rel=0.01)
    assert list(tmp_path.rglob("*ahdlSimDB*")) == []
