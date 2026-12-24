"""Zero-replay native ngspice and Cadence Spectre engine integration tests."""

from __future__ import annotations

import ast
import inspect
import shutil
from pathlib import Path

import numpy as np
import pytest

from vref_model import ngspice_engine, spectre_engine
from vref_model.config import VrefConfig, VrefNoiseConfig
from vref_model.core import line_transfer, z_out_transfer
from vref_model.dropout import simulate_dropout
from vref_model.io import extract_psf_complex_trace
from vref_model.line_reg import simulate_line_reg
from vref_model.load_reg import simulate_load_reg
from vref_model.ngspice_engine import (
    NgspiceNotFoundError,
    find_ngspice_executable,
    simulate_dropout_ngspice,
    simulate_line_reg_ngspice,
    simulate_load_reg_ngspice,
    simulate_noise_ngspice,
    simulate_psrr_ngspice,
    simulate_startup_ngspice,
    simulate_temp_sweep_ngspice,
)
from vref_model.noise import simulate_noise
from vref_model.psrr import simulate_psrr
from vref_model.spectre_engine import (
    SpectreNotFoundError,
    _instance_param_block,
    find_spectre_executable,
    run_spectre_deck,
    simulate_dropout_spectre,
    simulate_line_reg_spectre,
    simulate_load_reg_spectre,
    simulate_noise_spectre,
    simulate_psrr_spectre,
    simulate_startup_spectre,
    simulate_temp_sweep_spectre,
    veriloga_source_path,
)
from vref_model.startup import simulate_startup
from vref_model.temp import simulate_temp_sweep

_PYTHON_SIM_FUNCS = frozenset(
    {
        "simulate_temp_sweep",
        "simulate_line_reg",
        "simulate_load_reg",
        "simulate_dropout",
        "simulate_psrr",
        "simulate_noise",
        "simulate_startup",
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
def non_ideal_cfg() -> VrefConfig:
    """Rich non-ideal configuration exercising TC1-TC3, PSRR split+order=2, peak+LP noise."""
    return VrefConfig(
        v_nom_v=2.5,
        vdd_nom_v=5.0,
        vdd_min_v=3.0,
        v_headroom_v=0.4,
        offset_frac=0.0015,
        tc1_ppm_per_c=15.0,
        tc2_v_per_c2=-4.0e-7,
        tc_poly_v=(1.5e-9,),
        line_reg_v_per_v=4.0e-4,
        line_reg2_v_per_v2=2.0e-5,
        load_reg_v_per_a=0.8,
        load_reg2_v_per_a2=5.0,
        r_out_ohm=0.8,
        load_pole_hz=1.0e5,
        psrr_dc_db=85.0,
        line_pole_hz=50.0,
        psrr_zero_hz=500.0,
        psrr_order=2,
        line_psrr_split_hz=1.0e-3,
        tau_start_s=60.0e-6,
        noise=VrefNoiseConfig(
            en_white_v_per_sqrt_hz=15.0e-9,
            en_flicker_1hz_v_per_sqrt_hz=150.0e-9,
            en_flicker_ef=1.0,
            en_peak_gain=2.0,
            en_peak_f0_hz=10.0e3,
            en_peak_q=1.8,
            en_lp_pole_hz=200.0e3,
            enable_noise=True,
        ),
    )


@pytest.mark.parametrize("engine_mod", [ngspice_engine, spectre_engine])
def test_zero_python_replay_static(engine_mod) -> None:
    """Verify engine modules neither import nor call Python simulate_* functions."""
    source = inspect.getsource(engine_mod)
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

    assert imported_names.isdisjoint(_PYTHON_SIM_FUNCS), (
        f"{engine_mod.__name__} must not import Python simulate_* functions: "
        f"{sorted(imported_names & _PYTHON_SIM_FUNCS)}"
    )
    assert called_names.isdisjoint(_PYTHON_SIM_FUNCS), (
        f"{engine_mod.__name__} must not call Python simulate_* functions: "
        f"{sorted(called_names & _PYTHON_SIM_FUNCS)}"
    )


def test_ngspice_find_or_skip() -> None:
    """ngspice discovery succeeds or raises cleanly."""
    if shutil.which("ngspice") is None and shutil.which("ngspice-shared") is None:
        with pytest.raises(NgspiceNotFoundError):
            find_ngspice_executable()
    else:
        assert find_ngspice_executable()


def test_line_psrr_split_decoupling_python() -> None:
    """line_psrr_split_hz decouples low-freq thermal line reg from AC PSRR."""
    cfg_split = VrefConfig(
        line_reg_v_per_v=1.0e-3,
        psrr_dc_db=80.0,
        line_pole_hz=100.0,
        line_psrr_split_hz=1.0e-3,
    )
    f = np.array([1.0e-6, 1.0], dtype=np.float64)
    h = line_transfer(cfg_split, f)
    assert abs(h[0]) == pytest.approx(1.0e-3, rel=1e-3)
    assert abs(h[1]) == pytest.approx(1.0e-4, rel=2e-2)


@pytest.mark.skipif(not _has_ngspice(), reason="ngspice not available")
def test_ngspice_all_7_benches_parity(non_ideal_cfg: VrefConfig, tmp_path: Path) -> None:
    """Native ngspice executes all 7 benches, writes wrdata, and matches Python <= 2%."""
    py_temp = simulate_temp_sweep(non_ideal_cfg)
    ng_temp = simulate_temp_sweep_ngspice(non_ideal_cfg, tmp_path)
    assert ng_temp["source"] == "ngspice"
    assert (tmp_path / "logs" / "ngspice" / "temp_sweep.wrdata").is_file()
    assert ng_temp["vout_at_t0_v"] == pytest.approx(py_temp["vout_at_t0_v"], rel=0.02)
    assert ng_temp["tc1_measured_v_per_c"] == pytest.approx(
        py_temp["tc1_measured_v_per_c"], rel=0.02
    )
    assert ng_temp["tc_poly_measured_v"][0] == pytest.approx(
        py_temp["tc_poly_measured_v"][0], rel=0.02
    )

    py_line = simulate_line_reg(non_ideal_cfg)
    ng_line = simulate_line_reg_ngspice(non_ideal_cfg, tmp_path)
    assert ng_line["source"] == "ngspice"
    assert (tmp_path / "logs" / "ngspice" / "line_reg.wrdata").is_file()
    assert ng_line["line_reg_v_per_v"] == pytest.approx(py_line["line_reg_v_per_v"], rel=0.02)

    py_load = simulate_load_reg(non_ideal_cfg)
    ng_load = simulate_load_reg_ngspice(non_ideal_cfg, tmp_path)
    assert ng_load["source"] == "ngspice"
    assert (tmp_path / "logs" / "ngspice" / "load_reg.wrdata").is_file()
    assert ng_load["load_reg_v_per_a"] == pytest.approx(py_load["load_reg_v_per_a"], rel=0.02)

    py_do = simulate_dropout(non_ideal_cfg)
    ng_do = simulate_dropout_ngspice(non_ideal_cfg, tmp_path)
    assert ng_do["source"] == "ngspice"
    assert (tmp_path / "logs" / "ngspice" / "dropout_sweep.wrdata").is_file()
    assert ng_do["dropout_v"] == pytest.approx(py_do["dropout_v"], rel=0.02)

    py_psrr = simulate_psrr(non_ideal_cfg)
    ng_psrr = simulate_psrr_ngspice(non_ideal_cfg, tmp_path)
    assert ng_psrr["source"] == "ngspice"
    assert (tmp_path / "logs" / "ngspice" / "psrr.wrdata").is_file()
    assert ng_psrr["psrr_dc_db"] == pytest.approx(py_psrr["psrr_dc_db"], rel=0.02)
    assert ng_psrr["psrr_1khz_db"] == pytest.approx(py_psrr["psrr_1khz_db"], rel=0.02)

    py_noi = simulate_noise(non_ideal_cfg)
    ng_noi = simulate_noise_ngspice(non_ideal_cfg, tmp_path)
    assert ng_noi["source"] == "ngspice"
    assert (tmp_path / "logs" / "ngspice" / "noise.wrdata").is_file()
    assert ng_noi["integrated_noise_v"] == pytest.approx(py_noi["integrated_noise_v"], rel=0.02)
    assert ng_noi["flicker_corner_hz"] == pytest.approx(py_noi["flicker_corner_hz"], rel=0.02)

    py_st = simulate_startup(non_ideal_cfg)
    ng_st = simulate_startup_ngspice(non_ideal_cfg, tmp_path)
    assert ng_st["source"] == "ngspice"
    assert (tmp_path / "logs" / "ngspice" / "startup.wrdata").is_file()
    assert ng_st["t_settle_s"] == pytest.approx(py_st["t_settle_s"], rel=0.02)
    assert ng_st["vout_final_v"] == pytest.approx(py_st["vout_final_v"], rel=0.02)


@pytest.mark.skipif(not _has_spectre(), reason="Cadence Spectre not available")
def test_spectre_all_7_benches_parity_and_cleanup(
    non_ideal_cfg: VrefConfig,
    tmp_path: Path,
) -> None:
    """Native Spectre executes all 7 benches, parses PSF, cleans ahdlSimDB, matches Python <= 2%."""
    sp_dir = tmp_path / "logs" / "spectre"

    py_temp = simulate_temp_sweep(non_ideal_cfg)
    sp_temp = simulate_temp_sweep_spectre(non_ideal_cfg, tmp_path)
    assert sp_temp["source"] == "spectre"
    assert (sp_dir / "temp_sweep.raw" / "dc1.dc").is_file()
    assert sp_temp["vout_at_t0_v"] == pytest.approx(py_temp["vout_at_t0_v"], rel=0.02)
    assert sp_temp["tc1_measured_v_per_c"] == pytest.approx(
        py_temp["tc1_measured_v_per_c"], rel=0.02
    )
    assert sp_temp["tc_poly_measured_v"][0] == pytest.approx(
        py_temp["tc_poly_measured_v"][0], rel=0.02
    )

    py_line = simulate_line_reg(non_ideal_cfg)
    sp_line = simulate_line_reg_spectre(non_ideal_cfg, tmp_path)
    assert sp_line["source"] == "spectre"
    assert (sp_dir / "line_reg.raw" / "dc1.dc").is_file()
    assert sp_line["line_reg_v_per_v"] == pytest.approx(py_line["line_reg_v_per_v"], rel=0.02)

    py_load = simulate_load_reg(non_ideal_cfg)
    sp_load = simulate_load_reg_spectre(non_ideal_cfg, tmp_path)
    assert sp_load["source"] == "spectre"
    assert (sp_dir / "load_reg.raw" / "dc1.dc").is_file()
    assert sp_load["load_reg_v_per_a"] == pytest.approx(py_load["load_reg_v_per_a"], rel=0.02)

    py_do = simulate_dropout(non_ideal_cfg)
    sp_do = simulate_dropout_spectre(non_ideal_cfg, tmp_path)
    assert sp_do["source"] == "spectre"
    assert (sp_dir / "dropout_sweep.raw" / "dc1.dc").is_file()
    assert sp_do["dropout_v"] == pytest.approx(py_do["dropout_v"], rel=0.02)

    py_psrr = simulate_psrr(non_ideal_cfg)
    sp_psrr = simulate_psrr_spectre(non_ideal_cfg, tmp_path)
    assert sp_psrr["source"] == "spectre"
    assert (sp_dir / "psrr.raw" / "ac1.ac").is_file()
    assert sp_psrr["psrr_dc_db"] == pytest.approx(py_psrr["psrr_dc_db"], rel=0.02)
    assert sp_psrr["psrr_1khz_db"] == pytest.approx(py_psrr["psrr_1khz_db"], rel=0.02)

    py_noi = simulate_noise(non_ideal_cfg)
    sp_noi = simulate_noise_spectre(non_ideal_cfg, tmp_path)
    assert sp_noi["source"] == "spectre"
    assert (sp_dir / "noise.raw" / "noise1.noise").is_file()
    assert sp_noi["integrated_noise_v"] == pytest.approx(py_noi["integrated_noise_v"], rel=0.02)
    assert sp_noi["flicker_corner_hz"] == pytest.approx(py_noi["flicker_corner_hz"], rel=0.02)

    py_st = simulate_startup(non_ideal_cfg)
    sp_st = simulate_startup_spectre(non_ideal_cfg, tmp_path)
    assert sp_st["source"] == "spectre"
    assert any((sp_dir / "startup.raw").glob("tran1.tran*"))
    assert sp_st["t_settle_s"] == pytest.approx(py_st["t_settle_s"], rel=0.02)
    assert sp_st["vout_final_v"] == pytest.approx(py_st["vout_final_v"], rel=0.02)

    # Verify AC output impedance Z_out(s) matches core.z_out_transfer without DC double-counting
    z_deck = (
        "// Z_out AC verification\n"
        "simulator lang=spectre\n"
        "global 0\n"
        f'ahdl_include "{veriloga_source_path()}"\n'
        f"opts options temp={non_ideal_cfg.t0_c} tnom={non_ideal_cfg.t0_c}\n"
        f"Vdd (vdd 0) vsource dc={non_ideal_cfg.vdd_nom_v}\n"
        f"Ven (en 0) vsource dc={non_ideal_cfg.vdd_nom_v}\n"
        f"I_vref (vout vdd 0 en) configurable_vref\n{_instance_param_block(non_ideal_cfg)}\n"
        "Itest (vout 0) isource dc=0 mag=-1.0\n"
        "save vout\n"
        "saveOptions options save=selected\n"
        "ac1 ac start=10 stop=10e6 dec=10\n"
    )
    raw_z, _ = run_spectre_deck(z_deck, work_dir=sp_dir, stem="zout_ac")
    f_z, z_sp = extract_psf_complex_trace(raw_z / "ac1.ac", sweep_key="freq", signal_key="vout")
    z_py = z_out_transfer(non_ideal_cfg, f_z)
    assert np.max(np.abs(z_sp - z_py) / np.abs(z_py)) < 0.02

    # Verify all *ahdlSimDB* caches were cleaned up automatically
    assert list(tmp_path.rglob("*ahdlSimDB*")) == []


@pytest.mark.skipif(
    not (_has_ngspice() and _has_spectre()),
    reason="Both ngspice and Cadence Spectre are required",
)
def test_r1_unsplit_psrr_dynamic_en_startup_and_disabled_noise_3engine(
    tmp_path: Path,
) -> None:
    """R1 #5, #8, #17: unsplit PSRR (< 0.1%), dynamic-EN startup, and native disabled noise."""
    # R1 #5: unsplit PSRR with line_psrr_split_hz=0.0 and line_reg_v_per_v != psrr_linear
    cfg_psrr = VrefConfig(
        v_nom_v=2.5,
        vdd_nom_v=5.0,
        line_reg_v_per_v=5.0e-4,
        psrr_dc_db=80.0,
        line_pole_hz=100.0,
        psrr_zero_hz=1.0e3,
        psrr_order=1,
        line_psrr_split_hz=0.0,
    )
    py_psrr = simulate_psrr(cfg_psrr)
    ng_psrr = simulate_psrr_ngspice(cfg_psrr, tmp_path / "psrr_ng")
    sp_psrr = simulate_psrr_spectre(cfg_psrr, tmp_path / "psrr_sp")
    assert ng_psrr["psrr_dc_db"] == pytest.approx(py_psrr["psrr_dc_db"], rel=1.0e-3)
    assert sp_psrr["psrr_dc_db"] == pytest.approx(py_psrr["psrr_dc_db"], rel=1.0e-3)
    assert ng_psrr["psrr_1khz_db"] == pytest.approx(py_psrr["psrr_1khz_db"], rel=1.0e-3)
    assert sp_psrr["psrr_1khz_db"] == pytest.approx(py_psrr["psrr_1khz_db"], rel=1.0e-3)
    assert np.allclose(ng_psrr["psrr_db"], py_psrr["psrr_db"], rtol=1.0e-3)
    sp_psrr_interp = np.interp(
        np.log10(py_psrr["frequency_hz"]),
        np.log10(sp_psrr["frequency_hz"]),
        sp_psrr["psrr_db"],
    )
    assert np.allclose(sp_psrr_interp, py_psrr["psrr_db"], rtol=1.0e-3)

    # R1 #8: startup bench with enable_dynamic_en=True starts at V_INIT_V and ramps identically
    cfg_dyn_en = VrefConfig(
        v_nom_v=2.5,
        vdd_nom_v=5.0,
        tau_start_s=50.0e-6,
        tau_shdn_s=20.0e-6,
        v_en_th_v=0.5,
        v_init_v=0.1,
        enable_dynamic_en=True,
        noise=VrefNoiseConfig(enable_noise=False),
    )
    py_st = simulate_startup(cfg_dyn_en)
    ng_st = simulate_startup_ngspice(cfg_dyn_en, tmp_path / "st_ng")
    sp_st = simulate_startup_spectre(cfg_dyn_en, tmp_path / "st_sp")
    assert sp_st["vout_v"][0] == pytest.approx(cfg_dyn_en.v_init_v, abs=1.0e-3)
    assert ng_st["vout_v"][0] == pytest.approx(cfg_dyn_en.v_init_v, abs=1.0e-3)
    assert ng_st["t_settle_s"] == pytest.approx(py_st["t_settle_s"], rel=0.02)
    assert sp_st["t_settle_s"] == pytest.approx(py_st["t_settle_s"], rel=0.02)
    assert sp_st["vout_final_v"] == pytest.approx(py_st["vout_final_v"], rel=1.0e-3)

    # R1 #17: disabled noise returns native simulator <= 1e-18 without Python masking
    ng_noi = simulate_noise_ngspice(cfg_dyn_en, tmp_path / "noi_ng")
    sp_noi = simulate_noise_spectre(cfg_dyn_en, tmp_path / "noi_sp")
    assert float(np.max(ng_noi["en_v_per_sqrt_hz"])) <= 1.0e-18
    assert float(np.max(sp_noi["en_v_per_sqrt_hz"])) <= 1.0e-18
    assert list(tmp_path.rglob("*ahdlSimDB*")) == []
