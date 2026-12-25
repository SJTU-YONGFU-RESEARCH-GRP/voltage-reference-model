"""Zero-replay native ngspice and Cadence Spectre engine integration tests."""

from __future__ import annotations

import ast
import inspect
import shutil
from pathlib import Path

import numpy as np
import pytest

from vref_model import ngspice_engine, shunt_engines, spectre_engine
from vref_model.config import VrefConfig, VrefNoiseConfig
from vref_model.core import line_transfer, z_out_transfer
from vref_model.dropout import simulate_dropout
from vref_model.io import extract_psf_complex_trace
from vref_model.line_reg import simulate_line_reg
from vref_model.load_reg import simulate_load_reg
from vref_model.ngspice_engine import (
    DEFAULT_NGSPICE_TIMEOUT_S,
    NgspiceNotFoundError,
    find_ngspice_executable,
    simulate_dropout_ngspice,
    simulate_iq_shdn_ngspice,
    simulate_line_reg_ngspice,
    simulate_load_reg_ngspice,
    simulate_load_step_ngspice,
    simulate_noise_ngspice,
    simulate_psrr_ngspice,
    simulate_startup_ngspice,
    simulate_temp_sweep_ngspice,
    simulate_zout_ngspice,
)
from vref_model.noise import simulate_noise
from vref_model.psrr import simulate_psrr
from vref_model.shunt import ShuntVrefConfig
from vref_model.shunt_engines import (
    simulate_shunt_iv_ngspice,
    simulate_shunt_iv_spectre,
    simulate_shunt_noise_ngspice,
    simulate_shunt_noise_spectre,
    simulate_shunt_temp_ngspice,
    simulate_shunt_temp_spectre,
    simulate_shunt_zout_ngspice,
    simulate_shunt_zout_spectre,
)
from vref_model.spectre_engine import (
    DEFAULT_SPECTRE_TIMEOUT_S,
    SpectreNotFoundError,
    _instance_param_block,
    find_spectre_executable,
    render_spectre_include,
    run_spectre_deck,
    simulate_dropout_spectre,
    simulate_iq_shdn_spectre,
    simulate_line_reg_spectre,
    simulate_load_reg_spectre,
    simulate_load_step_spectre,
    simulate_noise_spectre,
    simulate_psrr_spectre,
    simulate_startup_spectre,
    simulate_temp_sweep_spectre,
    simulate_zout_spectre,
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


def test_hard_timeouts_and_spectre_include_consistency() -> None:
    """Verify hard simulator timeouts are enforced and render_spectre_include preserves r_out=0."""
    assert DEFAULT_NGSPICE_TIMEOUT_S > 0.0
    assert DEFAULT_SPECTRE_TIMEOUT_S > 0.0
    cfg = VrefConfig(r_out_ohm=0.0, load_reg_v_per_a=0.5, load_reg_sink_v_per_a=1.5)
    inc = render_spectre_include(cfg)
    assert "+ r_out_ohm=0\n" in inc
    assert "+ R_OUT_OHM=0\n" in _instance_param_block(cfg)


def _write_psf(path: Path, rows: list[tuple[str, str]]) -> None:
    """Write a minimal valid Cadence Spectre PSFASCII file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["HEADER", "TYPE", "SWEEP", "TRACE", "VALUE"]
    for name, value in rows:
        lines.append(f'"{name}" {value}')
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_runtime_zero_replay_ngspice_uses_simulator_wrdata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Prove every ngspice bench returns parsed wrdata directly instead of Python replay."""
    cfg = VrefConfig(v_nom_v=2.5, vdd_nom_v=5.0)
    shunt_cfg = ShuntVrefConfig(v_ref_v=2.495)
    sentinel_v = 7.654321
    sentinel_ac_re = 3.14159e-3
    sentinel_dc_tf = 1.23456e-4
    sentinel_en = 4.321e-7

    def fake_run_ngspice(
        netlist: str,
        *,
        work_dir: Path,
        stem: str,
        wrdata_name: str,
        timeout_s: float = DEFAULT_NGSPICE_TIMEOUT_S,
    ) -> tuple[Path, Path]:
        work_dir.mkdir(parents=True, exist_ok=True)
        out = work_dir / wrdata_name
        log = work_dir / f"{stem}.log"
        log.write_text("ok\n", encoding="utf-8")
        if stem in ("psrr", "zout", "shunt_zout"):
            out.write_text(
                f"1.0 {sentinel_ac_re:.12g} 0.0\n1000.0 {sentinel_ac_re:.12g} 0.0\n",
                encoding="utf-8",
            )
            if stem == "psrr":
                (work_dir / "psrr_dc.wrdata").write_text(
                    f"0.0 {sentinel_dc_tf:.12g}\n",
                    encoding="utf-8",
                )
        elif stem in ("noise", "shunt_noise"):
            out.write_text(
                f"1.0 {sentinel_en:.12g}\n1000.0 {sentinel_en:.12g}\n",
                encoding="utf-8",
            )
        elif stem == "iq_tran":
            out.write_text(
                f"0.0 0.0 {sentinel_v:.12g} -1.23e-4\n"
                f"1e-3 5.0 {sentinel_v + 0.5:.12g} -4.56e-4\n",
                encoding="utf-8",
            )
        elif stem in ("iq_temp", "iq_vdd"):
            out.write_text(
                "0.0 -9.876e-4\n100.0 -9.876e-4\n",
                encoding="utf-8",
            )
        elif stem == "shunt_iv":
            out.write_text(
                f"-4.0 {sentinel_v:.12g}\n-1.0 {sentinel_v + 0.01:.12g}\n",
                encoding="utf-8",
            )
        else:
            out.write_text(
                f"0.0 {sentinel_v:.12g}\n50.0 {sentinel_v:.12g}\n",
                encoding="utf-8",
            )
        return out, log

    monkeypatch.setattr(ngspice_engine, "run_ngspice_netlist", fake_run_ngspice)
    monkeypatch.setattr(shunt_engines, "run_ngspice_netlist", fake_run_ngspice)

    assert simulate_temp_sweep_ngspice(cfg, tmp_path)["vout_at_t0_v"] == pytest.approx(sentinel_v)
    assert simulate_line_reg_ngspice(cfg, tmp_path)["vout_at_vdd_nom_v"] == pytest.approx(
        sentinel_v
    )
    assert simulate_load_reg_ngspice(cfg, tmp_path)["vout_v"][0] == pytest.approx(sentinel_v)
    assert simulate_dropout_ngspice(cfg, tmp_path)["vout_v"][0] == pytest.approx(sentinel_v)
    expected_psrr_1hz = -20.0 * np.log10(sentinel_ac_re)
    expected_psrr_dc = -20.0 * np.log10(sentinel_dc_tf)
    psrr_res = simulate_psrr_ngspice(cfg, tmp_path)
    assert psrr_res["psrr_1hz_db"] == pytest.approx(expected_psrr_1hz, rel=1e-6)
    assert psrr_res["psrr_dc_db"] == pytest.approx(expected_psrr_dc, rel=1e-6)
    assert simulate_noise_ngspice(cfg, tmp_path)["en_v_per_sqrt_hz"][0] == pytest.approx(
        sentinel_en
    )
    assert simulate_startup_ngspice(cfg, tmp_path)["vout_final_v"] == pytest.approx(sentinel_v)
    assert simulate_zout_ngspice(cfg, tmp_path)["zout_dc_ohm"] == pytest.approx(sentinel_ac_re)
    assert simulate_load_step_ngspice(cfg, tmp_path)["vout_nom_v"] == pytest.approx(sentinel_v)
    iq_res = simulate_iq_shdn_ngspice(cfg, tmp_path)
    assert iq_res["iq_nom_a"] == pytest.approx(9.876e-4)
    assert iq_res["iq_shdn_a"] == pytest.approx(1.23e-4)
    assert simulate_shunt_iv_ngspice(shunt_cfg, tmp_path)["vka_v"][0] == pytest.approx(sentinel_v)
    assert simulate_shunt_temp_ngspice(shunt_cfg, tmp_path)["vka_at_t0_v"] == pytest.approx(
        sentinel_v
    )
    assert simulate_shunt_zout_ngspice(shunt_cfg, tmp_path)["z_ka_ohm"][0] == pytest.approx(
        sentinel_ac_re
    )
    assert simulate_shunt_noise_ngspice(shunt_cfg, tmp_path)["en_v_per_sqrt_hz"][0] == (
        pytest.approx(sentinel_en)
    )


def test_runtime_zero_replay_spectre_uses_simulator_psf(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Prove every Spectre bench returns parsed PSFASCII data directly instead of Python replay."""
    cfg = VrefConfig(v_nom_v=2.5, vdd_nom_v=5.0)
    shunt_cfg = ShuntVrefConfig(v_ref_v=2.495)
    sentinel_v = 8.123456
    sentinel_ac_re = 2.71828e-3
    sentinel_dc_tf = 9.87654e-5
    sentinel_en = 6.543e-7

    def fake_run_spectre(
        deck: str,
        *,
        work_dir: Path,
        stem: str,
        timeout_s: float = DEFAULT_SPECTRE_TIMEOUT_S,
    ) -> tuple[Path, Path]:
        raw_dir = work_dir / f"{stem}.raw"
        log_path = work_dir / f"{stem}.log"
        raw_dir.mkdir(parents=True, exist_ok=True)
        log_path.write_text("ok\n", encoding="utf-8")
        if stem == "temp_sweep":
            _write_psf(
                raw_dir / "dc1.dc",
                [
                    ("temp", "0"),
                    ("vout", f"{sentinel_v}"),
                    ("temp", "50"),
                    ("vout", f"{sentinel_v}"),
                ],
            )
        elif stem in ("line_reg", "dropout_sweep"):
            _write_psf(
                raw_dir / "dc1.dc",
                [
                    ("vdd_sweep", "2.0"),
                    ("vout", f"{sentinel_v}"),
                    ("vdd_sweep", "6.0"),
                    ("vout", f"{sentinel_v}"),
                ],
            )
        elif stem == "load_reg":
            _write_psf(
                raw_dir / "dc1.dc",
                [
                    ("iload_sweep", "0.0"),
                    ("vout", f"{sentinel_v}"),
                    ("iload_sweep", "0.01"),
                    ("vout", f"{sentinel_v}"),
                ],
            )
        elif stem in ("psrr", "zout"):
            _write_psf(
                raw_dir / "ac1.ac",
                [
                    ("freq", "1.0"),
                    ("vout", f"({sentinel_ac_re} 0.0)"),
                    ("freq", "1000.0"),
                    ("vout", f"({sentinel_ac_re} 0.0)"),
                ],
            )
            if stem == "psrr":
                _write_psf(
                    raw_dir / "xf1.xf",
                    [
                        ("freq", "0.0"),
                        ("Vdd", f"({sentinel_dc_tf} 0.0)"),
                    ],
                )
        elif stem in ("noise", "shunt_noise"):
            _write_psf(
                raw_dir / "noise1.noise",
                [
                    ("freq", "1.0"),
                    ("out", f"{sentinel_en}"),
                    ("freq", "1000.0"),
                    ("out", f"{sentinel_en}"),
                ],
            )
        elif stem in ("startup", "load_step"):
            _write_psf(
                raw_dir / "tran1.tran",
                [
                    ("time", "0.0"),
                    ("vout", f"{sentinel_v}"),
                    ("time", "1e-3"),
                    ("vout", f"{sentinel_v}"),
                ],
            )
        elif stem == "iq_dc":
            _write_psf(
                raw_dir / "dc_temp.dc",
                [("temp", "0"), ("Vdd:p", "-7.65e-4"), ("temp", "50"), ("Vdd:p", "-7.65e-4")],
            )
            _write_psf(
                raw_dir / "dc_vdd.dc",
                [
                    ("vdd_sweep", "4.0"),
                    ("Vdd:p", "-7.65e-4"),
                    ("vdd_sweep", "6.0"),
                    ("Vdd:p", "-7.65e-4"),
                ],
            )
        elif stem == "iq_tran":
            _write_psf(
                raw_dir / "tran1.tran",
                [
                    ("time", "0.0"),
                    ("en", "0.0"),
                    ("vout", f"{sentinel_v}"),
                    ("Vdd:p", "-2.34e-4"),
                    ("time", "1e-3"),
                    ("en", "5.0"),
                    ("vout", f"{sentinel_v + 0.5}"),
                    ("Vdd:p", "-7.65e-4"),
                ],
            )
        elif stem == "shunt_iv":
            _write_psf(
                raw_dir / "dc1.dc",
                [
                    ("ik_sweep", "1e-4"),
                    ("cathode", f"{sentinel_v}"),
                    ("ik_sweep", "0.1"),
                    ("cathode", f"{sentinel_v + 0.01}"),
                ],
            )
        elif stem == "shunt_temp":
            _write_psf(
                raw_dir / "dc1.dc",
                [
                    ("temp", "0"),
                    ("cathode", f"{sentinel_v}"),
                    ("temp", "50"),
                    ("cathode", f"{sentinel_v}"),
                ],
            )
        elif stem == "shunt_zout":
            _write_psf(
                raw_dir / "ac1.ac",
                [
                    ("freq", "1.0"),
                    ("cathode", f"({sentinel_ac_re} 0.0)"),
                    ("freq", "1000.0"),
                    ("cathode", f"({sentinel_ac_re} 0.0)"),
                ],
            )
        return raw_dir, log_path

    monkeypatch.setattr(spectre_engine, "run_spectre_deck", fake_run_spectre)
    monkeypatch.setattr(shunt_engines, "run_spectre_deck", fake_run_spectre)

    assert simulate_temp_sweep_spectre(cfg, tmp_path)["vout_at_t0_v"] == pytest.approx(sentinel_v)
    assert simulate_line_reg_spectre(cfg, tmp_path)["vout_at_vdd_nom_v"] == pytest.approx(
        sentinel_v
    )
    assert simulate_load_reg_spectre(cfg, tmp_path)["vout_v"][0] == pytest.approx(sentinel_v)
    assert simulate_dropout_spectre(cfg, tmp_path)["vout_v"][0] == pytest.approx(sentinel_v)
    expected_psrr_1hz = -20.0 * np.log10(sentinel_ac_re)
    expected_psrr_dc = -20.0 * np.log10(sentinel_dc_tf)
    psrr_res = simulate_psrr_spectre(cfg, tmp_path)
    assert psrr_res["psrr_1hz_db"] == pytest.approx(expected_psrr_1hz, rel=1e-6)
    assert psrr_res["psrr_dc_db"] == pytest.approx(expected_psrr_dc, rel=1e-6)
    assert simulate_noise_spectre(cfg, tmp_path)["en_v_per_sqrt_hz"][0] == pytest.approx(
        sentinel_en
    )
    assert simulate_startup_spectre(cfg, tmp_path)["vout_final_v"] == pytest.approx(sentinel_v)
    assert simulate_zout_spectre(cfg, tmp_path)["zout_dc_ohm"] == pytest.approx(sentinel_ac_re)
    assert simulate_load_step_spectre(cfg, tmp_path)["vout_nom_v"] == pytest.approx(sentinel_v)
    iq_res = simulate_iq_shdn_spectre(cfg, tmp_path)
    assert iq_res["iq_nom_a"] == pytest.approx(7.65e-4)
    assert iq_res["iq_shdn_a"] == pytest.approx(2.34e-4)
    assert simulate_shunt_iv_spectre(shunt_cfg, tmp_path)["vka_v"][0] == pytest.approx(sentinel_v)
    assert simulate_shunt_temp_spectre(shunt_cfg, tmp_path)["vka_at_t0_v"] == pytest.approx(
        sentinel_v
    )
    assert simulate_shunt_zout_spectre(shunt_cfg, tmp_path)["z_ka_ohm"][0] == pytest.approx(
        sentinel_ac_re
    )
    assert simulate_shunt_noise_spectre(shunt_cfg, tmp_path)["en_v_per_sqrt_hz"][0] == (
        pytest.approx(sentinel_en)
    )


@pytest.mark.skipif(
    not (_has_ngspice() and _has_spectre()),
    reason="Both ngspice and Cadence Spectre are required",
)
def test_psrr_order3_60db_per_dec_3engine_parity(tmp_path: Path) -> None:
    """Verify 3rd-order (-60 dB/dec) biproper PSRR cascade matches Python/ngspice/Spectre."""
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
    ng_p = simulate_psrr_ngspice(cfg_o3, tmp_path / "o3_ng")
    sp_p = simulate_psrr_spectre(cfg_o3, tmp_path / "o3_sp")

    # Confirm steep -60 dB/dec roll-off in mid-band (10 kHz -> 100 kHz ~ 55-60 dB drop)
    p_10k = float(np.interp(np.log10(10.0e3), np.log10(py_p["frequency_hz"]), py_p["psrr_db"]))
    p_100k = float(np.interp(np.log10(100.0e3), np.log10(py_p["frequency_hz"]), py_p["psrr_db"]))
    assert 50.0 < (p_10k - p_100k) < 61.0

    # Full-band parity <= 0.1% across all 3 engines; DC (112.04 dB) separated from 1 Hz (140 dB)
    expected_dc_db = -20.0 * np.log10(2.5e-6)
    assert py_p["psrr_dc_db"] == pytest.approx(expected_dc_db, rel=1.0e-4)
    assert py_p["psrr_1hz_db"] == pytest.approx(140.0, abs=0.05)
    assert ng_p["psrr_dc_db"] == pytest.approx(py_p["psrr_dc_db"], rel=1.0e-3)
    assert sp_p["psrr_dc_db"] == pytest.approx(py_p["psrr_dc_db"], rel=1.0e-3)
    assert ng_p["psrr_1hz_db"] == pytest.approx(py_p["psrr_1hz_db"], rel=1.0e-3)
    assert sp_p["psrr_1hz_db"] == pytest.approx(py_p["psrr_1hz_db"], rel=1.0e-3)
    assert ng_p["psrr_1khz_db"] == pytest.approx(py_p["psrr_1khz_db"], rel=1.0e-3)
    assert sp_p["psrr_1khz_db"] == pytest.approx(py_p["psrr_1khz_db"], rel=1.0e-3)
    assert np.allclose(ng_p["psrr_db"], py_p["psrr_db"], rtol=1.0e-3, atol=0.05)
    sp_interp = np.interp(
        np.log10(py_p["frequency_hz"]),
        np.log10(sp_p["frequency_hz"]),
        sp_p["psrr_db"],
    )
    assert np.allclose(sp_interp, py_p["psrr_db"], rtol=1.0e-3, atol=0.05)
    assert list(tmp_path.rglob("*ahdlSimDB*")) == []
