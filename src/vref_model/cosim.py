"""Co-simulation adapters for adc-model, dac-model, and comparator-model."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from vref_model.config import RailMode, VrefConfig
from vref_model.core import dc_vout, dual_rail_outputs
from vref_model.cosim_stimulus import export_pwl_vref
from vref_model.io import package_root
from vref_model.model import simulate_vout_waveform
from vref_model.noise import output_noise_density


class VrefWaveform(TypedDict):
    """Time-domain reference waveform bundle."""

    time_s: NDArray[np.float64]
    vout_v: NDArray[np.float64]
    voutp_v: NDArray[np.float64]
    voutn_v: NDArray[np.float64]
    vdd_v: NDArray[np.float64]
    iload_a: NDArray[np.float64]
    temp_c: NDArray[np.float64]


class ImpairedAdcRefs(TypedDict):
    """Effective ADC reference rails vs time."""

    vrefp_v: NDArray[np.float64]
    vrefn_v: NDArray[np.float64]
    lsb_v: NDArray[np.float64]


class ImpairedDacRefs(TypedDict):
    """Effective DAC reference rails vs time."""

    vrefp_v: NDArray[np.float64]
    vrefn_v: NDArray[np.float64]
    lsb_v: NDArray[np.float64]


@dataclass(frozen=True)
class SiblingPaths:
    """Resolved sibling model repository paths."""

    adc_root: Path
    dac_root: Path
    comparator_root: Path


def circuit_model_root() -> Path:
    """Return parent circuit-model directory."""
    env = os.environ.get("CIRCUIT_MODEL_ROOT")
    if env:
        return Path(env)
    return package_root().parent


def resolve_sibling_paths() -> SiblingPaths:
    """Resolve adc/dac/comparator sibling package roots."""
    root = circuit_model_root()
    return SiblingPaths(
        adc_root=root / "adc-model",
        dac_root=root / "dac-model",
        comparator_root=root / "comparator-model",
    )


def _ensure_sibling_import(path: Path) -> None:
    """Add sibling ``src`` directory to ``sys.path`` if importable."""
    src = path / "src"
    if src.is_dir() and str(src) not in sys.path:
        sys.path.insert(0, str(src))


def build_vref_waveform(
    cfg: VrefConfig,
    time_s: NDArray[np.float64],
    *,
    vdd_t: NDArray[np.float64] | None = None,
    iload_t: NDArray[np.float64] | None = None,
    temp_c_t: NDArray[np.float64] | None = None,
    add_noise: bool = False,
) -> VrefWaveform:
    """Build impaired reference waveform vs time."""
    n = len(time_s)
    vdd = np.full(n, cfg.vdd_nom_v, dtype=np.float64) if vdd_t is None else vdd_t
    iload = np.zeros(n, dtype=np.float64) if iload_t is None else iload_t
    temp = np.full(n, cfg.t0_c, dtype=np.float64) if temp_c_t is None else temp_c_t

    vout = simulate_vout_waveform(cfg, time_s, vdd_t=vdd, iload_t=iload, temp_c_t=temp)
    voutp = np.empty(n, dtype=np.float64)
    voutn = np.empty(n, dtype=np.float64)
    for idx in range(n):
        vp, vn = dual_rail_outputs(
            cfg,
            vdd_v=float(vdd[idx]),
            iload_a=float(iload[idx]),
            temp_c=float(temp[idx]),
        )
        voutp[idx] = vp
        voutn[idx] = vn

    if add_noise and cfg.noise.enabled:
        rng = np.random.default_rng(cfg.noise.noise_seed)
        dt = float(np.median(np.diff(time_s))) if n > 1 else 1.0
        f_equiv = max(0.5 / dt, 1.0)
        en = float(output_noise_density(np.array([f_equiv]), cfg.noise)[0])
        vout = vout + rng.normal(0.0, en * np.sqrt(max(0.5 / dt, 1.0)), n)
        voutp = voutp + rng.normal(0.0, en * np.sqrt(max(0.5 / dt, 1.0)), n)

    return VrefWaveform(
        time_s=time_s,
        vout_v=vout,
        voutp_v=voutp,
        voutn_v=voutn,
        vdd_v=vdd,
        iload_a=iload,
        temp_c=temp,
    )


def impaired_adc_vrefs(
    wf: VrefWaveform,
    *,
    bits: int = 10,
    ideal_vrefp: float = 1.0,
    ideal_vrefn: float = 0.0,
) -> ImpairedAdcRefs:
    """Map vref waveform to effective ADC reference rails."""
    max_code = (1 << bits) - 1
    if wf["voutp_v"].std() > 0.0 or cfg_rail_is_dual(wf):
        vrefp = wf["voutp_v"]
        vrefn = wf["voutn_v"]
    else:
        vrefp = wf["vout_v"]
        vrefn = np.full_like(vrefp, ideal_vrefn)
    span = np.maximum(vrefp - vrefn, 1.0e-30)
    lsb = span / max_code
    return ImpairedAdcRefs(vrefp_v=vrefp, vrefn_v=vrefn, lsb_v=lsb)


def impaired_dac_vrefs(
    wf: VrefWaveform,
    *,
    bits: int = 10,
    ideal_vrefn: float = 0.0,
) -> ImpairedDacRefs:
    """Map vref waveform to effective DAC reference rails."""
    return impaired_adc_vrefs(wf, bits=bits, ideal_vrefn=ideal_vrefn)


def impaired_comparator_vref(wf: VrefWaveform) -> NDArray[np.float64]:
    """Return time-varying comparator reference from vref waveform."""
    return wf["vout_v"].astype(np.float64)


def cfg_rail_is_dual(wf: VrefWaveform) -> bool:
    """Heuristic: dual rail when voutn deviates from zero mean."""
    return float(np.max(np.abs(wf["voutn_v"]))) > 1.0e-9


def pwl_vref_source(time_s: NDArray[np.float64], vout_v: NDArray[np.float64]) -> str:
    """Return PWL fragment for cosim netlists."""
    return export_pwl_vref(time_s, vout_v)


def adc_static_with_vref(
    cfg: VrefConfig,
    *,
    bits: int = 10,
) -> dict[str, float | NDArray[np.float64]]:
    """Run ADC-style static ramp metrics with impaired references (Python overlay)."""
    paths = resolve_sibling_paths()
    _ensure_sibling_import(paths.adc_root)
    from adc_model.config import AdcConfig  # type: ignore[import-untyped]
    from adc_model.static import compute_inl_dnl  # type: ignore[import-untyped]

    adc_cfg = AdcConfig(bits=bits)
    codes = np.arange(adc_cfg.num_codes, dtype=np.int64)
    time_s = codes.astype(np.float64) / max(adc_cfg.max_code, 1)
    wf = build_vref_waveform(cfg, time_s)
    refs = impaired_adc_vrefs(wf, bits=bits, ideal_vrefp=adc_cfg.vrefp, ideal_vrefn=adc_cfg.vrefn)
    vin = refs["vrefn_v"] + codes.astype(np.float64) * refs["lsb_v"]
    # Ideal quantization: output code tracks input when refs define the transfer.
    v_code = codes.astype(np.float64) * refs["lsb_v"]
    dyn_cfg = AdcConfig(
        bits=bits,
        vrefp=float(np.max(refs["vrefp_v"])),
        vrefn=float(np.min(refs["vrefn_v"])),
    )
    linearity = compute_inl_dnl(vin, codes, dyn_cfg, method="transition")
    return {
        "codes": codes.astype(np.float64),
        "vin_v": vin,
        "peak_inl_lsb": linearity.max_inl_lsb,
        "peak_dnl_lsb": linearity.max_dnl_lsb,
        "v_code": v_code,
    }


def dac_static_with_vref(cfg: VrefConfig, *, bits: int = 10) -> dict[str, float]:
    """Run DAC-style static metrics with impaired references."""
    paths = resolve_sibling_paths()
    _ensure_sibling_import(paths.dac_root)
    from dac_model.config import DacConfig  # type: ignore[import-untyped]
    from dac_model.static import compute_inl_dnl  # type: ignore[import-untyped]

    dac_cfg = DacConfig(bits=bits)
    codes = np.arange(dac_cfg.num_codes, dtype=np.int64)
    time_s = codes.astype(np.float64) / max(dac_cfg.max_code, 1)
    wf = build_vref_waveform(cfg, time_s)
    refs = impaired_dac_vrefs(wf, bits=bits, ideal_vrefn=dac_cfg.vrefn)
    v_out = refs["vrefn_v"] + codes.astype(np.float64) * refs["lsb_v"]
    linearity = compute_inl_dnl(dac_cfg, v_out=v_out)
    return {
        "peak_inl_lsb": linearity.max_inl_lsb,
        "peak_dnl_lsb": linearity.max_dnl_lsb,
    }


def comparator_trip_with_vref(cfg: VrefConfig) -> dict[str, float]:
    """Estimate comparator offset error with drifting reference."""
    paths = resolve_sibling_paths()
    _ensure_sibling_import(paths.comparator_root)
    from comparator_model.config import ComparatorConfig  # type: ignore[import-untyped]

    cmp_cfg = ComparatorConfig(vref_v=cfg.v_nom_v)
    num = 101
    time_s = np.linspace(0.0, 1.0, num, dtype=np.float64)
    wf = build_vref_waveform(cfg, time_s)
    vref_t = impaired_comparator_vref(wf)
    offset_errors = vref_t - cmp_cfg.vref_v
    return {
        "offset_error_mean_v": float(np.mean(offset_errors)),
        "offset_error_peak_v": float(np.max(np.abs(offset_errors))),
    }
