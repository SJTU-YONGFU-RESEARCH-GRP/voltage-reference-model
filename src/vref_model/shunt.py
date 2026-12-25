"""Shunt voltage reference macromodel (TL431/TLV431 adjustable and LM4040 fixed 2-pin)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from vref_model.core import log_frequency_sweep
from vref_model.noise import integrate_noise_rms
from vref_model.plot_style import FIGSIZE, LINE_COLORS, LINEWIDTH_MAIN, apply_rcparams, apply_style

VERILOGA_SHUNT_MAX_TEMP_ORDER = 6
_REF_GMIN_S = 1.0e-12
_IK_10MA_A = 10.0e-3


@dataclass(frozen=True)
class ShuntSweepConfig:
    """Default sweep ranges for shunt voltage reference benches."""

    ik_start_scale: float = 0.01
    ik_points: int = 81
    ik_bias_a: float = 10.0e-3
    temp_start_c: float = -40.0
    temp_stop_c: float = 125.0
    temp_points: int = 51
    f_start_hz: float = 1.0
    f_stop_hz: float = 10.0e6
    points_per_decade: int = 10


@dataclass(frozen=True)
class ShuntVrefConfig:
    """Configuration for adjustable (3-pin) and fixed (2-pin) shunt references.

    When ``shunt_fixed_mode`` is ``False`` and ``r1_ohm > 0`` with ``r2_ohm > 0``,
    an external resistor divider ``R1`` (cathode-to-ref) and ``R2`` (ref-to-anode)
    sets ``V_KA ≈ (1 + R1/R2) * V_ref + I_REF * R1``. When ``r1_ohm == 0``,
    unity-gain regulation (``ref == cathode``) is modeled.
    """

    v_ref_v: float = 2.495
    offset_frac: float = 0.0
    t0_c: float = 25.0
    tc1_ppm_per_c: float = 0.0
    tc2_v_per_c2: float = 0.0
    tc_poly_v: tuple[float, ...] = field(default_factory=tuple)
    shunt_fixed_mode: bool = False
    v_ratio_v_per_v: float = -1.4e-3
    v_ka_nom_v: float = 2.495
    i_ref_a: float = 2.0e-6
    i_k_min_a: float = 0.4e-3
    i_off_a: float = 0.1e-6
    z_ka_ohm: float = 0.22
    z_ka_zero_hz: float = 200.0e3
    z_ka_pole_hz: float = 2.0e6
    v_knee_v: float = 0.005
    i_k_max_a: float = 0.1
    r1_ohm: float = 0.0
    r2_ohm: float = 0.0
    en_white_v_per_sqrt_hz: float = 48.0e-9
    en_flicker_1hz_v_per_sqrt_hz: float = 200.0e-9
    en_flicker_ef: float = 1.0
    enable_noise: bool = True
    sweep: ShuntSweepConfig = ShuntSweepConfig()

    def __post_init__(self) -> None:
        if self.v_ref_v <= 0.0:
            raise ValueError("v_ref_v must be positive")
        if self.z_ka_ohm <= 0.0:
            raise ValueError("z_ka_ohm must be positive")
        if self.v_knee_v <= 0.0:
            raise ValueError("v_knee_v must be positive")
        if self.i_k_min_a <= 0.0:
            raise ValueError("i_k_min_a must be positive")
        if self.i_k_max_a <= self.i_k_min_a:
            raise ValueError("i_k_max_a must exceed i_k_min_a")
        if self.r1_ohm < 0.0 or self.r2_ohm < 0.0:
            raise ValueError("r1_ohm and r2_ohm must be non-negative")
        if self.r1_ohm > 0.0 and self.r2_ohm <= 0.0:
            raise ValueError("r2_ohm must be positive when r1_ohm > 0")

    @property
    def has_divider(self) -> bool:
        """Return True when adjustable mode uses an external R1/R2 divider."""
        return (not self.shunt_fixed_mode) and self.r1_ohm > 0.0 and self.r2_ohm > 0.0

    @property
    def divider_gain(self) -> float:
        """Return ideal closed-loop divider voltage gain ``1 + R1/R2``."""
        if not self.has_divider:
            return 1.0
        return 1.0 + self.r1_ohm / self.r2_ohm

    @property
    def feedback_beta(self) -> float:
        """Return divider feedback ratio ``R2 / (R1 + R2)`` (1.0 in unity/fixed mode)."""
        if not self.has_divider:
            return 1.0
        return self.r2_ohm / (self.r1_ohm + self.r2_ohm)

    @property
    def tc1_v_per_c(self) -> float:
        """Linear temperature coefficient in V/°C."""
        return self.v_ref_v * self.tc1_ppm_per_c * 1.0e-6

    @property
    def v_ref_trimmed_v(self) -> float:
        """Reference voltage including initial accuracy offset."""
        return self.v_ref_v * (1.0 + self.offset_frac)

    @property
    def noise_enabled(self) -> bool:
        """Return True when either thermal or flicker noise is active."""
        return self.enable_noise and (
            self.en_white_v_per_sqrt_hz > 0.0 or self.en_flicker_1hz_v_per_sqrt_hz > 0.0
        )

    @property
    def v_reg_width_v(self) -> float:
        """Effective softplus transition width for the active regulation branch."""
        v_knee_pos = max(self.v_knee_v, 1.0e-6)
        z_ka_eff = max(self.z_ka_ohm, 1.0e-6)
        i_k_min_pos = max(self.i_k_min_a, 1.0e-9)
        return max(1.0e-7, min(v_knee_pos, 0.25 * i_k_min_pos * z_ka_eff))


def _softplus(x: float, width: float) -> float:
    """Overflow-free ``width * ln(1 + exp(x / width))``."""
    u = x / width
    return width * (max(u, 0.0) + math.log1p(math.exp(-abs(u))))


def _sigmoid(u: float) -> float:
    """Overflow-free logistic sigmoid ``0.5 * (1 + tanh(0.5 * u))``."""
    return 0.5 * (1.0 + math.tanh(0.5 * u))


def shunt_temp_delta_v(cfg: ShuntVrefConfig, temp_c: float) -> float:
    """Return polynomial temperature drift ΔV_ref(T) in Volts (orders 1..6)."""
    dt = temp_c - cfg.t0_c
    total = cfg.tc1_v_per_c * dt + cfg.tc2_v_per_c2 * (dt * dt)
    for idx, coeff in enumerate(cfg.tc_poly_v[: VERILOGA_SHUNT_MAX_TEMP_ORDER - 2], start=3):
        total += coeff * (dt**idx)
    return float(total)


def shunt_ref_pin_bias_a(cfg: ShuntVrefConfig, v_ref_pin_v: float) -> float:
    """Return reference-pin input bias current into ``ref`` (A)."""
    if cfg.shunt_fixed_mode:
        return _REF_GMIN_S * v_ref_pin_v
    return (
        cfg.i_ref_a * 0.5 * (1.0 + math.tanh((v_ref_pin_v - 0.5) / 0.1))
        + _REF_GMIN_S * v_ref_pin_v
    )


def _shunt_ref_pin_bias_deriv_s(cfg: ShuntVrefConfig, v_ref_pin_v: float) -> float:
    """Return ``d(i_ref_pin) / d(v_ref_pin)`` (S)."""
    if cfg.shunt_fixed_mode:
        return _REF_GMIN_S
    arg = (v_ref_pin_v - 0.5) / 0.1
    t = math.tanh(arg)
    sech2 = 1.0 - t * t
    return cfg.i_ref_a * 5.0 * sech2 + _REF_GMIN_S


def shunt_vref_pin(cfg: ShuntVrefConfig, vka_v: float) -> float:
    """Return voltage at the ``ref`` pin for a given cathode voltage ``vka_v``."""
    if not cfg.has_divider:
        return float(vka_v)
    g1 = 1.0 / cfg.r1_ohm
    g2 = 1.0 / cfg.r2_ohm
    g_sum = g1 + g2
    # Monotone KCL: (vka - vr)/R1 - vr/R2 - i_ref(vr) = 0
    vr = max(0.0, (vka_v * g1 - cfg.i_ref_a) / g_sum)
    for _ in range(30):
        f = (vka_v - vr) * g1 - vr * g2 - shunt_ref_pin_bias_a(cfg, vr)
        df = -g_sum - _shunt_ref_pin_bias_deriv_s(cfg, vr)
        step = f / df
        vr -= step
        if abs(step) < 1.0e-14:
            break
    return float(vr)


def shunt_vref_eff(
    cfg: ShuntVrefConfig,
    vka_v: float,
    temp_c: float | None = None,
) -> float:
    """Return effective internal reference voltage ``V_ref_eff(V_KA, T)`` (V)."""
    t = cfg.t0_c if temp_c is None else float(temp_c)
    return float(
        cfg.v_ref_trimmed_v
        + shunt_temp_delta_v(cfg, t)
        + cfg.v_ratio_v_per_v * (vka_v - cfg.v_ka_nom_v)
    )


def _shunt_active_and_leak_dc(
    cfg: ShuntVrefConfig,
    vka_v: float,
    temp_c: float | None = None,
) -> tuple[float, float, float, float]:
    """Return ``(i_leak, i_act_dc, g_act_sense, g_leak_vka)`` at ``(vka_v, temp_c)``."""
    v_sense = vka_v if cfg.shunt_fixed_mode else shunt_vref_pin(cfg, vka_v)
    v_ref_eff = shunt_vref_eff(cfg, vka_v, temp_c)
    v_err = v_sense - v_ref_eff

    v_knee_pos = max(cfg.v_knee_v, 1.0e-6)
    z_ka_eff = max(cfg.z_ka_ohm, 1.0e-6)
    i_k_min_pos = max(cfg.i_k_min_a, 1.0e-9)
    v_reg_w = cfg.v_reg_width_v

    v_ka_pos = max(vka_v, 0.0)
    t_leak = math.tanh(v_ka_pos / 0.1)
    i_leak = cfg.i_off_a * t_leak
    g_leak = (cfg.i_off_a * 10.0 * (1.0 - t_leak * t_leak)) if vka_v > 0.0 else 0.0

    sig_knee = _sigmoid(v_err / v_knee_pos)
    i_knee = i_k_min_pos * sig_knee
    g_knee = (i_k_min_pos / v_knee_pos) * sig_knee * (1.0 - sig_knee)

    sp_reg = _softplus(v_err, v_reg_w)
    i_reg = sp_reg / z_ka_eff
    g_reg = _sigmoid(v_err / v_reg_w) / z_ka_eff

    return float(i_leak), float(i_knee + i_reg), float(g_knee + g_reg), float(g_leak)


def shunt_ik_dc(
    cfg: ShuntVrefConfig,
    vka_v: float,
    temp_c: float | None = None,
) -> float:
    """Return shunt device DC cathode current ``I_K(V_KA, T)`` matching Verilog-A (A)."""
    i_leak, i_act, _, _ = _shunt_active_and_leak_dc(cfg, vka_v, temp_c)
    return float(i_leak + i_act)


def shunt_total_current_dc(
    cfg: ShuntVrefConfig,
    vka_v: float,
    temp_c: float | None = None,
) -> float:
    """Return total cathode-node bias current ``I_K + I_divider`` or ``I_K + I_REF`` (A)."""
    i_k = shunt_ik_dc(cfg, vka_v, temp_c)
    if cfg.has_divider:
        v_ref_pin = shunt_vref_pin(cfg, vka_v)
        i_div = (vka_v - v_ref_pin) / cfg.r1_ohm
        return float(i_k + i_div)
    if not cfg.shunt_fixed_mode:
        return float(i_k + shunt_ref_pin_bias_a(cfg, vka_v))
    return i_k


def solve_shunt_vka(
    cfg: ShuntVrefConfig,
    ik_a: float,
    temp_c: float | None = None,
) -> float:
    """Solve DC cathode voltage ``V_KA`` for a specified cathode-node bias current ``ik_a``."""
    target = float(ik_a)
    if target <= 0.0:
        return 0.0
    t = cfg.t0_c if temp_c is None else float(temp_c)

    # Establish safe bracket [lo, hi] where I(lo) <= target <= I(hi)
    lo = 0.0
    v_guess = (
        cfg.divider_gain * (cfg.v_ref_trimmed_v + target * cfg.z_ka_ohm)
        + (cfg.i_ref_a * cfg.r1_ohm if cfg.has_divider else 0.0)
    )
    hi = max(1.0, v_guess + 2.0)
    for _ in range(40):
        if shunt_total_current_dc(cfg, hi, t) >= target:
            break
        hi *= 2.0
    else:
        raise RuntimeError(f"Failed to bracket shunt V_KA for I_K={ik_a:.6g} A")

    # Hybrid bisection + safeguarded Newton to 1e-13 V
    v = 0.5 * (lo + hi)
    for _ in range(80):
        f_mid = shunt_total_current_dc(cfg, v, t) - target
        if abs(f_mid) <= 1.0e-14 * max(1.0, target) or (hi - lo) <= 1.0e-13 * max(1.0, abs(v)):
            return float(v)
        if f_mid < 0.0:
            lo = v
        else:
            hi = v

        # Analytical derivative dI_total/dV_KA for quadratic Newton convergence
        _, _, g_act, g_leak = _shunt_active_and_leak_dc(cfg, v, t)
        if cfg.has_divider:
            v_r = shunt_vref_pin(cfg, v)
            g1 = 1.0 / cfg.r1_ohm
            g2 = 1.0 / cfg.r2_ohm
            g_ref = _shunt_ref_pin_bias_deriv_s(cfg, v_r)
            dvr_dvka = g1 / (g1 + g2 + g_ref)
            didiv_dvka = g1 * (1.0 - dvr_dvka)
        elif not cfg.shunt_fixed_mode:
            dvr_dvka = 1.0
            didiv_dvka = _shunt_ref_pin_bias_deriv_s(cfg, v)
        else:
            dvr_dvka = 1.0
            didiv_dvka = 0.0
        dv_err_dvka = dvr_dvka - cfg.v_ratio_v_per_v
        df = g_leak + g_act * dv_err_dvka + didiv_dvka

        if df > 1.0e-18:
            v_new = v - f_mid / df
            if lo < v_new < hi:
                v = v_new
                continue
        v = 0.5 * (lo + hi)
    return float(v)


def _shunt_small_signal_params(
    cfg: ShuntVrefConfig,
    *,
    ik_a: float | None = None,
    temp_c: float | None = None,
) -> tuple[float, float, float, float, float]:
    """Return ``(vka, g_act, g_leak, dvr_dvka, didiv_dvka)`` at DC operating point."""
    i_bias = cfg.sweep.ik_bias_a if ik_a is None else float(ik_a)
    t = cfg.t0_c if temp_c is None else float(temp_c)
    vka = solve_shunt_vka(cfg, i_bias, t)
    _, _, g_act, g_leak = _shunt_active_and_leak_dc(cfg, vka, t)
    if cfg.has_divider:
        v_r = shunt_vref_pin(cfg, vka)
        g1 = 1.0 / cfg.r1_ohm
        g2 = 1.0 / cfg.r2_ohm
        g_ref = _shunt_ref_pin_bias_deriv_s(cfg, v_r)
        dvr_dvka = g1 / (g1 + g2 + g_ref)
        didiv_dvka = g1 * (1.0 - dvr_dvka)
    elif not cfg.shunt_fixed_mode:
        dvr_dvka = 1.0
        didiv_dvka = _shunt_ref_pin_bias_deriv_s(cfg, vka)
    else:
        dvr_dvka = 1.0
        didiv_dvka = 0.0
    return vka, g_act, g_leak, dvr_dvka, didiv_dvka


def _y_act_transfer(
    cfg: ShuntVrefConfig,
    g_act: float,
    frequency_hz: NDArray[np.float64],
) -> NDArray[np.complex128]:
    """Return active branch AC transconductance ``Y_act(s) = g_act * (1+s/wp)/(1+s/wz)``."""
    f = np.asarray(frequency_hz, dtype=np.float64)
    if (
        cfg.z_ka_zero_hz > 0.0
        and cfg.z_ka_pole_hz > 0.0
        and abs(cfg.z_ka_pole_hz - cfg.z_ka_zero_hz) > 1.0e-6
    ):
        s = 1j * 2.0 * np.pi * f
        wz = 2.0 * np.pi * cfg.z_ka_zero_hz
        wp = 2.0 * np.pi * cfg.z_ka_pole_hz
        y = g_act * (1.0 + s / wp) / (1.0 + s / wz)
    else:
        y = np.full_like(f, g_act, dtype=np.complex128)
    return y.astype(np.complex128)


def shunt_z_ka_transfer(
    cfg: ShuntVrefConfig,
    frequency_hz: NDArray[np.float64],
    *,
    ik_a: float | None = None,
    temp_c: float | None = None,
) -> NDArray[np.complex128]:
    """Return small-signal dynamic cathode impedance ``Z_KA(jω)`` (Ω) at ``ik_a``."""
    _, g_act, g_leak, dvr_dvka, didiv_dvka = _shunt_small_signal_params(
        cfg, ik_a=ik_a, temp_c=temp_c
    )
    y_act = _y_act_transfer(cfg, g_act, frequency_hz)
    y_total = g_leak + didiv_dvka + y_act * (dvr_dvka - cfg.v_ratio_v_per_v)
    return (1.0 / y_total).astype(np.complex128)


def shunt_noise_density(
    cfg: ShuntVrefConfig,
    frequency_hz: NDArray[np.float64],
    *,
    ik_a: float | None = None,
    temp_c: float | None = None,
) -> NDArray[np.float64]:
    """Return output-referred cathode voltage noise density (V/√Hz) at ``ik_a``."""
    f = np.maximum(np.asarray(frequency_hz, dtype=np.float64), 1.0e-30)
    if not cfg.noise_enabled:
        return np.zeros_like(f, dtype=np.float64)

    _, g_act, g_leak, dvr_dvka, didiv_dvka = _shunt_small_signal_params(
        cfg, ik_a=ik_a, temp_c=temp_c
    )
    y_act = _y_act_transfer(cfg, g_act, f)
    y_total = g_leak + didiv_dvka + y_act * (dvr_dvka - cfg.v_ratio_v_per_v)
    noise_gain = np.abs(y_act / y_total)

    en_w = cfg.en_white_v_per_sqrt_hz
    en_f = cfg.en_flicker_1hz_v_per_sqrt_hz / (f ** (cfg.en_flicker_ef / 2.0))
    en_internal = np.sqrt(en_w**2 + en_f**2)
    return (en_internal * noise_gain).astype(np.float64)


# ---------------------------------------------------------------------------
# Bench Result TypedDicts & Shared Builders
# ---------------------------------------------------------------------------


class ShuntIvResult(TypedDict):
    """Cathode I-V characterization bundle."""

    ik_a: NDArray[np.float64]
    vka_v: NDArray[np.float64]
    vka_at_10ma_v: float
    vka_at_bias_v: float
    vka_knee_v: float
    z_ka_dc_ohm: float
    source: str


class ShuntTempResult(TypedDict):
    """Shunt temperature sweep characterization bundle."""

    temp_c: NDArray[np.float64]
    vka_v: NDArray[np.float64]
    vka_at_t0_v: float
    tc_box_ppm_per_c: float
    peak_error_v: float
    source: str


class ShuntZoutResult(TypedDict):
    """Shunt AC dynamic impedance characterization bundle."""

    frequency_hz: NDArray[np.float64]
    z_ka_ohm: NDArray[np.float64]
    z_ka_100hz_ohm: float
    z_ka_1mhz_ohm: float
    source: str


class ShuntNoiseResult(TypedDict):
    """Shunt output noise spectrum bundle."""

    frequency_hz: NDArray[np.float64]
    en_v_per_sqrt_hz: NDArray[np.float64]
    en_white_v_per_sqrt_hz: float
    flicker_corner_hz: float
    integrated_noise_v: float
    source: str


def _interp_log_x(x: NDArray[np.float64], y: NDArray[np.float64], target_x: float) -> float:
    """Interpolate ``y`` at ``target_x`` in ``log10(x)`` space."""
    lx = np.log10(np.maximum(x, 1.0e-30))
    return float(np.interp(math.log10(max(target_x, 1.0e-30)), lx, y))


def _interp_log_x_in_range(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    target_x: float,
) -> float:
    """Interpolate ``y`` at ``target_x`` in ``log10(x)`` space, returning NaN if out of range."""
    if len(x) == 0 or target_x <= 0.0:
        return float("nan")
    x_min = float(x[0])
    x_max = float(x[-1])
    if x_min <= 0.0 or target_x < x_min * (1.0 - 1.0e-12) or target_x > x_max * (1.0 + 1.0e-12):
        return float("nan")
    return _interp_log_x(x, y, target_x)


def _estimate_flicker_corner(
    frequency_hz: NDArray[np.float64],
    en_v_per_sqrt_hz: NDArray[np.float64],
    en_white: float,
) -> float:
    """Extract flicker corner where ``en(f) = sqrt(2) * en_white`` in log-log space."""
    if en_white <= 0.0 or len(frequency_hz) < 2:
        return 0.0
    target = math.sqrt(2.0) * en_white
    if en_v_per_sqrt_hz[0] <= target:
        return 0.0
    for idx in range(len(frequency_hz) - 1):
        y0 = float(en_v_per_sqrt_hz[idx])
        y1 = float(en_v_per_sqrt_hz[idx + 1])
        if y0 >= target >= y1 and y0 > y1 > 0.0:
            lf0 = math.log10(max(float(frequency_hz[idx]), 1.0e-30))
            lf1 = math.log10(max(float(frequency_hz[idx + 1]), 1.0e-30))
            ly0, ly1, lyt = math.log10(y0), math.log10(y1), math.log10(target)
            frac = (lyt - ly0) / (ly1 - ly0)
            return float(10.0 ** (lf0 + frac * (lf1 - lf0)))
    return 0.0


def build_shunt_iv_result(
    cfg: ShuntVrefConfig,
    ik_a: NDArray[np.float64],
    vka_v: NDArray[np.float64],
    *,
    source: str = "python",
) -> ShuntIvResult:
    """Build a :class:`ShuntIvResult` from simulated ``(ik_a, vka_v)`` arrays."""
    i_arr = np.asarray(ik_a, dtype=np.float64)
    v_arr = np.asarray(vka_v, dtype=np.float64)
    order = np.argsort(i_arr)
    i_arr = i_arr[order]
    v_arr = v_arr[order]

    i_bias = cfg.sweep.ik_bias_a
    vka_at_10ma = _interp_log_x_in_range(i_arr, v_arr, _IK_10MA_A)
    vka_at_bias = _interp_log_x_in_range(i_arr, v_arr, i_bias)
    vka_knee = _interp_log_x_in_range(i_arr, v_arr, cfg.i_k_min_a)

    # Extract DC dynamic impedance dV_KA / dI_K around nominal bias (0.5x..2.0x ik_bias)
    in_bias_range = (
        len(i_arr) >= 2
        and i_bias >= float(i_arr[0]) * (1.0 - 1.0e-12)
        and i_bias <= float(i_arr[-1]) * (1.0 + 1.0e-12)
    )
    if not in_bias_range:
        z_ka_dc = float("nan")
    else:
        mask = (i_arr >= 0.5 * i_bias) & (i_arr <= 2.0 * i_bias)
        if int(np.count_nonzero(mask)) >= 2:
            slope, _ = np.polyfit(i_arr[mask], v_arr[mask], 1)
            z_ka_dc = float(slope)
        else:
            idx = int(np.argmin(np.abs(i_arr - i_bias)))
            lo = max(0, idx - 1)
            hi = min(len(i_arr) - 1, idx + 1)
            di = float(i_arr[hi] - i_arr[lo])
            z_ka_dc = float((v_arr[hi] - v_arr[lo]) / di) if di > 0.0 else float("nan")

    return ShuntIvResult(
        ik_a=i_arr,
        vka_v=v_arr,
        vka_at_10ma_v=vka_at_10ma,
        vka_at_bias_v=vka_at_bias,
        vka_knee_v=vka_knee,
        z_ka_dc_ohm=z_ka_dc,
        source=source,
    )


def build_shunt_temp_result(
    cfg: ShuntVrefConfig,
    temp_c: NDArray[np.float64],
    vka_v: NDArray[np.float64],
    *,
    source: str = "python",
) -> ShuntTempResult:
    """Build a :class:`ShuntTempResult` from simulated ``(temp_c, vka_v)`` arrays."""
    t_arr = np.asarray(temp_c, dtype=np.float64)
    v_arr = np.asarray(vka_v, dtype=np.float64)
    order = np.argsort(t_arr)
    t_arr = t_arr[order]
    v_arr = v_arr[order]

    vka_t0 = float(np.interp(cfg.t0_c, t_arr, v_arr))
    t_span = float(t_arr[-1] - t_arr[0])
    v_span = float(np.max(v_arr) - np.min(v_arr))
    tc_box = (v_span / (abs(vka_t0) * t_span)) * 1.0e6 if (t_span > 0.0 and vka_t0 != 0.0) else 0.0
    peak_err = float(np.max(np.abs(v_arr - vka_t0)))

    return ShuntTempResult(
        temp_c=t_arr,
        vka_v=v_arr,
        vka_at_t0_v=vka_t0,
        tc_box_ppm_per_c=float(tc_box),
        peak_error_v=peak_err,
        source=source,
    )


def build_shunt_zout_result(
    cfg: ShuntVrefConfig,
    frequency_hz: NDArray[np.float64],
    z_ka_ohm: NDArray[np.float64],
    *,
    source: str = "python",
) -> ShuntZoutResult:
    """Build a :class:`ShuntZoutResult` from simulated ``(frequency_hz, |Z_KA|)`` arrays."""
    f_arr = np.asarray(frequency_hz, dtype=np.float64)
    z_arr = np.abs(np.asarray(z_ka_ohm, dtype=np.complex128)).astype(np.float64)
    order = np.argsort(f_arr)
    f_arr = f_arr[order]
    z_arr = z_arr[order]

    return ShuntZoutResult(
        frequency_hz=f_arr,
        z_ka_ohm=z_arr,
        z_ka_100hz_ohm=_interp_log_x(f_arr, z_arr, 100.0),
        z_ka_1mhz_ohm=_interp_log_x(f_arr, z_arr, 1.0e6),
        source=source,
    )


def build_shunt_noise_result(
    cfg: ShuntVrefConfig,
    frequency_hz: NDArray[np.float64],
    en_v_per_sqrt_hz: NDArray[np.float64],
    *,
    source: str = "python",
) -> ShuntNoiseResult:
    """Build a :class:`ShuntNoiseResult` from simulated ``(frequency_hz, en)`` arrays."""
    f_arr = np.asarray(frequency_hz, dtype=np.float64)
    en_arr = np.asarray(en_v_per_sqrt_hz, dtype=np.float64)
    order = np.argsort(f_arr)
    f_arr = f_arr[order]
    en_arr = en_arr[order]

    if cfg.noise_enabled and np.any(en_arr > 0.0):
        en_white = float(en_arr[-1])
        fc = _estimate_flicker_corner(f_arr, en_arr, en_white)
    else:
        en_white = 0.0
        fc = 0.0

    return ShuntNoiseResult(
        frequency_hz=f_arr,
        en_v_per_sqrt_hz=en_arr,
        en_white_v_per_sqrt_hz=en_white,
        flicker_corner_hz=fc,
        integrated_noise_v=integrate_noise_rms(f_arr, en_arr),
        source=source,
    )


# ---------------------------------------------------------------------------
# Python Benches
# ---------------------------------------------------------------------------


def simulate_shunt_iv(cfg: ShuntVrefConfig) -> ShuntIvResult:
    """Simulate cathode I-V curve from ``0.01 * I_K_MIN`` to ``I_K_MAX``."""
    i_start = cfg.sweep.ik_start_scale * cfg.i_k_min_a
    i_stop = cfg.i_k_max_a
    ik_a = np.geomspace(i_start, i_stop, cfg.sweep.ik_points, dtype=np.float64)
    vka_v = np.array([solve_shunt_vka(cfg, float(ik)) for ik in ik_a], dtype=np.float64)
    return build_shunt_iv_result(cfg, ik_a, vka_v, source="python")


def simulate_shunt_temp(cfg: ShuntVrefConfig) -> ShuntTempResult:
    """Simulate cathode voltage vs temperature at nominal bias current (10 mA)."""
    temp_c = np.linspace(
        cfg.sweep.temp_start_c,
        cfg.sweep.temp_stop_c,
        cfg.sweep.temp_points,
        dtype=np.float64,
    )
    i_bias = cfg.sweep.ik_bias_a
    vka_v = np.array(
        [solve_shunt_vka(cfg, i_bias, temp_c=float(t)) for t in temp_c],
        dtype=np.float64,
    )
    return build_shunt_temp_result(cfg, temp_c, vka_v, source="python")


def simulate_shunt_zout(cfg: ShuntVrefConfig) -> ShuntZoutResult:
    """Simulate AC dynamic cathode impedance ``|Z_KA(f)|`` at nominal bias current."""
    f = log_frequency_sweep(
        cfg.sweep.f_start_hz,
        cfg.sweep.f_stop_hz,
        cfg.sweep.points_per_decade,
    )
    z = shunt_z_ka_transfer(cfg, f)
    return build_shunt_zout_result(cfg, f, np.abs(z), source="python")


def simulate_shunt_noise(cfg: ShuntVrefConfig) -> ShuntNoiseResult:
    """Simulate output-referred cathode voltage noise at nominal bias current."""
    f = log_frequency_sweep(
        cfg.sweep.f_start_hz,
        cfg.sweep.f_stop_hz,
        cfg.sweep.points_per_decade,
    )
    en = shunt_noise_density(cfg, f)
    return build_shunt_noise_result(cfg, f, en, source="python")


# ---------------------------------------------------------------------------
# Metric Extractors
# ---------------------------------------------------------------------------


def shunt_iv_metrics(result: ShuntIvResult) -> dict[str, Any]:
    """Extract scalar cathode I-V metrics."""
    return {
        "vka_at_10ma_v": result["vka_at_10ma_v"],
        "vka_at_bias_v": result["vka_at_bias_v"],
        "vka_knee_v": result["vka_knee_v"],
        "z_ka_dc_ohm": result["z_ka_dc_ohm"],
        "source": result["source"],
    }


def shunt_temp_metrics(result: ShuntTempResult) -> dict[str, Any]:
    """Extract scalar shunt temperature metrics."""
    return {
        "vka_at_t0_v": result["vka_at_t0_v"],
        "tc_box_ppm_per_c": result["tc_box_ppm_per_c"],
        "peak_error_v": result["peak_error_v"],
        "source": result["source"],
    }


def shunt_zout_metrics(result: ShuntZoutResult) -> dict[str, Any]:
    """Extract scalar shunt dynamic impedance metrics."""
    return {
        "z_ka_100hz_ohm": result["z_ka_100hz_ohm"],
        "z_ka_1mhz_ohm": result["z_ka_1mhz_ohm"],
        "source": result["source"],
    }


def shunt_noise_metrics(result: ShuntNoiseResult) -> dict[str, Any]:
    """Extract scalar shunt noise metrics."""
    return {
        "en_white_v_per_sqrt_hz": result["en_white_v_per_sqrt_hz"],
        "flicker_corner_hz": result["flicker_corner_hz"],
        "integrated_noise_v": result["integrated_noise_v"],
        "source": result["source"],
    }


# ---------------------------------------------------------------------------
# SVG Plotters (matching project plot_style)
# ---------------------------------------------------------------------------


def plot_shunt_iv(result: ShuntIvResult, path: Path) -> Path:
    """Plot shunt cathode voltage vs cathode current (log-I) and write SVG."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.semilogx(
        result["ik_a"] * 1.0e3,
        result["vka_v"],
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
        label="Vka(Ik)",
    )
    if math.isfinite(result["vka_at_10ma_v"]):
        ax.axhline(
            result["vka_at_10ma_v"],
            color=LINE_COLORS["secondary"],
            lw=2.0,
            ls="--",
            label=f"Vka@10mA = {result['vka_at_10ma_v']:.4f} V",
        )
    ax.set_xlabel("Cathode Current Ik (mA)")
    ax.set_ylabel("Cathode Voltage Vka (V)")
    ax.set_title("Shunt Reference Cathode I-V Characteristic")
    ax.legend()
    apply_style(ax, grid_axis="both")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path


def plot_shunt_temp(result: ShuntTempResult, path: Path) -> Path:
    """Plot shunt cathode voltage vs temperature and write SVG."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(
        result["temp_c"],
        result["vka_v"],
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
        label="Vka(T)",
    )
    ax.axhline(
        result["vka_at_t0_v"],
        color=LINE_COLORS["secondary"],
        lw=2.0,
        ls="--",
        label=f"Vka(T0) = {result['vka_at_t0_v']:.4f} V",
    )
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Cathode Voltage Vka (V)")
    ax.set_title("Shunt Reference vs Temperature")
    ax.legend()
    apply_style(ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path


def plot_shunt_zout(result: ShuntZoutResult, path: Path) -> Path:
    """Plot shunt AC dynamic cathode impedance |Zka(f)| and write SVG."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.loglog(
        result["frequency_hz"],
        result["z_ka_ohm"],
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
        label="|Zka(f)|",
    )
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Dynamic Impedance |Zka| (Ω)")
    ax.set_title("Shunt Reference Dynamic Cathode Impedance")
    ax.legend()
    apply_style(ax, grid_axis="both")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path


def plot_shunt_noise(result: ShuntNoiseResult, path: Path) -> Path:
    """Plot shunt output noise spectral density and write SVG."""
    apply_rcparams()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.loglog(
        result["frequency_hz"],
        result["en_v_per_sqrt_hz"] * 1.0e9,
        color=LINE_COLORS["primary"],
        lw=LINEWIDTH_MAIN,
        label="En(f)",
    )
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Output Noise Density En (nV/√Hz)")
    ax.set_title("Shunt Reference Output Noise Spectrum")
    ax.legend()
    apply_style(ax, grid_axis="both")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return path
