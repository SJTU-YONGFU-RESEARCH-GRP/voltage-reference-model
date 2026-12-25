# Voltage Reference Behavioral Model Reference

Deep modeling reference for **voltage-reference-model**.

## Related documentation

- [bench_spec.md](bench_spec.md) — bench definitions and outputs
- [COSIM.md](COSIM.md) — adc/dac/comparator co-simulation
- [golden_metrics.yaml](golden_metrics.yaml) — optional reference targets

## Unified macromodel

Single module `configurable_vref` with ports **vout**, **vdd**, **vss**, **en**.

### DC output

\[
V_{out,dc} = V_{nom}(1 + \delta_{acc})
+ \sum_{k=1}^{N_T} \alpha_k (T - T_0)^k
+ \sum_{k=1}^{N_L} \beta_k (V_{dd} - V_{dd,nom})^k
- \sum_{k=1}^{N_I} \gamma_k I_{load}^k
\]

Temperature: ``tc1_ppm_per_c`` (linear), ``tc2_v_per_c2`` (quadratic), ``tc_poly_v`` (orders 3+).
Line regulation: ``line_reg_v_per_v``, ``line_reg2_v_per_v2``, ``line_reg_poly_v``.
Load regulation: ``load_reg_v_per_a``, ``load_reg2_v_per_a2``, ``load_reg_poly_v``.
Verilog-A netlists support orders through 6 for each axis.

Dropout when \(V_{dd} < V_{dd,min}\):

\[
V_{out} = \min(V_{out,dc},\; V_{dd} - V_{headroom})
\]

### PSRR / line regulation (AC)

When `psrr_zero_hz > 0`, a strictly biproper cascade of order `N = psrr_order` (`1..3`, up to `-60 dB/dec` roll-off) is used:

\[
H_{psrr}(s) = \left(\frac{1 + s/\omega_z}{1 + s/\omega_p}\right)^N
\qquad\text{or}\qquad
H_{psrr}(s) = \frac{1}{1 + s/\omega_p}\quad(\omega_z = 0)
\]

With optional thermal-DC / AC PSRR split (`line_psrr_split_hz > 0`):

\[
H_{line}(s) = \frac{k_{dc} - k_{psrr}}{1 + s/\omega_{split}} + k_{psrr}\,H_{psrr}(s),
\qquad
\mathrm{PSRR}(f) = -20\log_{10}|H_{line}(j\omega)|
\]

### Output impedance

\[
Z_{out}(s) = r_{dc0} + r_{ac,base}\,\bigl(H_z(s) - 1\bigr),
\qquad
H_z(s) = \frac{1 + s/\omega_{z,out}}{1 + s/\omega_{p,load}}
\]

### Noise

\[
e_n(f) = \sqrt{e_{white}^2 + \frac{e_{flicker@1Hz}^2}{f^{E_F}}}
\;\cdot\; \left|1 + \frac{G_{pk}(j f/f_0)}{1 - (f/f_0)^2 + j f/(Q f_0)}\right|
\;\cdot\; \frac{1}{\sqrt{1 + (f/f_{lp})^2}}
\]

### Startup & dynamic EN/SHDN

\[
V_{out}(t) = V_{out,lim}\,\alpha(t) + V_{init}\,(1 - \alpha(t))
\]

Implementation: `src/vref_model/core.py`, `src/vref_model/shunt.py`, `veriloga/configurable_vref.va`, `veriloga/configurable_vref_ext.va`, `veriloga/configurable_vref_shunt.va`.

## Python API

```python
from vref_model import VrefConfig, simulate_temp_sweep, simulate_psrr, simulate_noise

cfg = VrefConfig(v_nom_v=1.024, tc1_ppm_per_c=10.0)
temp = simulate_temp_sweep(cfg)
psrr = simulate_psrr(cfg)
noise = simulate_noise(cfg)
```

## Multi-engine architecture

```text
  docs/MODEL.md (equations)
        │
        ├── Python (src/vref_model/)
        ├── ngspice (src/vref_model/ngspice_engine.py, shunt_engines.py)
        └── Spectre (veriloga/configurable_vref*.va + spectre_engine.py, shunt_engines.py)
        │
        ▼
  scripts/run_*.py  →  outputs/<engine>/
```

All 11 benches execute natively across Python, ngspice (`wrdata`), and Cadence Spectre Verilog-A (`psfascii`) with **zero Python replay** and automatic `*ahdlSimDB*` cleanup.
