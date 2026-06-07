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

\[
H_{line}(s) = \frac{1/\mathrm{PSRR}_{linear}}{1 + s/\omega_{p,line}}
\qquad
\mathrm{PSRR}(f) = -20\log_{10}|H_{line}(j\omega)|
\]

### Output impedance

\[
Z_{out}(s) = \frac{R_{out}}{1 + s/\omega_{p,load}}
\]

### Noise

\[
e_n(f) = \sqrt{e_{white}^2 + \frac{e_{flicker@1Hz}^2}{f^{E_F}}}
\]

### Startup

\[
V_{out}(t) = V_{out,dc}(1 - e^{-t/\tau_{start}}) + V_{init}\,e^{-t/\tau_{start}}
\]

Implementation: `src/vref_model/core.py`, `veriloga/configurable_vref.va`.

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
        ├── ngspice (testbench/ngspice/*.cir)
        └── Spectre (veriloga/configurable_vref.va)
        │
        ▼
  scripts/run_*.py  →  outputs/<engine>/
```

Noise and PSRR on ngspice/Spectre use hybrid macromodel merge when native `.noise` through behavioral sources is limited (same caveat as opamp-model).
