# Changelog — `voltage-reference-model`

Current version: **`0.4.0`**

| Version | Date | Changes |
| --- | --- | --- |
| `0.4.0` | 2026-12-23 | Added `IQ_A`/`IQ_TC_A_PER_C` (`IQ(T)`) and coherent 2nd-order noise resonance peaking (`EN_PEAK_GAIN`, `EN_PEAK_F0_HZ`, `EN_PEAK_Q`) across Python, `spectre_engine.py`, and `configurable_vref.va` (verified to `≤ 0.000105%` across 8/8 Spectre benches on TI `REF5025`); added `scripts/plot_overlay.py` and embedded 7 three-engine overlay SVGs in `README.md`. |
| `0.3.0` | 2026-12-23 | Added strictly biproper `psrr_order` / `PSRR_ORDER` (`1..3`) cascade (`((1 + s/wz)/(1 + s/wp))^N`) with unconditional `laplace_nd` (Spectre `VACOMP-1840` compliant) for realistic `-20`/`-40`/`-60 dB/dec` PSRR roll-off; fixed `I(vout, vss)` branch sensing (avoids `vout_vss_flow` rigid-branch loop); gated startup ramp with `analysis("tran")`; upgraded `README.md` to match `ldo-model` quality and format. |
| `0.2.0` | 2026-12-23 | Fixed 3 critical bugs in `veriloga/configurable_vref.va` learned from `opamp-model` and `ldo-model`: (1) converted `$temperature` from Kelvin to Celsius (`$temperature - 273.15 - T0_C`); (2) replaced `I(vout)` current noise with ground-referenced `n_noi` voltage noise node; (3) fixed AC-only PSRR feedthrough (`H_ac(s) = H_total(s) - k_line`) to eliminate DC line-regulation double counting. Added optional `psrr_zero_hz` / `PSRR_ZERO_HZ` across `config.py`, `core.py`, and `configurable_vref.va` for realistic high-frequency PSRR roll-off (e.g., `REF5025`). |
| `0.1.0` | 2026-12-22 | Initial unified Python / ngspice / Verilog-A voltage reference macromodel release with 7 standard benches. |
