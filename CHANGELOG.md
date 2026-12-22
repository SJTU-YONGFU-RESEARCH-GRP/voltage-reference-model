# Changelog — `voltage-reference-model`

Current version: **`0.2.0`**

| Version | Date | Changes |
| --- | --- | --- |
| `0.2.0` | 2026-12-23 | Fixed 3 critical bugs in `veriloga/configurable_vref.va` learned from `opamp-model` and `ldo-model`: (1) converted `$temperature` from Kelvin to Celsius (`$temperature - 273.15 - T0_C`); (2) replaced `I(vout)` current noise with ground-referenced `n_noi` voltage noise node; (3) fixed AC-only PSRR feedthrough (`H_ac(s) = H_total(s) - k_line`) to eliminate DC line-regulation double counting. Added optional `psrr_zero_hz` / `PSRR_ZERO_HZ` across `config.py`, `core.py`, and `configurable_vref.va` for realistic high-frequency PSRR roll-off (e.g., `REF5025`). |
| `0.1.0` | 2026-12-22 | Initial unified Python / ngspice / Verilog-A voltage reference macromodel release with 7 standard benches. |
