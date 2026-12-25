# Bench specifications

Self-contained bench definitions for **voltage-reference-model**.

## Multi-engine rule

Each engine (**python**, **ngspice**, **spectre**) implements the macromodel in [MODEL.md](MODEL.md). `compare_engines.py` reports cross-engine spread vs the Python reference (2% relative tolerance by default).

## Benches

| Script | Purpose | Outputs |
| --- | --- | --- |
| `run_temp_sweep.py` | TC vs temperature | `temp_sweep.csv/svg`, `TEMP_REPORT.md` |
| `run_line_reg.py` | DC line regulation | `line_reg.csv/svg`, `LINE_REG_REPORT.md` |
| `run_load_reg.py` | DC load regulation | `load_reg.csv/svg`, `LOAD_REG_REPORT.md` |
| `run_psrr.py` | AC PSRR (`-20`/`-40`/`-60 dB/dec`) | `psrr.csv/svg`, `PSRR_REPORT.md` |
| `run_noise.py` | Output noise spectrum (peaking & LP) | `noise_spectrum.csv/svg`, `NOISE_REPORT.md` |
| `run_startup.py` | Enable startup | `startup_waveform.csv/svg`, `STARTUP_REPORT.md` |
| `run_dropout.py` | Dropout voltage | `dropout_sweep.csv/svg`, `DROPOUT_REPORT.md` |
| `run_zout.py` | Closed-loop AC output impedance | `zout.csv/svg`, `ZOUT_REPORT.md` |
| `run_load_step.py` | Transient load-step response | `load_step.csv/svg`, `LOAD_STEP_REPORT.md` |
| `run_iq_shdn.py` | `IQ(T, Vdd)` & dynamic EN/SHDN toggle | `iq_shdn.csv/svg`, `IQ_SHDN_REPORT.md` |
| `run_shunt_iv.py` | Shunt cathode I-V & dynamic impedance | `shunt_iv.csv/svg`, `SHUNT_IV_REPORT.md` |
| `run_all_simulations.sh` | Batch all 11 benches across 3 engines | `outputs/REPORT.md`, `outputs/COMPARE_REPORT.md`, `outputs/compare/*.svg` |
| `write_engine_report.py` | Regenerate `REPORT.md` from artifacts | per-engine + root index |

## Metrics (`vref_metrics.json`)

| Section | Key metrics |
| --- | --- |
| `temp` | `vout_at_t0_v`, `tc1_measured_v_per_c`, `peak_error_v` |
| `line` | `line_reg_v_per_v`, `vout_at_vdd_nom_v` |
| `load` | `load_reg_v_per_a`, `r_out_ohm` |
| `psrr` | `psrr_dc_db`, `psrr_1khz_db`, `line_pole_hz` |
| `noise` | `en_white_v_per_sqrt_hz`, `flicker_corner_hz`, `integrated_noise_v` |
| `startup` | `t_settle_s`, `overshoot_v`, `vout_final_v` |
| `dropout` | `dropout_v`, `vdd_min_v` |
| `zout` | `zout_dc_ohm`, `zout_peak_ohm`, `f_peak_hz` |
| `load_step` | `undershoot_v`, `overshoot_v`, `t_recover_s` |
| `iq_shdn` | `iq_nom_a`, `iq_shdn_a`, `t_on_s`, `t_off_s` |
| `shunt_iv` | `vka_at_10ma_v`, `vka_knee_v`, `z_ka_dc_ohm` |

## Engines

| Engine | Implementation |
| --- | --- |
| `python` | Full analytical/ODE macromodel in `src/vref_model/` |
| `ngspice` | Native zero-replay SPICE decks + `wrdata` parsing (`ngspice_engine.py`, `shunt_engines.py`) |
| `spectre` | Native zero-replay Verilog-A (`veriloga/configurable_vref*.va`) + `psfascii` parsing (`spectre_engine.py`, `shunt_engines.py`) |

## Cosim

See [COSIM.md](COSIM.md) for adc-model, dac-model, and comparator-model integration scripts under `scripts/cosim/`.
