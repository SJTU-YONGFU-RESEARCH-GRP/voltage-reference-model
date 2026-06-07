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
| `run_psrr.py` | AC PSRR | `psrr.csv/svg`, `PSRR_REPORT.md` |
| `run_noise.py` | Output noise spectrum | `noise_spectrum.csv/svg`, `NOISE_REPORT.md` |
| `run_startup.py` | Enable startup | `startup_waveform.csv/svg`, `STARTUP_REPORT.md` |
| `run_dropout.py` | Dropout voltage | `dropout_sweep.csv/svg`, `DROPOUT_REPORT.md` |
| `run_all_simulations.sh` | Batch all engines | `outputs/REPORT.md`, `outputs/COMPARE_REPORT.md` |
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

## Engines

| Engine | Implementation |
| --- | --- |
| `python` | Full macromodel in `src/vref_model/` |
| `ngspice` | Behavioral B-source netlists + macromodel replay |
| `spectre` | `veriloga/configurable_vref.va` |

## Cosim

See [COSIM.md](COSIM.md) for adc-model, dac-model, and comparator-model integration scripts under `scripts/cosim/`.
