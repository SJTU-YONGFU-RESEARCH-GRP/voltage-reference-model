# voltage-reference-model — Cadence Spectre

- **Engine:** `spectre`
- **Generated:** 2026-12-25 14:30:46 UTC
- **Output directory:** `spectre/`

## Bench reports

- [DROPOUT](DROPOUT_REPORT.md)
- [IQ SHDN](IQ_SHDN_REPORT.md)
- [LINE REG](LINE_REG_REPORT.md)
- [LOAD REG](LOAD_REG_REPORT.md)
- [LOAD STEP](LOAD_STEP_REPORT.md)
- [NOISE](NOISE_REPORT.md)
- [PSRR](PSRR_REPORT.md)
- [SHUNT IV](SHUNT_IV_REPORT.md)
- [STARTUP](STARTUP_REPORT.md)
- [TEMP](TEMP_REPORT.md)
- [ZOUT](ZOUT_REPORT.md)

## Figures

![Temperature coefficient](temp_sweep.svg)

*Temperature coefficient*

![Line regulation](line_reg.svg)

*Line regulation*

![Load regulation](load_reg.svg)

*Load regulation*

![PSRR vs frequency](psrr.svg)

*PSRR vs frequency*

![Output noise spectrum](noise_spectrum.svg)

*Output noise spectrum*

![Startup transient](startup_waveform.svg)

*Startup transient*

![Dropout voltage](dropout_sweep.svg)

*Dropout voltage*

![Output impedance](zout.svg)

*Output impedance*

![Load-step transient](load_step.svg)

*Load-step transient*

![IQ and dynamic EN/SHDN](iq_shdn.svg)

*IQ and dynamic EN/SHDN*

![Shunt cathode I-V](shunt_iv.svg)

*Shunt cathode I-V*

## Cross-engine comparison

Peer spread across simulation engines is summarized in [COMPARE_REPORT.md](../COMPARE_REPORT.md) (default **2%** relative tolerance vs Python).

## Combined metrics

### Temp

| Metric | Value |
| --- | --- |
| `peak_error_v` | 0.002048 |
| `source` | spectre |
| `tc1_measured_v_per_c` | 1.024e-05 |
| `tc2_measured_v_per_c2` | 0 |
| `vout_at_t0_v` | 1.02502 |

### Line

| Metric | Value |
| --- | --- |
| `line_reg_v_per_v` | 0.0001 |
| `source` | spectre |
| `vout_at_vdd_nom_v` | 1.02502 |

### Load

| Metric | Value |
| --- | --- |
| `load_reg_v_per_a` | 0.5 |
| `r_out_ohm` | 0.5 |
| `source` | spectre |

### Psrr

| Metric | Value |
| --- | --- |
| `line_pole_hz` | 100 |
| `psrr_1hz_db` | 80.0004 |
| `psrr_1khz_db` | 100.043 |
| `psrr_dc_db` | 80 |
| `psrr_f_start_db` | 80.0004 |
| `psrr_f_start_hz` | 1 |
| `source` | spectre |

### Noise

| Metric | Value |
| --- | --- |
| `en_flicker_1hz_v_per_sqrt_hz` | 1e-07 |
| `en_white_v_per_sqrt_hz` | 1e-08 |
| `flicker_corner_hz` | 99.9981 |
| `integrated_noise_v` | 3.16253e-05 |
| `source` | spectre |

### Startup

| Metric | Value |
| --- | --- |
| `converged` | True |
| `overshoot_v` | 0 |
| `source` | spectre |
| `t_settle_s` | 0.000345388 |
| `vout_final_v` | 1.02498 |
| `vout_target_v` | 1.02502 |

### Dropout

| Metric | Value |
| --- | --- |
| `dropout_v` | 1.31502 |
| `source` | spectre |
| `vdd_min_v` | 1.5 |

### Zout

| Metric | Value |
| --- | --- |
| `c_load_f` | 0 |
| `f_peak_hz` | 1 |
| `r_esr_ohm` | 0 |
| `source` | spectre |
| `zout_dc_ohm` | 0.5 |
| `zout_peak_ohm` | 0.5 |

### Load Step

| Metric | Value |
| --- | --- |
| `c_load_f` | 1e-06 |
| `i_step_a` | 0.005 |
| `overshoot_v` | 0 |
| `r_esr_ohm` | 0.2 |
| `source` | spectre |
| `t_recover_s` | 2.81704e-06 |
| `undershoot_v` | 0.0025 |

### Iq Shdn

| Metric | Value |
| --- | --- |
| `iq_nom_a` | 0 |
| `iq_shdn_a` | -0 |
| `source` | spectre |
| `t_off_s` | 4.60446e-05 |
| `t_on_s` | 0.000115118 |

### Shunt Iv

| Metric | Value |
| --- | --- |
| `source` | spectre |
| `vka_at_10ma_v` | 2.49715 |
| `vka_at_bias_v` | 2.49715 |
| `vka_knee_v` | 2.49504 |
| `z_ka_dc_ohm` | 0.218799 |

## Data files

| File | Description |
| --- | --- |
| `vref_metrics.json` | All scalar metrics |
| `*.csv` | Bench sweep data |
| `logs/` | Simulation logs and netlists |
