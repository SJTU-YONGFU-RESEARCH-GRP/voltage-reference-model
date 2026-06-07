# voltage-reference-model — Cadence Spectre

- **Engine:** `spectre`
- **Generated:** 2026-06-07 03:13:33 UTC
- **Output directory:** `spectre/`

## Bench reports

- [DROPOUT](DROPOUT_REPORT.md)
- [LINE REG](LINE_REG_REPORT.md)
- [LOAD REG](LOAD_REG_REPORT.md)
- [NOISE](NOISE_REPORT.md)
- [PSRR](PSRR_REPORT.md)
- [STARTUP](STARTUP_REPORT.md)
- [TEMP](TEMP_REPORT.md)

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

## Cross-engine comparison

Peer spread across simulation engines is summarized in [COMPARE_REPORT.md](../COMPARE_REPORT.md) (default **2%** relative tolerance vs Python).

## Combined metrics

### Temp

| Metric | Value |
| --- | --- |
| `peak_error_v` | 0.002048 |
| `source` | spectre |
| `tc1_measured_v_per_c` | 1.024e-05 |
| `tc2_measured_v_per_c2` | 1.2638e-19 |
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
| `psrr_1khz_db` | 100.043 |
| `psrr_dc_db` | 80.0004 |
| `source` | spectre |

### Noise

| Metric | Value |
| --- | --- |
| `en_flicker_1hz_v_per_sqrt_hz` | 1e-07 |
| `en_white_v_per_sqrt_hz` | 1e-08 |
| `flicker_corner_hz` | 100 |
| `integrated_noise_v` | 3.16253e-05 |
| `source` | spectre |

### Startup

| Metric | Value |
| --- | --- |
| `overshoot_v` | 0 |
| `source` | spectre |
| `t_settle_s` | 0.000343172 |
| `vout_final_v` | 1.02498 |

### Dropout

| Metric | Value |
| --- | --- |
| `dropout_v` | 0.9 |
| `source` | spectre |
| `vdd_min_v` | 1.5 |

## Data files

| File | Description |
| --- | --- |
| `vref_metrics.json` | All scalar metrics |
| `*.csv` | Bench sweep data |
| `logs/` | Simulation logs and netlists |
