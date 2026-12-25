# vref-model — engine comparison

| Metric | Reference | python | ngspice | spectre | Spread | Pass |
| --- | --- | --- | --- | --- | --- | --- |
| `temp.vout_at_t0_v` | 1.02502 | 1.02502 | 1.02502 | 1.02502 | 0 | yes |
| `line.line_reg_v_per_v` | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 6.16735e-16 | yes |
| `load.load_reg_v_per_a` | 0.5 | 0.5 | 0.5 | 0.5 | 0 | yes |
| `psrr.psrr_dc_db` | 80 | 80 | 80 | 80 | 0 | yes |
| `psrr.psrr_1hz_db` | 80.0004 | 80.0004 | 80.0004 | 80.0004 | 0 | yes |
| `noise.flicker_corner_hz` | 99.9981 | 99.9981 | 99.9981 | 99.9981 | 3.28769e-05 | yes |
| `startup.t_settle_s` | 0.000345388 | 0.000345388 | 0.000345387 | 0.000345388 | 6.59499e-10 | yes |
| `dropout.dropout_v` | 1.31517 | 1.31517 | 1.31517 | 1.31502 | 0.000142289 | yes |
| `zout.zout_dc_ohm` | 0.5 | 0.5 | 0.5 | 0.5 | 5.55112e-17 | yes |
| `load_step.undershoot_v` | 0.0025 | 0.0025 | 0.0025 | 0.0025 | 8.88178e-16 | yes |
| `iq_shdn.t_on_s` | 0.000115226 | 0.000115226 | 0.000115108 | 0.000115118 | 1.18085e-07 | yes |
| `shunt_iv.vka_at_10ma_v` | 2.49715 | 2.49715 | 2.49715 | 2.49715 | 1.49971e-06 | yes |
| `shunt_iv.z_ka_dc_ohm` | 0.218796 | 0.218796 | 0.218796 | 0.218799 | 3.05855e-06 | yes |

Overall: **PASS**