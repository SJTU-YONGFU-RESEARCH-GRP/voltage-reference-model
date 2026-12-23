# vref-model — engine comparison

| Metric | Reference | python | ngspice | spectre | Spread | Pass |
| --- | --- | --- | --- | --- | --- | --- |
| `temp.vout_at_t0_v` | 1.02502 | 1.02502 | 1.02502 | 1.02502 | 0 | yes |
| `line.line_reg_v_per_v` | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 6.16735e-16 | yes |
| `load.load_reg_v_per_a` | 0.5 | 0.5 | 0.5 | 0.5 | 0 | yes |
| `psrr.psrr_dc_db` | 80.0004 | 80.0004 | 80.0004 | 80.0004 | 0 | yes |
| `noise.flicker_corner_hz` | 99.9981 | 99.9981 | 99.9981 | 99.9981 | 3.28769e-05 | yes |
| `startup.t_settle_s` | 0.00034317 | 0.00034317 | 0.000343169 | 0.00034317 | 5.80646e-10 | yes |
| `dropout.dropout_v` | 1.31517 | 1.31517 | 1.31517 | 1.31502 | 0.000142289 | yes |

Overall: **PASS**