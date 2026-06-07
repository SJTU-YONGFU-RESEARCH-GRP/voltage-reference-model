# vref-model — engine comparison

| Metric | Reference | python | ngspice | spectre | Spread | Pass |
| --- | --- | --- | --- | --- | --- | --- |
| `temp.vout_at_t0_v` | 1.02502 | 1.02502 | 1.02502 | 1.02502 | 0 | yes |
| `line.line_reg_v_per_v` | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0 | yes |
| `load.load_reg_v_per_a` | 0.5 | 0.5 | 0.5 | 0.5 | 0 | yes |
| `psrr.psrr_dc_db` | 80.0004 | 80.0004 | 80.0004 | 80.0004 | 0 | yes |
| `noise.flicker_corner_hz` | 100 | 100 | 100 | 100 | 0 | yes |
| `startup.t_settle_s` | 0.000343172 | 0.000343172 | 0.000343172 | 0.000343172 | 0 | yes |
| `dropout.dropout_v` | 0.9 | 0.9 | 0.9 | 0.9 | 0 | yes |

Overall: **PASS**