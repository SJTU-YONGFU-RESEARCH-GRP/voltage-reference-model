# Simulator co-simulation

Static and dynamic characterization can propagate impaired reference waveforms into sibling packages **adc-model**, **dac-model**, and **comparator-model**.

## Flow

```mermaid
sequenceDiagram
    participant Vref as vref_model.cosim
    participant Sibling as adc/dac/comparator
    participant Report as COSIM_REPORT.md

    Vref->>Vref: build_vref_waveform(time, vdd, iload, temp)
    Vref->>Sibling: impaired_*_vrefs / static overlay
    Sibling->>Report: INL/DNL or offset metrics vs ideal
```

## CLI

```bash
# ADC static with impaired bandgap reference
python scripts/cosim/run_adc_vref_cosim.py --ideal-ref --output-dir outputs/cosim/adc

# DAC static
python scripts/cosim/run_dac_vref_cosim.py --ideal-ref

# Comparator offset vs drifting vref
python scripts/cosim/run_comparator_vref_cosim.py --tc1-ppm-per-c 50
```

## Dependency layout

Cosim scripts add sibling repos to `PYTHONPATH` via `CIRCUIT_MODEL_ROOT` (defaults to the parent of `voltage-reference-model/`):

```text
circuit-model/
├── adc-model/
├── dac-model/
├── comparator-model/
└── voltage-reference-model/
```

No changes inside sibling packages are required for v1.

## Artifacts

Under `outputs/cosim/{adc,dac,comparator}/`:

- `vref_waveform.csv`
- `*_with_vref.json`
- `COSIM_REPORT.md`

## API

```python
from vref_model.cosim import build_vref_waveform, impaired_adc_vrefs, adc_static_with_vref

wf = build_vref_waveform(cfg, time_s)
refs = impaired_adc_vrefs(wf, bits=10)
metrics = adc_static_with_vref(cfg, bits=10)
```

This replaces the simplified `vref_drift_v_per_s` overlay in dac-model when full reference impairments are needed.
