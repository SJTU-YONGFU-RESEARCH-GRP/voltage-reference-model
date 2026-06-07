# voltage-reference-model

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-green?logo=creativecommons&logoColor=white)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776ab.svg)](https://www.python.org/downloads/)
[![Version](https://img.shields.io/badge/version-0.1.0-blue)](.)

Configurable **voltage reference** behavioral models with Python, ngspice, and Spectre, following the same multi-engine layout as sibling circuit-model packages.

## Features

| Area | What is included |
| --- | --- |
| **Macromodel** | Nominal Vref + TC + line/load regulation + PSRR + noise + startup + dropout |
| **Engines** | `python` (full), `ngspice` (behavioral SPICE), `spectre` (Verilog-A) |
| **Benches** | Temperature, line reg, load reg, PSRR, noise, startup, dropout |
| **Cosim** | Impaired VREF into adc-model, dac-model, comparator-model |

## Installation

```bash
cd voltage-reference-model
./scripts/install_python.sh
source .venv/bin/activate
pytest
```

## Quick start

```bash
# Temperature sweep (Python)
python scripts/run_temp_sweep.py --output-dir outputs/python

# All benches, all engines
./scripts/run_all_simulations.sh --skip-missing
# Open outputs/REPORT.md (figures + metrics) and outputs/COMPARE_REPORT.md

# ADC static cosim with impaired reference
python scripts/cosim/run_adc_vref_cosim.py --ideal-ref
```

## Python API

```python
from vref_model import VrefConfig, simulate_temp_sweep, simulate_psrr, simulate_noise

cfg = VrefConfig(v_nom_v=1.024, tc1_ppm_per_c=10.0)
temp = simulate_temp_sweep(cfg)
psrr = simulate_psrr(cfg)
noise = simulate_noise(cfg)
```

## Project layout

```text
voltage-reference-model/
├── docs/                  # MODEL.md, bench_spec.md, COSIM.md
├── veriloga/              # configurable_vref.va
├── src/vref_model/        # Python package
├── scripts/               # run_*.py, cosim/
├── testbench/             # ngspice / spectre scaffolds
└── tests/
```

Model equations: [docs/MODEL.md](docs/MODEL.md).

## License

CC BY 4.0 — see [LICENSE](LICENSE). Copyright (c) 2026 SJTU-YONGFU-RESEARCH-GRP.
