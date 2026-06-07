# voltage-reference-model

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-green?logo=creativecommons&logoColor=white)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776ab.svg)](https://www.python.org/downloads/)
[![Version](https://img.shields.io/badge/version-0.1.0-blue?logo=semver&logoColor=white)](https://github.com/SJTU-YONGFU-RESEARCH-GRP/voltage-reference-model)

**voltage-reference-model** provides a configurable **voltage reference** (bandgap / VREF) behavioral macromodel with matching testbenches in Python, ngspice, and Cadence Spectre. One unified equation set—nominal output, temperature coefficient, line and load regulation, PSRR, output noise, enable startup, and dropout—drives all three engines so you can sweep the same corners without rebuilding transistor-level schematics.

Each engine implements the macromodel documented in [docs/MODEL.md](docs/MODEL.md). Batch scripts run seven standard benches, write CSV/SVG artifacts and `vref_metrics.json` under `outputs/`, and `scripts/compare_engines.py` checks cross-engine agreement against the Python reference. The installable `vref-model` package exposes the same configuration and simulation API used by the CLI benches.

**Repository:** [SJTU-YONGFU-RESEARCH-GRP/voltage-reference-model](https://github.com/SJTU-YONGFU-RESEARCH-GRP/voltage-reference-model)

- **Package**: `vref-model` (installable from `pyproject.toml`)
- **Engines**: `python` (full macromodel), `ngspice` (behavioral SPICE), `spectre` (Verilog-A)
- **Entry points**: `scripts/run_*.py`, `scripts/run_all_simulations.sh`, `scripts/cosim/`
- **License**: CC BY 4.0 (see [LICENSE](LICENSE))

## Features

| Area | What is included |
| --- | --- |
| **Macromodel** | Nominal Vref + TC + line/load regulation + PSRR + noise + startup + dropout |
| **Engines** | `python` (full), `ngspice` (behavioral SPICE), `spectre` (Verilog-A) |
| **Benches** | Temperature, line reg, load reg, PSRR, noise, startup, dropout |
| **Cosim** | Optional impaired-VREF co-simulation scripts (see [docs/COSIM.md](docs/COSIM.md)) |

## Table of contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
  - [Set up the environment](#set-up-the-environment)
  - [Run a single bench](#run-a-single-bench)
  - [Run all benches and compare engines](#run-all-benches-and-compare-engines)
  - [Co-simulation](#co-simulation)
- [Python API](#python-api)
- [CLI and script reference](#cli-and-script-reference)
- [Evaluation and baselines](#evaluation-and-baselines)
- [Benchmark figures](#benchmark-figures)
- [Project layout](#project-layout)
- [Development](#development)
- [References](#references)
- [License](#license)

## Requirements

- **Python** 3.10 or newer
- **Runtime dependencies** (via `pyproject.toml`): `numpy`, `matplotlib`, `pyyaml`, `psf-parser`
- **Optional simulators** (for `ngspice` / `spectre` engines):
  - [ngspice](http://ngspice.sourceforge.net/) on `PATH`
  - Cadence Spectre on `PATH`, or `/eda/cadence/SPECTRE241/tools/bin/spectre`
- **Co-simulation** (optional): external model packages under `CIRCUIT_MODEL_ROOT` (see [docs/COSIM.md](docs/COSIM.md))

## Installation

```bash
git clone https://github.com/SJTU-YONGFU-RESEARCH-GRP/voltage-reference-model.git
cd voltage-reference-model
./scripts/install_python.sh
source .venv/bin/activate
```

Editable install with dev tools (`pytest`, `ruff`):

```bash
./scripts/install_python.sh --dev
```

Runtime-only install:

```bash
./scripts/install_python.sh --no-dev
```

## Quick start

### Set up the environment

```bash
./scripts/install_python.sh
source .venv/bin/activate
pytest
```

### Run a single bench

```bash
# Temperature sweep (Python engine)
python scripts/run_temp_sweep.py --output-dir outputs/python

# Same bench via ngspice or spectre when installed
python scripts/run_temp_sweep.py --simulator ngspice --output-dir outputs/ngspice
python scripts/run_temp_sweep.py --simulator spectre --output-dir outputs/spectre
```

Common macromodel overrides (shared by all `run_*.py` benches):

```bash
python scripts/run_line_reg.py \
  --v-nom-v 1.024 \
  --tc1-ppm-per-c 10 \
  --psrr-dc-db 80 \
  --output-dir outputs/python
```

### Run all benches and compare engines

```bash
./scripts/run_all_simulations.sh --skip-missing
```

This runs seven benches for each available engine under `outputs/{python,ngspice,spectre}/`, then writes:

- `outputs/REPORT.md` — per-engine figures and metrics index
- `outputs/COMPARE_REPORT.md` — cross-engine spread vs the Python reference (2% relative tolerance by default)

### Co-simulation

Requires optional external packages on `PYTHONPATH` (see [docs/COSIM.md](docs/COSIM.md)):

```bash
# ADC static with impaired bandgap reference
python scripts/cosim/run_adc_vref_cosim.py --ideal-ref

# DAC static
python scripts/cosim/run_dac_vref_cosim.py --ideal-ref

# Comparator offset vs drifting reference
python scripts/cosim/run_comparator_vref_cosim.py --tc1-ppm-per-c 50
```

| Variable | Purpose |
| --- | --- |
| `CIRCUIT_MODEL_ROOT` | Root directory for optional co-simulation model packages |
| `LM_LICENSE_FILE` | Spectre license file (auto-set from `/eda/cadence/license.dat` when present) |

## Python API

```python
from vref_model import VrefConfig, simulate_temp_sweep, simulate_psrr, simulate_noise

cfg = VrefConfig(v_nom_v=1.024, tc1_ppm_per_c=10.0)
temp = simulate_temp_sweep(cfg)
psrr = simulate_psrr(cfg)
noise = simulate_noise(cfg)
```

Model equations and port definitions: [docs/MODEL.md](docs/MODEL.md).

## CLI and script reference

| Script | Purpose |
| --- | --- |
| `scripts/install_python.sh` | Create `.venv` and `pip install -e .[dev]` |
| `scripts/run_temp_sweep.py` | Temperature coefficient vs temperature |
| `scripts/run_line_reg.py` | DC line regulation |
| `scripts/run_load_reg.py` | DC load regulation |
| `scripts/run_psrr.py` | AC PSRR vs frequency |
| `scripts/run_noise.py` | Output noise spectrum |
| `scripts/run_startup.py` | Enable startup transient |
| `scripts/run_dropout.py` | Dropout voltage sweep |
| `scripts/run_all_simulations.sh` | Batch all benches for all engines |
| `scripts/write_engine_report.py` | Regenerate per-engine `REPORT.md` from artifacts |
| `scripts/compare_engines.py` | Build `outputs/COMPARE_REPORT.md` |
| `scripts/cosim/run_adc_vref_cosim.py` | ADC static cosim with impaired VREF |
| `scripts/cosim/run_dac_vref_cosim.py` | DAC static cosim |
| `scripts/cosim/run_comparator_vref_cosim.py` | Comparator offset vs VREF drift |

Bench definitions, output filenames, and `vref_metrics.json` schema: [docs/bench_spec.md](docs/bench_spec.md).

## Evaluation and baselines

Default macromodel parameters produce the following Python-engine metrics (see `outputs/python/vref_metrics.json`):

| Section | Key metric | Default value |
| --- | --- | --- |
| `temp` | `vout_at_t0_v` | 1.025 V |
| `line` | `line_reg_v_per_v` | 1.0e-4 V/V |
| `load` | `load_reg_v_per_a` | 0.5 V/A |
| `psrr` | `psrr_dc_db` | 80 dB |
| `noise` | `flicker_corner_hz` | 100 Hz |
| `startup` | `t_settle_s` | ~0.34 ms |
| `dropout` | `dropout_v` | 0.9 V |

Cross-engine agreement is checked by `scripts/compare_engines.py`. With default parameters, all engines **PASS** (see `outputs/COMPARE_REPORT.md`). Optional documentation targets live in [docs/golden_metrics.yaml](docs/golden_metrics.yaml).

## Benchmark figures

Sample Python-engine plots (regenerate with `./scripts/run_all_simulations.sh`):

<table>
  <tr>
    <td align="center">
      <img src="outputs/python/temp_sweep.svg" alt="Temperature coefficient" width="260"/>
      <br/><code>outputs/python/temp_sweep.svg</code>
    </td>
    <td align="center">
      <img src="outputs/python/psrr.svg" alt="PSRR vs frequency" width="260"/>
      <br/><code>outputs/python/psrr.svg</code>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="outputs/python/startup_waveform.svg" alt="Startup transient" width="260"/>
      <br/><code>outputs/python/startup_waveform.svg</code>
    </td>
    <td align="center">
      <img src="outputs/python/dropout_sweep.svg" alt="Dropout voltage" width="260"/>
      <br/><code>outputs/python/dropout_sweep.svg</code>
    </td>
  </tr>
</table>

## Project layout

```text
voltage-reference-model/
├── docs/                      # MODEL.md, bench_spec.md, COSIM.md, golden_metrics.yaml
├── veriloga/
│   └── configurable_vref.va   # Spectre Verilog-A macromodel
├── src/vref_model/            # Python package (core, benches, engines, cosim)
├── scripts/
│   ├── install_python.sh
│   ├── run_*.py               # Per-bench CLIs
│   ├── run_all_simulations.sh
│   ├── compare_engines.py
│   ├── write_engine_report.py
│   └── cosim/                 # adc / dac / comparator integration
├── testbench/
│   ├── ngspice/README.md
│   └── spectre/README.md
├── outputs/                   # Generated CSV, SVG, REPORT.md (checked in for reference)
└── tests/                     # pytest suite
```

## Development

```bash
source .venv/bin/activate
pytest
ruff check .
```

Test modules: `test_core.py`, `test_benches.py`, `test_engines.py`, `test_cosim.py`, `test_report.py`.

## References

- [docs/MODEL.md](docs/MODEL.md) — unified macromodel equations and Python API
- [docs/bench_spec.md](docs/bench_spec.md) — bench definitions and metrics schema
- [docs/COSIM.md](docs/COSIM.md) — optional co-simulation integration
- [testbench/ngspice/README.md](testbench/ngspice/README.md) — ngspice netlist rendering
- [testbench/spectre/README.md](testbench/spectre/README.md) — Spectre Verilog-A usage

## License

This project is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [LICENSE](LICENSE).

Copyright (c) 2026 SJTU-YONGFU-RESEARCH-GRP.
