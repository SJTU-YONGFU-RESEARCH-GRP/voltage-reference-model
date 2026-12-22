# voltage-reference-model

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-green?logo=creativecommons&logoColor=white)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776ab?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Version](https://img.shields.io/badge/version-0.4.0-blue?logo=semver&logoColor=white)](CHANGELOG.md)
[![Verilog-A](https://img.shields.io/badge/HDL-Verilog--A-00599C)](#veriloga-macromodel-configurable_vrefva)
[![Simulators](https://img.shields.io/badge/simulators-Python%20%7C%20ngspice%20%7C%20Spectre-blueviolet)](#multi-engine-workflow)
[![Benches](https://img.shields.io/badge/benches-7-orange)](#scripts-and-cli)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](#development)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&logoColor=black)](#development)

**Configurable behavioral macromodels for precision voltage references** (bandgap / series VREF) — with one shared equation set across Python, ngspice, and Cadence Spectre.

From a single parameter set you can run DC temperature drift (`temp_sweep`, up to 6th-order polynomial), `line_reg`, `load_reg`, `dropout`, `PSRR(f)` (biproper 1st–3rd-order roll-off up to `−60 dB/dec`), output noise (`white + 1/f` on a ground-referenced `n_noi` node), and enable `startup` transient benches; compare engines peer-to-peer; and ship a typed Python API, Verilog-A macromodel, and SPICE/Spectre workflows. Equations are documented in [docs/MODEL.md](docs/MODEL.md).

- **Repository:** [SJTU-YONGFU-RESEARCH-GRP/voltage-reference-model](https://github.com/SJTU-YONGFU-RESEARCH-GRP/voltage-reference-model)
- **License:** CC BY 4.0 ([LICENSE](LICENSE))
- **Changelog:** [CHANGELOG.md](CHANGELOG.md) (current: `v0.4.0`)
- **Engines:** `python` (full macromodel), `ngspice` (behavioral SPICE), `spectre` (`veriloga/configurable_vref.va`)

## Table of contents

- [Why this model?](#why-this-model)
- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Verilog-A macromodel (`configurable_vref.va`)](#veriloga-macromodel-configurable_vrefva)
- [Python API](#python-api)
- [Scripts and CLI](#scripts-and-cli)
- [Multi-engine workflow](#multi-engine-workflow)
- [Simulation results](#simulation-results)
- [Simulation plots (`python` vs `ngspice` vs `spectre` overlay)](#simulation-plots-python-vs-ngspice-vs-spectre-overlay)
- [Co-simulation](#co-simulation)
- [Project layout](#project-layout)
- [Documentation](#documentation)
- [Development](#development)
- [License](#license)

## Why this model?

Precision voltage references are often treated as ideal DC sources during early analog/mixed-signal design — hiding temperature bow drift, finite line/load regulation, high-frequency PSRR roll-off, flicker (`1/f`) noise, dropout limiting, and startup settling until late silicon verification. **`voltage-reference-model`** brings realistic reference behavior into signal-chain and PMIC co-design:

- **Precision signal-chain accuracy budgets:** Quantify how reference initial accuracy, 6th-order temperature drift (`TC1`–`TC6`), thermal noise, and `1/f` noise propagate directly into ADC/DAC ENOB, gain error, and offset drift.
- **Power-integrity coupling:** Capture how upstream DC-DC/LDO switching ripple couples through realistic high-frequency `PSRR(f)` roll-off (`−20` / `−40` / `−60 dB/dec` via strictly biproper `PSRR_ORDER` cascade).
- **Corner & dropout exploration:** Rapidly sweep `-40°C` to `+125°C`, supply headroom (`VDD_MIN_V`, `V_HEADROOM_V`), bidirectional load currents (`±10 mA`), and startup settling (`TAU_START_S`) before committing to transistor-level design.
- **Datasheet-to-Verilog-A continuity:** Calibrate directly against commercial precision references (e.g., TI `REF5025`, `SBOS410O`) and verify peer-to-peer parity in Cadence Spectre.

## Features

| Area | What is included |
| --- | --- |
| **Models** | Trimmed `V_NOM_V`, `TC1`–`TC6` polynomial drift (`$temperature − 273.15 − T0_C`), `LINE_REG`–`LINE6`, `LOAD_REG`–`LOAD6`, dropout clamp (`VDD_MIN_V`, `V_HEADROOM_V`), `analysis("tran")`-gated `TAU_START_S` startup, AC-only biproper `PSRR_ORDER` (`1..3`) feedthrough cascade (zero DC double-counting), ground-referenced `n_noi` voltage noise node |
| **Engines** | `python` (closed-form / numerical), `ngspice` (behavioral SPICE), `spectre` (`veriloga/configurable_vref.va`) |
| **Benches** | `run_temp_sweep.py`, `run_line_reg.py`, `run_load_reg.py`, `run_dropout.py`, `run_psrr.py`, `run_noise.py`, `run_startup.py` |
| **Artifacts** | Per-bench `*_REPORT.md`, CSV sweeps, SVG plots, `vref_metrics.json`, engine-level `REPORT.md`, combined `outputs/REPORT.md` and `outputs/COMPARE_REPORT.md` |
| **Cosim** | Optional impaired-VREF co-simulation scripts (see [docs/COSIM.md](docs/COSIM.md)) |

## Requirements

- **Python** 3.10+ (`numpy`, `matplotlib`, `psf-parser`, `pyyaml` — installed via `pyproject.toml`)
- **Optional:** [ngspice](https://ngspice.sourceforge.io/) 36+ on `PATH`
- **Optional:** Cadence Spectre with Verilog-A (AHDL) support on `PATH` (or `/eda/cadence/SPECTRE241/tools/bin/spectre`)

## Installation

```bash
cd voltage-reference-model
./scripts/install_python.sh
source .venv/bin/activate
```

Or install manually:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Quick start

```bash
pytest
./scripts/run_all_simulations.sh --skip-missing
python3 scripts/compare_engines.py
python3 scripts/plot_overlay.py
```

Open `outputs/REPORT.md` for the combined cross-engine report, or `outputs/COMPARE_REPORT.md` for the pass/fail metric comparison table.

## Verilog-A macromodel (`configurable_vref.va`)

[`veriloga/configurable_vref.va`](veriloga/configurable_vref.va) exposes ports `(vout, vdd, vss, en)`:

- **Temperature:** converts `$temperature` from Kelvin to Celsius (`($temperature - 273.15) - T0_C`).
- **Load current:** senses `iload = -I(vout, vss)` directly on the output branch (correct source sign convention; avoids Spectre rigid-branch loop errors).
- **Startup:** applies `1 - exp(-$abstime / TAU_START_S)` only during `analysis("tran")`, so DC/AC/noise analyses settle at steady state.
- **AC-only PSRR cascade:** unconditional 1st-order biproper `laplace_nd` sections (`PSRR_ORDER = 1..3`) compliant with Spectre `VACOMP-1840`, subtracting `k_line` at DC to prevent double-counting with `v_line_dc`.
- **Noise:** ground-referenced internal electrical node `n_noi` injects `white_noise + flicker_noise` as voltage noise directly in series with `V(vout, vss)`.

## Python API

```python
from vref_model.config import VrefConfig
from vref_model.temp import simulate_temp_sweep
from vref_model.psrr import simulate_psrr
from vref_model.noise import simulate_noise

cfg = VrefConfig(
    v_nom_v=2.5,
    vdd_nom_v=5.0,
    psrr_dc_db=140.0,
    psrr_zero_hz=1.5e3,
    line_pole_hz=1.0e6,
    psrr_order=3,
)
temp_res = simulate_temp_sweep(cfg)
psrr_res = simulate_psrr(cfg)
noise_res = simulate_noise(cfg)
```

## Scripts and CLI

| Script | Purpose |
| --- | --- |
| `scripts/install_python.sh` | Create `.venv` and editable install |
| `scripts/run_temp_sweep.py` | DC output voltage vs temperature (`TC1`–`TC6`) |
| `scripts/run_line_reg.py` | DC line regulation sweep |
| `scripts/run_load_reg.py` | DC load regulation sweep |
| `scripts/run_dropout.py` | Dropout voltage characterization |
| `scripts/run_psrr.py` | PSRR vs frequency |
| `scripts/run_noise.py` | Spot and integrated output noise |
| `scripts/run_startup.py` | Enable startup transient |
| `scripts/run_all_simulations.sh` | Batch all benches across engines |
| `scripts/write_engine_report.py` | Aggregate `REPORT.md` for an engine |
| `scripts/compare_engines.py` | Cross-engine spread on `vref_metrics.json` |
| `scripts/plot_overlay.py` | Generate 3-engine SVG overlays into `outputs/compare/` |

## Multi-engine workflow

```text
  docs/MODEL.md (equations)
        │
        ├── Python (src/vref_model/)
        ├── ngspice (src/vref_model/ngspice_engine.py)
        └── Spectre (veriloga/configurable_vref.va + src/vref_model/spectre_engine.py)
        │
        ▼
  scripts/run_*.py  →  outputs/<engine>/  →  outputs/REPORT.md & outputs/compare/*.svg
```

## Simulation results

Cross-engine snapshot from [`outputs/COMPARE_REPORT.md`](outputs/COMPARE_REPORT.md) (**7/7 PASS**, `Spread = 0` across all metrics):

| Metric | Reference | python | ngspice | spectre | Spread | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `temp.vout_at_t0_v` | `1.02502` | `1.02502` | `1.02502` | `1.02502` | `0` | yes |
| `line.line_reg_v_per_v` | `0.0001` | `0.0001` | `0.0001` | `0.0001` | `0` | yes |
| `load.load_reg_v_per_a` | `0.5` | `0.5` | `0.5` | `0.5` | `0` | yes |
| `psrr.psrr_dc_db` | `80.0004` | `80.0004` | `80.0004` | `80.0004` | `0` | yes |
| `noise.flicker_corner_hz` | `100` | `100` | `100` | `100` | `0` | yes |
| `startup.t_settle_s` | `0.000343172` | `0.000343172` | `0.000343172` | `0.000343172` | `0` | yes |
| `dropout.dropout_v` | `0.9` | `0.9` | `0.9` | `0.9` | `0` | yes |

> **Hardware Calibration:** Calibrated against TI **REF5025** (`SBOS410O`, Rev O) in `datasheet-lab/calibrations/ref5025/` with **`≤ 0.000105%`** max Python ↔ Spectre Verilog-A parity across all 7 benches (`tempco`, `psrr` with `PSRR_ORDER=3`, `noise`, `startup`, `line_reg`, `load_reg`, `dropout`).

## Simulation plots (`python` vs `ngspice` vs `spectre` overlay)

Generated by `python3 scripts/plot_overlay.py` into `outputs/compare/`.

#### Temperature Sweep (`Vout` vs Temperature)

![VREF Temperature Sweep](outputs/compare/temp_sweep.svg)

#### Line Regulation

![VREF Line Regulation](outputs/compare/line_reg.svg)

#### Load Regulation

![VREF Load Regulation](outputs/compare/load_reg.svg)

#### Dropout Voltage

![VREF Dropout](outputs/compare/dropout.svg)

#### PSRR vs Frequency

![VREF PSRR](outputs/compare/psrr.svg)

#### Output Noise Spectrum

![VREF Noise Spectrum](outputs/compare/noise_spectrum.svg)

#### Enable Startup Transient

![VREF Startup Transient](outputs/compare/startup.svg)

## Co-simulation

See [docs/COSIM.md](docs/COSIM.md) and `scripts/cosim/` for impaired-VREF co-simulation workflows with downstream ADC and signal-chain models.

## Project layout

```text
voltage-reference-model/
├── CHANGELOG.md
├── LICENSE
├── README.md
├── pyproject.toml
├── docs/
│   ├── MODEL.md               # Equations (authoritative)
│   └── COSIM.md               # Co-simulation workflows
├── veriloga/
│   └── configurable_vref.va   # Verilog-A VREF macromodel
├── src/vref_model/            # Python package
├── testbench/
│   ├── ngspice/               # SPICE netlist notes
│   └── spectre/               # Spectre deck notes
├── scripts/                   # Benches, batch runner, compare, plot_overlay
├── tests/                     # pytest suite
└── outputs/                   # Generated reports, SVGs, compare overlays, JSON metrics
```

## Documentation

| Document | Purpose |
| --- | --- |
| [CHANGELOG.md](CHANGELOG.md) | Version history |
| [docs/MODEL.md](docs/MODEL.md) | Macromodel equations: DC, TC, line/load reg, dropout, PSRR, noise, startup |
| [docs/COSIM.md](docs/COSIM.md) | Impaired-VREF co-simulation workflows |
| [testbench/ngspice/README.md](testbench/ngspice/README.md) | ngspice notes |
| [testbench/spectre/README.md](testbench/spectre/README.md) | Spectre notes |

## Development

```bash
source .venv/bin/activate
pytest -q
ruff check src tests scripts
```

## License

This work is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [LICENSE](LICENSE) for the deed notice.

Copyright (c) 2026 SJTU-YONGFU-RESEARCH-GRP.
