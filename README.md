# voltage-reference-model

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-green?logo=creativecommons&logoColor=white)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776ab?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Version](https://img.shields.io/badge/version-1.0.2-blue?logo=semver&logoColor=white)](CHANGELOG.md)
[![Verilog-A](https://img.shields.io/badge/HDL-Verilog--A-00599C)](#veriloga-macromodel-family)
[![Simulators](https://img.shields.io/badge/simulators-Python%20%7C%20ngspice%20%7C%20Spectre-blueviolet)](#multi-engine-workflow)
[![Benches](https://img.shields.io/badge/benches-11-orange)](#scripts-and-cli)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](#development)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&logoColor=black)](#development)

**Configurable behavioral macromodels for commercial precision voltage references** (Series bandgap, Buried-Zener, Extended `TEMP`/`TRIM`/`NR`, and adjustable/fixed Shunt) — with **100% zero-replay** parity across Python, native ngspice, and Cadence Spectre Verilog-A.

From a single parameter set you can run **11 characterization benches** (`temp_sweep`, `line_reg`, `load_reg`, `dropout`, `psrr`, `noise`, `startup`, `zout`, `load_step`, `iq_shdn`, and `shunt_iv`), compare all three engines peer-to-peer, and calibrate directly against multi-vendor commercial datasheets. Equations are documented in [docs/MODEL.md](docs/MODEL.md).

- **Repository:** [SJTU-YONGFU-RESEARCH-GRP/voltage-reference-model](https://github.com/SJTU-YONGFU-RESEARCH-GRP/voltage-reference-model)
- **License:** CC BY 4.0 ([LICENSE](LICENSE))
- **Changelog:** [CHANGELOG.md](CHANGELOG.md) (current: `v1.0.2`)
- **Engines:** `python` (analytical/ODE), `ngspice` (native zero-replay SPICE), `spectre` (`veriloga/configurable_vref*.va`, zero-replay `psfascii`)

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
| **Benches** | `run_temp_sweep.py`, `run_line_reg.py`, `run_load_reg.py`, `run_dropout.py`, `run_psrr.py`, `run_noise.py`, `run_startup.py`, `run_zout.py`, `run_load_step.py`, `run_iq_shdn.py`, `run_shunt_iv.py` |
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

## Verilog-A macromodel family

Three backward-compatible Verilog-A modules share unified parameter naming and Spectre `VACOMP-1840` compliance:

- [`veriloga/configurable_vref.va`](veriloga/configurable_vref.va) `(vout, vdd, vss, en)`: 4-pin Series precision reference (`TC1`–`TC6`, `LINE_PSRR_SPLIT_HZ` decoupled DC/AC PSRR, `PSRR_ORDER=1..3`, asymmetric source/sink `LOAD_REG`, smooth `ISC_SRC`/`ISC_SINK`, $C^\infty$ smooth dropout, AC-only `Z_out(s)` with inductive zero, dynamic `EN/SHDN` RC state-machine, `IQ(Vdd,T)` + `IQ_SHDN_A`, thermal hysteresis & LTD, ground-referenced `n_noi` white+flicker+peaking+LP noise).
- [`veriloga/configurable_vref_ext.va`](veriloga/configurable_vref_ext.va) `(vout, vdd, vss, en, trim, temp_out, nr)`: 7-pin commercial extension adding PTAT `TEMP` output, clamped `TRIM` input, and physical `NR` RC noise-reduction pin (`R_NR_OHM` + external `C_NR`).
- [`veriloga/configurable_vref_shunt.va`](veriloga/configurable_vref_shunt.va) `(cathode, anode, ref)`: independent 3-pin adjustable (`TL431`/`TLV431`) and 2-pin fixed (`LM4040`) Shunt reference with $C^\infty$ cathode knee (`I_K_MIN_A`, `V_KNEE_V`, `I_OFF_A`), dynamic impedance `Z_KA(s)`, `ΔV_REF/ΔV_KA`, `I_REF_A`, `TC1`–`TC6`, and noise.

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
| `scripts/run_zout.py` | Closed-loop AC output impedance `\|Z_out(f)\|` (w/ `C_LOAD`/`R_ESR`) |
| `scripts/run_load_step.py` | Transient load-step response (w/ `C_LOAD`/`R_ESR`) |
| `scripts/run_iq_shdn.py` | `IQ(T, Vdd)` and dynamic `EN/SHDN` turn-on/off transient |
| `scripts/run_shunt_iv.py` | Shunt cathode I-V knee & dynamic impedance (`TL431`/`LM4040`) |
| `scripts/run_all_simulations.sh` | Batch all 11 benches across all 3 zero-replay engines |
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

Cross-engine snapshot from [`outputs/COMPARE_REPORT.md`](outputs/COMPARE_REPORT.md) (**12/12 metrics PASS** across all **11 zero-replay benches**, `74/74` pytest):

| Metric | Reference | python | ngspice | spectre | Spread | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `temp.vout_at_t0_v` | `1.02502` | `1.02502` | `1.02502` | `1.02502` | `0` | yes |
| `line.line_reg_v_per_v` | `0.0001` | `0.0001` | `0.0001` | `0.0001` | `6.17e-16` | yes |
| `load.load_reg_v_per_a` | `0.5` | `0.5` | `0.5` | `0.5` | `0` | yes |
| `psrr.psrr_dc_db` | `80.0004` | `80.0004` | `80.0004` | `80.0004` | `0` | yes |
| `noise.flicker_corner_hz` | `99.9981` | `99.9981` | `99.9981` | `99.9981` | `3.29e-5` | yes |
| `startup.t_settle_s` | `0.00034317` | `0.00034317` | `0.000343169` | `0.00034317` | `5.81e-10` | yes |
| `dropout.dropout_v` | `1.31517` | `1.31517` | `1.31517` | `1.31502` | `1.42e-4` | yes |
| `zout.zout_dc_ohm` | `0.5` | `0.5` | `0.5` | `0.5` | `5.55e-17` | yes |
| `load_step.undershoot_v` | `0.0025` | `0.0025` | `0.0025` | `0.0025` | `8.88e-16` | yes |
| `iq_shdn.t_on_s` | `0.000115226` | `0.000115226` | `0.000115108` | `0.000115118` | `1.18e-7` | yes |
| `shunt_iv.vka_at_10ma_v` | `2.49715` | `2.49715` | `2.49715` | `2.49715` | `1.50e-6` | yes |
| `shunt_iv.z_ka_dc_ohm` | `0.218796` | `0.218796` | `0.218796` | `0.218799` | `3.06e-6` | yes |

### Commercial Silicon Calibration Matrix (`datasheet-lab`, `research-calibrate-model v0.15.0`)

| Part | Vendor & Topology | Verilog-A Module | Spectre Parity Gates | Max Parity Error |
| --- | --- | --- | :---: | ---: |
| **REF5025** | TI Precision Series (`2.5 V`) | `configurable_vref.va` | **9/9 PASS** | `0.000045%` |
| **ADR4525** | ADI Ultra-Low-Noise Series (`2.5 V`, asym load reg) | `configurable_vref.va` | **9/9 PASS** | `0.000045%` |
| **REF7025** | TI Ultra-Low-Noise Series (`2.5 V`, EN/`IQ_SHDN`/`Z_out`) | `configurable_vref.va` | **11/11 PASS** | `0.000000%` |
| **LT1021-5** | ADI Buried-Zener Series (`5.0 V`) | `configurable_vref.va` | **9/9 PASS** | `0.000045%` |
| **TL431** | TI Adjustable Shunt (`2.495 V` / `5 V` divider) | `configurable_vref_shunt.va` | **7/7 PASS** | `0.000000%` |

## Simulation plots (`python` vs `ngspice` vs `spectre` overlay)

Generated by `python3 scripts/plot_overlay.py` into `outputs/compare/` (11 overlays including `zout.svg`, `load_step.svg`, `iq_shdn.svg`, and `shunt_iv.svg`).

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

#### Closed-Loop Output Impedance

![VREF Output Impedance](outputs/compare/zout.svg)

#### Load-Step Transient

![VREF Load-Step Transient](outputs/compare/load_step.svg)

#### Dynamic EN/SHDN & Quiescent Current

![VREF Dynamic EN/SHDN Transient](outputs/compare/iq_shdn.svg)

#### Shunt Reference Cathode I-V

![Shunt VREF Cathode I-V](outputs/compare/shunt_iv.svg)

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
│   ├── configurable_vref.va       # 4-pin Series Verilog-A VREF macromodel
│   ├── configurable_vref_ext.va   # 7-pin Extended (TEMP/TRIM/NR) Verilog-A macromodel
│   └── configurable_vref_shunt.va # 3-pin/2-pin Shunt (TL431/LM4040) Verilog-A macromodel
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
