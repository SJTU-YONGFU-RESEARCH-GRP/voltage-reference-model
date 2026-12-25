#!/usr/bin/env bash
# Run all vref-model benches for python, ngspice, and spectre engines.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/outputs}"
SKIP_MISSING=0

BENCH_SCRIPTS=(
    run_temp_sweep.py
    run_line_reg.py
    run_load_reg.py
    run_psrr.py
    run_noise.py
    run_startup.py
    run_dropout.py
    run_zout.py
    run_load_step.py
    run_iq_shdn.py
    run_shunt_iv.py
)

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Run all voltage reference benches for each engine under:
  \${OUTPUT_ROOT}/{python,ngspice,spectre}/

Options:
  --output-root DIR   Base output directory (default: ${ROOT_DIR}/outputs).
  --skip-missing      Skip ngspice/spectre when binaries are absent.
  -h, --help          Show this message.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
        --skip-missing) SKIP_MISSING=1; shift ;;
        -h | --help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done

cd "${ROOT_DIR}"

if [[ -z "${LM_LICENSE_FILE:-}" && -f /eda/cadence/license.dat ]]; then
    export LM_LICENSE_FILE=/eda/cadence/license.dat
fi

if [[ -f "${ROOT_DIR}/.venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${ROOT_DIR}/.venv/bin/activate"
fi

PYTHON="${PYTHON:-${ROOT_DIR}/.venv/bin/python}"
if [[ ! -x "${PYTHON}" ]]; then
    PYTHON="python3"
fi

run_engine() {
    local engine="$1"
    local out="${OUTPUT_ROOT}/${engine}"

    if [[ "${engine}" != "python" ]]; then
        if [[ "${SKIP_MISSING}" -eq 1 ]]; then
            if [[ "${engine}" == "ngspice" ]] && ! command -v ngspice >/dev/null 2>&1; then
                echo "Skipping ngspice — not on PATH."
                return 0
            fi
            if [[ "${engine}" == "spectre" ]] && ! command -v spectre >/dev/null 2>&1 \
                && [[ ! -x /eda/cadence/SPECTRE241/tools/bin/spectre ]]; then
                echo "Skipping spectre — not on PATH."
                return 0
            fi
        fi
    fi

    echo "=== Engine: ${engine} ==="
    for script in "${BENCH_SCRIPTS[@]}"; do
        if ! "${PYTHON}" "scripts/${script}" --simulator "${engine}" --output-dir "${out}"; then
            if [[ "${SKIP_MISSING}" -eq 1 ]]; then
                echo "Warning: ${script} failed for ${engine}" >&2
            else
                return 1
            fi
        fi
    done
    "${PYTHON}" scripts/write_engine_report.py --output-dir "${out}" --simulator "${engine}" --output-root "${OUTPUT_ROOT}"
}

for engine in python ngspice spectre; do
    run_engine "${engine}"
done

echo "=== Engine comparison ==="
"${PYTHON}" scripts/compare_engines.py --output-root "${OUTPUT_ROOT}" --check-parity

echo "=== Overlay plots ==="
"${PYTHON}" scripts/plot_overlay.py

echo "Done. See ${OUTPUT_ROOT}/REPORT.md and ${OUTPUT_ROOT}/COMPARE_REPORT.md"
