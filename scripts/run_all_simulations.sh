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

RAN_ENGINES=()

has_engine_binary() {
    local engine="$1"
    if [[ "${engine}" == "python" ]]; then
        return 0
    elif [[ "${engine}" == "ngspice" ]]; then
        command -v ngspice >/dev/null 2>&1 || command -v ngspice-shared >/dev/null 2>&1
        return $?
    elif [[ "${engine}" == "spectre" ]]; then
        command -v spectre >/dev/null 2>&1 \
            || [[ -x /eda/cadence/SPECTRE241/tools/bin/spectre ]] \
            || [[ -x /eda/cadence/SPECTRE231/tools/bin/spectre ]]
        return $?
    fi
    return 1
}

run_engine() {
    local engine="$1"
    local out="${OUTPUT_ROOT}/${engine}"

    if [[ "${engine}" != "python" ]]; then
        if ! has_engine_binary "${engine}"; then
            if [[ "${SKIP_MISSING}" -eq 1 ]]; then
                echo "Skipping ${engine} — binary not found."
                return 0
            else
                echo "Error: ${engine} binary not found." >&2
                return 1
            fi
        fi
    fi

    echo "=== Engine: ${engine} ==="
    for script in "${BENCH_SCRIPTS[@]}"; do
        "${PYTHON}" "scripts/${script}" --simulator "${engine}" --output-dir "${out}"
    done
    "${PYTHON}" scripts/write_engine_report.py --output-dir "${out}" --simulator "${engine}" --output-root "${OUTPUT_ROOT}"
    RAN_ENGINES+=("${engine}")
}

for engine in python ngspice spectre; do
    run_engine "${engine}"
done

ENGINES_CSV="$(IFS=,; echo "${RAN_ENGINES[*]}")"

echo "=== Engine comparison (${ENGINES_CSV}) ==="
"${PYTHON}" scripts/compare_engines.py --output-root "${OUTPUT_ROOT}" --engines "${ENGINES_CSV}" --check-parity

echo "=== Overlay plots ==="
"${PYTHON}" scripts/plot_overlay.py --output-root "${OUTPUT_ROOT}"

echo "Done. See ${OUTPUT_ROOT}/REPORT.md and ${OUTPUT_ROOT}/COMPARE_REPORT.md"
