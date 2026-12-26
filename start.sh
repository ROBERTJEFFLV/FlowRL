#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export FLOWRL_PYTHON="${FLOWRL_PYTHON:-$PWD/.venv/bin/python}"
if [[ ! -x "$FLOWRL_PYTHON" ]]; then echo '请先运行 bash install.sh' >&2; exit 1; fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONNOUSERSITE=1
exec bash tools/start_codefy.sh "$@"
