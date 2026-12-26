#!/usr/bin/env bash
set -euo pipefail
export FLOWRL_DEVICE="${FLOWRL_DEVICE:-cuda:0}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export FLOWRL_PYTHON="${FLOWRL_PYTHON:-$PWD/.venv/bin/python}"
if [[ ! -x "$FLOWRL_PYTHON" ]]; then echo '请先运行 bash install.sh' >&2; exit 1; fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONNOUSERSITE=1
exec "$FLOWRL_PYTHON" -m flowrl "$@"
