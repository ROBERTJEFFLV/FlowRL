#!/usr/bin/env bash
# Use an existing Isaac Lab interpreter, without modifying either environment.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
python_bin="${FLOWRL_ISAAC_PYTHON:-${ISAAC_PYTHON:-}}"
device="${FLOWRL_ISAAC_DEVICE:-}"
args=("$@")
for ((i=1; i<${#args[@]}; i++)); do
  case "${args[i]}" in
    --device) device="${args[i+1]:-}" ;;
    --device=*) device="${args[i]#*=}" ;;
  esac
done
if [[ -z "$python_bin" ]]; then
  if [[ "$device" == cuda* && -x "$root/.isaac-cuda-venv/bin/python" ]]; then
    python_bin="$root/.isaac-cuda-venv/bin/python"
  elif [[ -x "$root/.isaac-venv/bin/python" ]]; then
    python_bin="$root/.isaac-venv/bin/python"
  else
    python_bin=python3
  fi
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
case "${1:-}" in
  doctor|probe|baseline) exec "$python_bin" -m flowrl.isaac "$@" ;;
  preview|train|eval)
    defaults=(--env-id Isaac-Cartpole --obs-key policy)
    for arg in "$@"; do
      case "$arg" in --config|--config=*) defaults=() ;; esac
    done
    if [[ -n "${FLOWRL_ISAAC_DEVICE:-}" ]]; then defaults+=(--device "$FLOWRL_ISAAC_DEVICE"); fi
    exec "$python_bin" -m flowrl --backend isaac "${defaults[@]}" "$@" ;;
  *) echo 'Use tools/isaac.sh {doctor|probe|baseline|preview|train|eval} [args...] as described in ISAAC.md.' >&2
     exit 2 ;;
esac
