#!/usr/bin/env bash
set -euo pipefail
export FLOWRL_DEVICE="${FLOWRL_DEVICE:-cuda:0}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CF="${FLOWRL_CODEFY_HOME:-$ROOT/vendor/CodefyUI}"
PY="${FLOWRL_PYTHON:-$ROOT/.venv/bin/python}"
DATA="${FLOWRL_CODEFY_DATA:-$ROOT/.codefyui}"
if [[ ! -x "$PY" || ! -f "$CF/backend/app/main.py" ]]; then
  echo '请先运行安装脚本。也可以设置 FLOWRL_CODEFY_HOME 与 FLOWRL_PYTHON 的绝对路径。' >&2
  exit 1
fi
export PYTHONPATH="$ROOT:$CF/backend${PYTHONPATH:+:$PYTHONPATH}"
# Keep the tiny demonstration networks responsive on large CPU hosts.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export FLOWRL_ORIGIN_TAGS=1
export FLOWRL_EDITOR=1
export CODEFYUI_USER_DATA_DIR="$DATA"
export CODEFYUI_DEFAULT_PROJECT=false
export CODEFYUI_CUSTOM_NODES_DIR="$ROOT/codefy/nodes"
export CODEFYUI_SKILLS_EXTRA_DIRS="$ROOT/codefy/skills"
# Only a fallback. Explicit *_DIR pins would also redirect *named* projects.
export CODEFYUI_FLAT_DATA_DIR="$DATA"
export CODEFYUI_DB_PATH="$DATA/codefyui.db"
export CODEFYUI_DATA_FILES_DIR="$DATA/files"
export CODEFYUI_USER_PRESETS_DIR="$DATA/presets"
mkdir -p "$DATA"/{graphs,models,images,media,files,presets}
case "${1:-}" in
  --validate|--agent-check|--run) exec "$PY" -m codefy.runner "$@" ;;
  --test) export FLOWRL_DEVICE=cpu; exec "$PY" -m unittest discover -s "$ROOT/tests" -p test_codefy.py -v ;;
  '') ;;
  *) echo '用法  bash tools/start_codefy.sh [--validate GRAPH... | --agent-check GRAPH | --run GRAPH | --test]' >&2; exit 2 ;;
esac
if [[ ! -f "$CF/frontend/dist/index.html" ]]; then
  echo '前端尚未构建，请先运行 bash tools/install_codefy.sh' >&2
  exit 1
fi
cd "$ROOT"
"$PY" -m flowrl doctor --device "$FLOWRL_DEVICE"
if [[ -x "$ROOT/.isaac-cuda-venv/bin/python" ]]; then
  export FLOWRL_ISAAC_PYTHON="${FLOWRL_ISAAC_PYTHON:-${ISAAC_PYTHON:-$ROOT/.isaac-cuda-venv/bin/python}}"
fi
# CodefyUI lists modified files first. Seed 01_preview last, never overwrite edits.
graphs=("$ROOT"/codefy/graphs/*.json)
for ((i=${#graphs[@]}-1; i>=0; i--)); do
  target="$DATA/graphs/$(basename -- "${graphs[i]}")"
  if [[ ! -e "$target" ]]; then cp -- "${graphs[i]}" "$target"; fi
done
PORT="${PORT:-8000}"
export CODEFYUI_PORT="$PORT" CODEFYUI_HOST=127.0.0.1
echo "本地地址 http://127.0.0.1:$PORT/    打开 Graphs → 01_preview → Run"
echo "请只运行可信的图和 Python 节点。"
exec "$PY" -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT"
