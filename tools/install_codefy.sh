#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CF="${FLOWRL_CODEFY_HOME:-$ROOT/vendor/CodefyUI}"
PY="${FLOWRL_PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PY" || ! -f "$CF/backend/pyproject.toml" ]]; then
  echo '请先安装主环境和 CodefyUI 源码，或指定 FLOWRL_PYTHON 和 FLOWRL_CODEFY_HOME。' >&2
  exit 1
fi
# Read dependency spec from this source tree. Keep the existing torch pair,
# including local versions such as +cpu, and run the backend from source.
"$PY" - "$CF/backend/pyproject.toml" <<'PY'
import importlib.metadata as metadata
import subprocess
import sys
try:
    import tomllib
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "tomli>=2"])
    import tomli as tomllib
with open(sys.argv[1], "rb") as f:
    project = tomllib.load(f)["project"]
print("CodefyUI", project["version"], flush=True)
locked = [name + "==" + metadata.version(name) for name in ("torch", "torchvision")]
subprocess.check_call([sys.executable, "-m", "pip", "install", *locked, *project["dependencies"]])
PY
if [[ ! -f "$CF/frontend/dist/index.html" ]]; then
  if ! command -v npx >/dev/null; then
    echo '源码缺少 frontend/dist。请安装 Node.js 22 和 npm 后重试。' >&2
    exit 1
  fi
  (cd "$CF/frontend"; npx --yes pnpm@9.15.0 install --frozen-lockfile; npx --yes pnpm@9.15.0 build)
fi
exec bash "$ROOT/tools/start_codefy.sh" --validate "$ROOT"/codefy/graphs/*.json
