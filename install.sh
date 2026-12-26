#!/usr/bin/env bash
# Ubuntu x86_64, keeps the system interpreter untouched.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
ROOT="$PWD"
case "${1:-}" in
  ''|--core-only) ;;
  *) echo '用法 bash install.sh [--core-only]' >&2; exit 2 ;;
esac
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
  echo '此安装脚本面向 Linux x86_64。其他平台请自行选择对应 PyTorch 构建。' >&2; exit 1
fi
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
unset PYTHONHOME PYTHONPATH
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export FLOWRL_DEVICE="${FLOWRL_DEVICE:-cuda:0}"
PY="$ROOT/.venv/bin/python"
if [[ -e "$ROOT/.venv" && ! -f "$ROOT/.venv/.flowrl-cu128" ]]; then
  echo "发现其他虚拟环境。请在新目录解压 CUDA 版，以保留原有环境。" >&2; exit 1
fi
mkdir -p "$ROOT/.venv"
touch "$ROOT/.venv/.flowrl-cu128"
is312() {
  "$1" -c 'import sys; assert sys.version_info[:2] == (3,12)' >/dev/null 2>&1
}
if [[ ! -x "$PY" ]]; then
  python_bin="${PYTHON:-python3.12}"
  if [[ -n "${PYTHON:-}" ]] && ! is312 "$python_bin"; then
    echo 'PYTHON 需要指向 Python 3.12 解释器。' >&2; exit 1
  fi
  if is312 "$python_bin" && "$python_bin" -m venv "$ROOT/.venv"; then
    :
  else
    uv_bin="$(command -v uv || true)"
    if [[ -z "$uv_bin" ]]; then
      uv_bin="$ROOT/.tools/bin/uv"
      if [[ ! -x "$uv_bin" ]]; then
        if ! python3 -m pip --version >/dev/null 2>&1; then
          echo '请先安装 python3-pip 和 ca-certificates 或自行准备 uv、Python 3.12 + venv。' >&2; exit 1
        fi
        python3 -m pip install --target "$ROOT/.tools" --upgrade 'uv==0.8.22'
      fi
    fi
    export UV_PYTHON_INSTALL_DIR="$ROOT/.tools/python"
    "$uv_bin" venv --allow-existing --seed --python "${PYTHON:-3.12}" "$ROOT/.venv"
  fi
fi
if ! is312 "$PY"; then
  echo '项目 .venv 已存在且版本不同，请在新目录解压本包。' >&2; exit 1
fi
"$PY" -m pip install 'pip>=24.2'
index="https://download.pytorch.org/whl/cu128"
"$PY" -m pip install --index-url "$index" 'torch==2.11.0+cu128' 'torchvision==0.26.0+cu128'
"$PY" -m pip install -r requirements.txt
export FLOWRL_PYTHON="$PY"
if [[ "${1:-}" != '--core-only' ]]; then
  bash tools/install_codefy.sh
fi
"$PY" -m pip check
"$PY" -m flowrl doctor
"$PY" -m flowrl preview --output "$ROOT/runs/install" > "$ROOT/.install-preview.json"
echo 'MuJoCo 单步验证通过。用 bash verify.sh --cuda 检查 GPU 参数更新。'
if [[ "${1:-}" != '--core-only' ]]; then echo '打开编辑器请执行 bash start.sh'; fi
