#!/usr/bin/env bash
# Isaac Lab 3.1 worker: opt-in CUDA 12.8 torch and NVIDIA's CUDA 12 Warp.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
dest="${ISAAC_VENV:-$root/.isaac-cuda-venv}"
seed="${PYTHON:-$root/.venv/bin/python}"
if [[ ! -x "$seed" && -z "${PYTHON:-}" ]]; then seed=python3.12; fi
if [[ -e "$dest" && ! -f "$dest/.flowrl-isaac-cu128" ]]; then
  echo "目录已存在且不是本脚本创建的 CUDA 环境，请另设 ISAAC_VENV。没有修改 $dest" >&2
  exit 1
fi
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
unset PYTHONHOME PYTHONPATH
"$seed" - <<'PY'
import platform
import sys
libc, version = platform.libc_ver()
if sys.platform != "linux" or platform.machine() != "x86_64":
    sys.exit("此脚本针对 Linux x86_64。")
if libc != "glibc" or tuple(map(int, version.split(".")[:2])) < (2, 34):
    sys.exit("此 Isaac Lab 组合要求 glibc >= 2.34，请用 Ubuntu 22.04 或 24.04。")
if sys.version_info[:2] != (3, 12):
    sys.exit("请先安装主环境或通过 PYTHON 指定 Python 3.12。")
PY
if [[ ! -f "$dest/.flowrl-isaac-cu128" ]]; then
  mkdir -p -- "$dest"
  touch "$dest/.flowrl-isaac-cu128"
fi
if [[ ! -x "$dest/bin/python" ]]; then "$seed" -m venv "$dest"; fi
py="$dest/bin/python"
"$py" -m pip install 'pip>=24.2'
"$py" -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  'torch==2.11.0+cu128' 'torchvision==0.26.0+cu128'
# Avoid the default Warp wheel with a different CUDA major version.
wheel='warp_lang-1.20.1+cu12-py3-none-manylinux_2_28_x86_64.whl'
hash='14042fd2f40010f0a1a2cc4d1e5458b27612861a23585127ea34c826b822014f'
uri="https://github.com/NVIDIA/warp/releases/download/v1.20.1/$wheel#sha256=$hash"
if [[ -n "${FLOWRL_WARP_WHEEL:-}" ]]; then
  uri="$FLOWRL_WARP_WHEEL"
  if [[ ! -f "$uri" || "$(sha256sum -- "$uri" | cut -d' ' -f1)" != "$hash" ]]; then
    echo "FLOWRL_WARP_WHEEL 路径或 SHA256 不匹配，需要官方 $wheel" >&2
    exit 1
  fi
fi
"$py" -m pip install "$uri"
"$py" -m pip install 'isaaclab[torchrl]==3.1.0' 'torchrl==0.14.1' 'tensordict==0.14.3' 'gymnasium==1.4.0' \
  'torch==2.11.0+cu128' 'torchvision==0.26.0+cu128' 'warp-lang==1.20.1+cu12'
"$py" -m pip check
device="${FLOWRL_ISAAC_DEVICE:-cuda:0}"
if [[ "$device" != cuda && "$device" != cuda:* ]]; then device=cuda:0; fi
FLOWRL_ISAAC_PYTHON="$py" bash "$root/tools/isaac.sh" doctor --device "$device"
printf 'export FLOWRL_ISAAC_PYTHON=%q\nexport FLOWRL_ISAAC_DEVICE=%q\n' "$(cd "$dest" && pwd)/bin/python" "$device"
echo '接着在当前 shell 设置上述两项，运行 FLOWRL_ISAAC_LOCAL_CARTPOLE=1 bash tools/isaac.sh probe'
