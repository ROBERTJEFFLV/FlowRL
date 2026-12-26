#!/usr/bin/env bash
# Optional. Creates an independent CPU-only Lab environment. No system packages.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
dest="${ISAAC_VENV:-$root/.isaac-venv}"
seed="${PYTHON:-$root/.venv/bin/python}"
if [[ ! -x "$seed" && -z "${PYTHON:-}" ]]; then seed=python3.12; fi
if [[ -e "$dest" && ! -f "$dest/.flowrl-isaac-cpu" ]]; then
  echo "目录已存在且不是本脚本创建的虚拟环境，请另设 ISAAC_VENV。没有修改 $dest" >&2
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
    sys.exit("本组 Isaac Lab 依赖要求 glibc >= 2.34。Ubuntu 20.04 请使用较新的容器或系统。")
if sys.version_info[:2] != (3, 12):
    sys.exit("请先运行安装脚本或用 PYTHON 指向 Python 3.12。")
PY
if [[ ! -f "$dest/.flowrl-isaac-cpu" ]]; then
  mkdir -p -- "$dest"
  touch "$dest/.flowrl-isaac-cpu"
fi
if [[ ! -x "$dest/bin/python" ]]; then "$seed" -m venv "$dest"; fi
py="$dest/bin/python"
"$py" -m pip install --upgrade 'pip>=24.2'
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu' 'torchvision==0.26.0+cpu'
"$py" -m pip install 'isaaclab[torchrl]==3.1.0' 'torchrl==0.14.1' 'tensordict==0.14.3' 'gymnasium==1.4.0'
"$py" -m pip check
FLOWRL_ISAAC_PYTHON="$py" bash "$root/tools/isaac.sh" doctor
printf 'export FLOWRL_ISAAC_PYTHON=%q\n' "$(cd "$dest" && pwd)/bin/python"
echo '进一步验证本地场景请设置 FLOWRL_ISAAC_LOCAL_CARTPOLE=1 并运行 bash tools/isaac.sh probe。'
