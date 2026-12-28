#!/usr/bin/env bash
# Run local checks without touching the editor's saved graphs or user experiments.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export FLOWRL_PYTHON="${FLOWRL_PYTHON:-$PWD/.venv/bin/python}"
if [[ ! -x "$FLOWRL_PYTHON" ]]; then echo '请先运行 bash install.sh' >&2; exit 1; fi
sandbox="$(mktemp -d)"
trap 'rm -rf -- "$sandbox"' EXIT
export FLOWRL_CODEFY_DATA="$sandbox/user"
export PYTHONNOUSERSITE=1
case "${1:-}" in
  --mcp)
    sdk="${FLOWRL_MCP_PYTHON:-$PWD/.venv-mcp/bin/python}"
    if [[ ! -x "$sdk" ]]; then echo '请先按 docs/mcp.md 安装 MCP 依赖' >&2; exit 1; fi
    "$sdk" -c 'import mcp, optuna'
    FLOWRL_TEST_MCP_NATIVE=1 "$sdk" -m unittest discover -s tests -p 'test_mcp*.py' -v
    exit 0 ;;
  --tensor)
    export FLOWRL_DEVICE="${FLOWRL_DEVICE:-cuda:0}"
    "$FLOWRL_PYTHON" -m flowrl doctor --device "$FLOWRL_DEVICE"
    FLOWRL_SCALE_TEST=1 "$FLOWRL_PYTHON" -m pytest -q -s tests/test_tensor_training.py -k tensor_scale
    exit 0 ;;
  --round2)
    export FLOWRL_CHECK_OUTPUT="$sandbox"
    export FLOWRL_ROUND2_EVIDENCE="${2-evidence/round2}"
    if [[ $# -gt 2 || ! -d "$FLOWRL_ROUND2_EVIDENCE/algorithms" ]]; then
      echo "请指定包含 algorithms 和 modules 的验收目录" >&2; exit 2
    fi
    "$FLOWRL_PYTHON" tests/check_execution.py --round2
    "$FLOWRL_PYTHON" tests/check_round2.py
    if [[ $# -eq 2 ]]; then
      for part in memory nested maps; do
        "$FLOWRL_PYTHON" tests/check_round2_modules.py "$2/modules/$part" "$sandbox/$part.json"
      done
      echo "通过指定目录的执行记录、梯度和参数复算 $2"
      exit 0
    fi
    "$FLOWRL_PYTHON" tests/check_release.py
    echo '四张算法图、发布复查、独立 SAC、参数和配对开局检查完成。'
    exit 0 ;;
  --cuda)
    export FLOWRL_DEVICE="${FLOWRL_DEVICE:-cuda:0}"
    if [[ "$FLOWRL_DEVICE" != cuda && "$FLOWRL_DEVICE" != cuda:* ]]; then
      echo "--cuda 必须指定 CUDA 设备" >&2; exit 2
    fi
    "$FLOWRL_PYTHON" -m flowrl doctor --device "$FLOWRL_DEVICE"
    graph=02_mujoco
    ;;
  --isaac)
    export FLOWRL_ISAAC_DEVICE="${FLOWRL_ISAAC_DEVICE:-${FLOWRL_DEVICE:-cuda:0}}"
    simulator=.isaac-cuda-venv
    if [[ "$FLOWRL_ISAAC_DEVICE" == cpu ]]; then simulator=.isaac-venv; fi
    export FLOWRL_ISAAC_PYTHON="${FLOWRL_ISAAC_PYTHON:-${ISAAC_PYTHON:-$PWD/$simulator/bin/python}}"
    export FLOWRL_TEST_ISAAC=1 FLOWRL_TEST_DEVICE="$FLOWRL_ISAAC_DEVICE" FLOWRL_ISAAC_LOCAL_CARTPOLE=1
    if [[ ! -x "$FLOWRL_ISAAC_PYTHON" ]]; then
      echo "未找到 Isaac 解释器，请参阅 ISAAC.md" >&2; exit 1
    fi
    export FLOWRL_DEVICE="${FLOWRL_DEVICE:-$FLOWRL_ISAAC_DEVICE}"
    "$FLOWRL_ISAAC_PYTHON" -m unittest discover -s tests -p test_isaac.py -v
    graph=07_isaac_custom
    ;;
  --camera)
    export FLOWRL_DEVICE="${FLOWRL_DEVICE:-cuda:0}"
    export MUJOCO_GL="${MUJOCO_GL:-egl}"
    graph=08_camera_gru
    ;;
  '')
    export FLOWRL_DEVICE=cpu
    "$FLOWRL_PYTHON" -m pytest -q -s tests --ignore tests/test_codefy.py
    bash start.sh --validate codefy/graphs/*.json
    bash start.sh --test
    "$FLOWRL_PYTHON" -m examples.differentiable
    "$FLOWRL_PYTHON" -m examples.behavior_clone
    echo '基本验证完成。Isaac Lab 和相机可选验证见 README.md。'
    exit 0 ;;
  *) echo '用法 bash verify.sh [--mcp | --tensor | --cuda | --isaac | --camera | --round2 [验收目录]]' >&2; exit 2 ;;
esac
"$FLOWRL_PYTHON" - "$graph" "$sandbox" <<'PY'
import json,sys
from pathlib import Path
name,root = sys.argv[1], Path(sys.argv[2])
graph=json.loads(Path("codefy/graphs",name+".json").read_text())
next(n for n in graph["nodes"] if n["id"]=="run")["data"]["params"]["output"]=str(root/"runs")
(root/"experiment.json").write_text(json.dumps(graph))
PY
bash start.sh --run "$sandbox/experiment.json"
"$FLOWRL_PYTHON" - "$graph" "$sandbox" <<'PY'
import json,sys
from pathlib import Path
name,root = sys.argv[1], Path(sys.argv[2])
path, = (root/"runs").glob("*/report.json")
d=json.loads(path.read_text())
assert d["status"]=="completed" and d["history"][-1]["grad_norm"]>0
assert d["history"][-1]["ratio_error"]<0.002 and d["evaluation"]["frames"]>0
assert (path.parent/"latest.pt").is_file()
if name.startswith("08"):
    assert d["image_channels"]==3 and (path.parent/"first_frame.png").is_file()
    assert d["actor_inputs"]==3 and d["critic_inputs"]==5
elif name.startswith("07"):
    assert d["bindings"]["custom_reward"] and d["history"][-1]["custom_loss"]>0
import os
h=d["hardware"]
target=os.environ["FLOWRL_ISAAC_DEVICE" if name.startswith("07") else "FLOWRL_DEVICE"]
if target.startswith("cuda"):
    assert h["cuda_smoke"] and h["device"].startswith("cuda:")
    if ":" in target: assert h["device"]==target
    assert h["cuda_runtime"]=="12.8"
    assert h["parameter_devices"]==h["gradient_devices"]==[h["device"]]
    assert h["loss_device"]==h["observation_device"]==h["device"]
    assert h["loss_buffer_devices"] in ([],[h["device"]])
    print("GPU evidence", h, d["physics"])
print("PASS",name,h["device"])
PY
