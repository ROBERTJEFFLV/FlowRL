#!/usr/bin/env bash
# Keep stdout exclusively for MCP frames. The native launcher uses FLOWRL_PYTHON.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
py="${FLOWRL_MCP_PYTHON:-$PWD/.venv-mcp/bin/python}"
if [[ ! -x "$py" ]]; then
  echo "找不到 MCP 解释器，请按 docs/mcp.md 安装或设置 FLOWRL_MCP_PYTHON。" >&2
  exit 1
fi
export PYTHONNOUSERSITE=1
exec "$py" -m flowrl_mcp "$@"
