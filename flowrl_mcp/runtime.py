"""The only bridge to FlowRL. Run the repository launcher on a private snapshot."""

import json
import os
import signal
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class RuntimeUnavailable(RuntimeError):
    pass


def invoke(raw: bytes, *, execute=False) -> dict:
    """Capture stdout (reserved for MCP), and never forward native logs or traces."""
    with tempfile.TemporaryDirectory(prefix="flowrl-check-") as tmp:
        path = Path(tmp) / "graph.json"
        path.write_bytes(raw)
        env = dict(
            os.environ, FLOWRL_CODEFY_DATA=tmp + "/data", CODEFYUI_PROJECTS_ROOT=tmp + "/projects"
        )
        command = ["bash", str(ROOT / "start.sh"), "--run" if execute else "--agent-check", str(path)]
        with (
            tempfile.TemporaryFile() as out,
            subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.DEVNULL,
                cwd=ROOT,
                env=env,
                start_new_session=True,
            ) as proc,
        ):
            try:
                code = proc.wait(timeout=120 if execute else 60)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                raise RuntimeUnavailable(
                    "FlowRL timed out. Check the installation and device locally."
                ) from None
            if execute:
                return {"exit_code": code}
            # The launcher may log startup messages before the single JSON line.
            out.seek(max(0, out.tell() - 512 * 1024))
            try:
                result = json.loads(out.read().splitlines()[-1])
                if (
                    code in (0, 1)
                    and result.get("schema") == 1
                    and result.get("stage") == "static"
                    and result.get("ok") is (code == 0)
                    and isinstance(result.get("issues"), list)
                ):
                    return result
            except (IndexError, ValueError, AttributeError):
                pass
    raise RuntimeUnavailable(
        "Native validation unavailable. Check FLOWRL_PYTHON and run bash start.sh --agent-check "
        "on this export locally. No edit or experiment was authorized by this check."
    )
