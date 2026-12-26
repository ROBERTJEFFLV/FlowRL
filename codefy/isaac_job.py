"""An Isaac Lab launcher runs on an isolated main thread with its own interpreter."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def launch(cfg, mode, progress, stop, *, timeout=None, cancel_grace=30.0, **modules):
    from ._bridge import prepare, restore_trained

    python = Path(
        os.environ.get("FLOWRL_ISAAC_PYTHON")
        or os.environ.get("ISAAC_PYTHON")
        or (Path(__file__).resolve().parents[1] / ".isaac-cuda-venv" / "bin" / "python")
    ).expanduser()
    options = asdict(cfg)
    # The UI may use CPU-only PyTorch while the simulator uses CUDA.
    options["device"] = os.environ.get("FLOWRL_ISAAC_DEVICE", options["device"])
    with tempfile.TemporaryDirectory(prefix="flowrl-isaac-") as folder:
        path = Path(folder)
        (path / "request.json").write_text(
            json.dumps([options, mode, prepare(path, modules)], allow_nan=False),
            encoding="utf-8",
        )
        if not python.is_file() or not os.access(python, os.X_OK):
            raise RuntimeError(
                "请设置 FLOWRL_ISAAC_PYTHON 指向已安装 Isaac Lab 和 TorchRL 的 Python 可执行文件。"
            )
        (path / "updates").touch()
        if timeout is None and os.environ.get("FLOWRL_ISAAC_TIMEOUT"):
            timeout = float(os.environ["FLOWRL_ISAAC_TIMEOUT"])
        started = time.monotonic()
        command = [str(python.absolute()), "-m", "codefy.isaac_job", folder]
        with (
            (path / "updates").open(encoding="utf-8") as updates,
            subprocess.Popen(command) as worker,
        ):
            interrupted = None
            tail = ""
            try:
                while True:
                    done = worker.poll() is not None
                    # A concurrent write may end mid-record. Wait for its newline.
                    *complete, tail = (tail + updates.read()).split("\n")
                    for line in complete:
                        progress(json.loads(line))
                    if done:
                        break
                    if timeout is not None and time.monotonic() - started > timeout:
                        raise TimeoutError(f"Isaac Lab timeout ({timeout:g}s)")
                    if stop():
                        if interrupted is None:
                            interrupted = time.monotonic()
                            (path / "stop").touch()
                        elif time.monotonic() - interrupted > cancel_grace:
                            raise InterruptedError(
                                f"Isaac Lab did not exit within {cancel_grace:g} seconds"
                            )
                    time.sleep(0.2)
            finally:
                if worker.poll() is None:
                    worker.terminate()
                    try:
                        worker.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        worker.kill()
            if interrupted is not None:
                raise InterruptedError("Isaac Lab stopped")
            if worker.returncode or not (path / "report.json").is_file():
                error = path / "error"
                detail = (
                    error.read_text(encoding="utf-8")
                    if error.exists()
                    else "见启动 CodefyUI 的终端日志"
                )
                raise RuntimeError(
                    f"Isaac Lab 进程退出 ({worker.returncode})，{detail}"
                )
            restore_trained(path, modules)
            return json.loads((path / "report.json").read_text(encoding="utf-8"))


def _main(path):
    try:
        from flowrl import Config, run

        from ._bridge import rebuild, save_trained

        options, mode, specs = json.loads(
            (path / "request.json").read_text(encoding="utf-8")
        )
        modules = rebuild(path, specs, options["device"])
        with (path / "updates").open("a", encoding="utf-8") as updates:

            def progress(row):
                print(json.dumps(row), file=updates, flush=True)

            result = run(
                Config(**options),
                mode=mode,
                progress=progress,
                cancelled=(path / "stop").exists,
                **modules,
            )
        save_trained(path, modules)
        (path / "report.json").write_text(json.dumps(result), encoding="utf-8")
    except Exception as exc:
        (path / "error").write_text(str(exc), encoding="utf-8")
        raise


if __name__ == "__main__":
    _main(Path(sys.argv[1]))
