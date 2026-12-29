"""Local, session-authenticated previews in CodefyUI. Never accepts a display address."""

import asyncio
import base64
from io import BytesIO
import os
import time

from fastapi import (
    APIRouter,
    Body,
    Depends,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
import numpy as np
from PIL import Image
import torch

from adapters import controls
from adapters.window import Window, WindowOptions, connection, frames, region, windows
from codefy.architecture_source import SourceRequest, registered_source
from codefy.canvas_share import router as canvas_router
from flowrl.hardware import check_device
from flowrl.runner import versions


def local(request: Request):
    if not request.client or request.client.host not in {"127.0.0.1", "::1"}:
        raise HTTPException(403, "仅限本机操作外部窗口")


router = APIRouter(prefix="/api/flowrl", dependencies=[Depends(local)])
router.include_router(canvas_router)


@router.post("/architecture/source")
def architecture_source(request: SourceRequest):
    return registered_source(request)


@router.post("/agent-check")
def agent_check_graph(document: dict = Body()):
    """Static inspection only, via the same validation path as execution."""
    from codefy.agent_check import agent_check
    try:
        return agent_check(document)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
        raise HTTPException(422, "请提供完整的 Codefy 图与有效的端口定义") from exc


@router.post("/system")
def system():
    device = check_device(os.environ.get("FLOWRL_DEVICE", "cpu"))
    if device["cuda_available"]:
        device["gpus"] = [
            dict(
                name=torch.cuda.get_device_name(i),
                mib=torch.cuda.get_device_properties(i).total_memory // 2**20,
            )
            for i in range(device["gpu_count"])
        ]
    try:
        targets, problem = windows(), ""
    except RuntimeError as exc:
        targets, problem = {}, str(exc)
    return dict(
        versions=versions(),
        hardware=device,
        windows=targets,
        problem=problem,
        defaults=WindowOptions().model_dump(),
    )


def inspect_frame(rgb, options, stage, x=0, y=0):
    start = time.monotonic_ns()
    all_frames = dict(frames(rgb, options))
    ms = (time.monotonic_ns() - start) / 1e6
    if stage not in all_frames:
        raise ValueError("请选择有效图像阶段")
    a = all_frames[stage]
    # PNG is display-only. Statistics and pixel inspection use the original array.
    view = a.transpose(1, 2, 0) if stage == "Tensor" else a
    h, w = view.shape[:2]
    x, y = min(max(0, x), w - 1), min(max(0, y), h - 1)
    sample = view[y, x].tolist()
    if view.dtype != np.uint8:
        view = np.rint(view * options.divisor).clip(0, 255).astype(np.uint8)
    image = Image.fromarray(view.squeeze(-1) if view.shape[2] == 1 else view)
    image.thumbnail((960, 720), resample=Image.Resampling.NEAREST)
    buffer = BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    measures = {
        key: float(region(rgb, rect).mean() / 255)
        for key, rect in (
            ("measure", options.measure),
            ("end_region", options.end_region),
        )
        if rect
    }
    return dict(
        png=base64.b64encode(buffer.getvalue()).decode(),
        x=x,
        y=y,
        pixel=sample,
        measures=measures,
        width=w,
        height=h,
        preprocess_ms=ms,
        stage=stage,
        shapes={
            key: dict(
                shape=list(v.shape),
                dtype=str(v.dtype),
                min=float(v.min()),
                max=float(v.max()),
                mean=float(v.mean()),
            )
            for key, v in all_frames.items()
        },
    )


@router.post("/frame")
def frame(settings: str = Body(), stage: str = "Tensor", x: int = 0, y: int = 0):
    try:
        options = WindowOptions.model_validate_json(settings)
        with connection() as d:
            window = Window(d, options.target)
            result = inspect_frame(window.capture(), options, stage, x, y)
            return dict(
                **result,
                focused=window.focused(),
                capture_ms=window.capture_ms,
                captured_ns=str(window.captured_ns),
            )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc)) from exc


def check_focus(target):
    with connection() as d:
        if not Window(d, target).focused():
            raise RuntimeError("目标失去焦点，请重新启用控制")


async def supervise(ws, lease):
    try:
        while await asyncio.wait_for(ws.receive_text(), 1.0) == "pulse":
            lease.check(lease.target)
            status = controls.heartbeat(lease.target, lease.owner)
            if not status["busy"]:
                await asyncio.to_thread(check_focus, lease.target)
            await ws.send_json(status)
    finally:
        lease.stopped.set()


async def control_socket(ws: WebSocket):
    from app.core.auth import host_is_allowed, session_token, constant_time_equals

    host = ws.headers.get("host", "")
    if (
        not ws.client
        or ws.client.host not in {"127.0.0.1", "::1"}
        or not host_is_allowed(host)
        or ws.headers.get("origin") not in {f"http://{host}", f"https://{host}"}
    ):
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        message = await asyncio.wait_for(ws.receive_json(), 3)
        if (
            not isinstance(message, dict)
            or not isinstance(message.get("token"), str)
            or not constant_time_equals(message["token"], session_token())
        ):
            await ws.close(code=4401)
            return
        target, owner = message.get("target"), message.get("owner")
        if not isinstance(target, str) or not isinstance(owner, str) or not owner:
            raise ValueError("请选择目标")
        await asyncio.to_thread(check_focus, target)
        controls.enable(target, owner)
        await supervise(ws, controls.permit(target))
    except WebSocketDisconnect:
        return
    except (RuntimeError, ValueError, TimeoutError) as exc:
        await ws.close(code=4000, reason=(str(exc) or "控制心跳超时")[:38])


@router.post("/controls/{operation}")
def control(
    operation: str,
    target: str = Body(""),
    owner: str = Body(""),
    settings: str = Body(""),
    index: int = Body(0),
    shortcut: str = Body(""),
):
    try:
        if operation == "stop":
            controls.stop()
            return {"stopped": True}
        if not owner or not target:
            raise ValueError("请明确选择控制窗口")
        if operation in ("pause", "resume"):
            return controls.heartbeat(target, owner, operation == "pause")
        options = WindowOptions.model_validate_json(settings)
        if target != options.target or controls.permit(target).owner != owner:
            raise ValueError("请重新启用所选目标的控制")
        with controls.controller(options, setup=operation == "tap") as handle:
            if operation == "tap":
                return handle.tap(shortcut)
            if operation == "calibrate":
                return handle.calibrate()
            if operation == "reset":
                return handle.reset()
            if operation == "step":
                return handle.step(index)
            raise ValueError("未知窗口操作")
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/model")
def model(spec: dict, shape: list[int]):
    from codefy.model_check import inspect_layers

    return inspect_layers(spec, shape, os.environ.get("FLOWRL_DEVICE", "cpu"))
