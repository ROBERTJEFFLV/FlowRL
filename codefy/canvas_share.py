"""One explicitly shared, short-lived canvas per local editor process."""

import asyncio
from secrets import compare_digest, token_hex
from threading import Lock
from time import monotonic
from typing import Annotated

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import Field

from flowrl_mcp.canvas_plan import PlanError, plan
from flowrl_mcp.canvas_schema import (
    MAX_BYTES,
    CanvasSnapshot,
    Identifier,
    PlanId,
    Receipt,
    Revision,
    StrictModel,
)
from tools.graph_patch import decoder

router = APIRouter(prefix="/canvas")
LEASE_SECONDS = 24 * 60 * 60
CANDIDATE_SECONDS = 600
SYNC_DELAY = 15
_store_lock = Lock()


class Share(StrictModel):
    snapshot: CanvasSnapshot


class Credentials(StrictModel):
    canvas_id: str = Field(pattern="^[0-9a-f]{32}$")
    lease: str = Field(pattern="^[0-9a-f]{64}$")


class ScriptRead(StrictModel):
    canvas_id: PlanId
    revision: Revision
    node_id: Identifier


class Update(Credentials):
    # This opt-in dictionary is intentionally separate from all graph views.
    script_sources: dict[Identifier, Annotated[str, Field(max_length=100000)]] | None = None
    snapshot: CanvasSnapshot
    receipt: Receipt | None = None
    displayed_plan_id: PlanId | None = None


class Check(Credentials):
    snapshot: CanvasSnapshot
    plan_id: PlanId


class Target(StrictModel):
    canvas_id: PlanId
    revision: Revision


class Preview(Target):
    operations: list[dict] = Field(min_length=1, max_length=96)


class Send(Target):
    plan_id: PlanId


async def _read(request: Request, model):
    # Count actual bytes, including chunked uploads. Do not echo a rejected
    # payload (or the publisher's lease) as part of a validation error.
    limit = MAX_BYTES if model in (Share, Update, Check, Preview) else 1024
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise HTTPException(413, "canvas_too_large")
        body.extend(chunk)
    context = {}
    if model in (Share, Update, Check):
        from app.core.node_registry import registry

        context["registered"] = set(registry.nodes)
    try:
        return model.model_validate(decoder.decode(body.decode("utf-8")), context=context)
    except (ValueError, RecursionError, OverflowError):
        raise HTTPException(422, "invalid_canvas_request") from None


def _project_id():
    from app.config import settings
    from app.core.projects import project_id

    return project_id(settings.PROJECT_DIR)


def _collect(state, canvas_id):
    # One timer per share, never a closure over the graph or script contents.
    with _store_lock:
        active = getattr(state, "flowrl_canvas", None)
        if not active or active["canvas_id"] != canvas_id:
            return
        delay = active["expires"] - monotonic()
        if delay <= 0:
            state.flowrl_canvas = None
        else:
            asyncio.get_running_loop().call_later(delay, _collect, state, canvas_id)


def _active(request, credentials=None):
    # Only accessed under _store_lock. The state belongs to this app, not to
    # a browser tab, a token file or a persisted workspace.
    active = getattr(request.app.state, "flowrl_canvas", None)
    if active is None or monotonic() >= active["expires"] or active["project"] != _project_id():
        request.app.state.flowrl_canvas = None
        raise HTTPException(404, "canvas_not_shared")
    if credentials is not None and (
        credentials.canvas_id != active["canvas_id"]
        or not compare_digest(credentials.lease, active["lease"])
    ):
        raise HTTPException(409, "canvas_lease_invalid")
    now = monotonic()
    for key, (expiration, _) in list(active["plans"].items()):
        if now >= expiration:
            del active["plans"][key]
    return active


@router.post("/share")
async def share(request: Request):
    state = request.app.state
    epoch = getattr(state, "flowrl_canvas_epoch", None)
    project = request.headers.get("X-CodefyUI-Project") or _project_id()
    payload = await _read(request, Share)
    credentials = {"canvas_id": token_hex(16), "lease": token_hex(32)}
    with _store_lock:
        # The middleware's project check ran before the request body arrived.
        # Never let a delayed start overwrite a newly granted share.
        if epoch is not getattr(state, "flowrl_canvas_epoch", None) or project != _project_id():
            raise HTTPException(409, "canvas_project_changed")
        state.flowrl_canvas = {
            **credentials,
            "project": project,
            "snapshot": payload.snapshot,
            "plans": {},
            "script_sources": None,
            "displayed": False,
            "history": {},
            "pending": None,
            "last": None,
            "checked": False,
            "expires": monotonic() + LEASE_SECONDS,
        }
    asyncio.get_running_loop().call_later(LEASE_SECONDS, _collect, state, credentials["canvas_id"])
    return JSONResponse(credentials, headers={"Cache-Control": "no-store"})


def _same(a, b):
    # Saving alone does not change the document.
    return (
        a.revision == b.revision
        and a.nodes == b.nodes
        and a.edges == b.edges
        and a.modules == b.modules
    )


def _finish(active, status):
    active["last"] = {"plan_id": active["pending"]["plan_id"], "status": status}
    history = active["history"]
    if len(history) >= 256:
        del history[next(iter(history))]
    history[active["pending"]["plan_id"]] = (active["pending"]["revision"], active["last"])
    active["displayed"] = False
    active["pending"] = None
    active["checked"] = False


@router.post("/update")
async def update(request: Request):
    payload = await _read(request, Update)
    with _store_lock:
        active = _active(request, payload)
        if payload.snapshot.revision < active["snapshot"].revision:
            raise HTTPException(409, "canvas_revision_stale")
        if payload.script_sources is not None:
            allowed = {
                n.id
                for n in payload.snapshot.nodes
                if n.type == "PythonScript" and n.inputs and n.outputs
            }
            if payload.script_sources.keys() - allowed:
                raise HTTPException(422, "invalid_canvas_request")
        active["script_sources"] = payload.script_sources
        pending = active["pending"]
        receipt = payload.receipt
        changed = not _same(active["snapshot"], payload.snapshot)
        if pending and payload.displayed_plan_id == pending["plan_id"]:
            active["displayed"] = True
        if pending and receipt and receipt.plan_id == pending["plan_id"]:
            if receipt.status == "applied" and (
                not active["checked"] or payload.snapshot.revision <= pending["revision"]
            ):
                raise HTTPException(409, "canvas_review_required")
            _finish(active, receipt.status)
        elif changed and pending:
            _finish(active, "invalidated")
        if changed:
            active["plans"].clear()
        active.update(snapshot=payload.snapshot, expires=monotonic() + LEASE_SECONDS)
        return JSONResponse(
            {"ok": True, "pending": active["pending"]}, headers={"Cache-Control": "no-store"}
        )


def _match(request, payload):
    active = _active(request)
    if payload.canvas_id != active["canvas_id"] or payload.revision != active["snapshot"].revision:
        raise HTTPException(409, "canvas_revision_stale")
    return active


@router.post("/script")
async def script_source(request: Request):
    payload = await _read(request, ScriptRead)
    with _store_lock:
        active = _match(request, payload)
        sources = active["script_sources"]
        if (
            sources is None
            or payload.node_id not in sources
            or monotonic() - (active["expires"] - LEASE_SECONDS) >= SYNC_DELAY
        ):
            raise HTTPException(409, "canvas_script_hidden")
        code = sources[payload.node_id]
    return JSONResponse(
        {**payload.model_dump(), "code": code}, headers={"Cache-Control": "no-store"}
    )


@router.post("/preview")
async def preview(request: Request):
    payload = await _read(request, Preview)
    with _store_lock:
        active = _match(request, payload)
        current = active["snapshot"]
    try:
        result = plan(current, payload.operations)
    except PlanError as exc:
        raise HTTPException(422, "plan: " + str(exc)) from None
    except (ValueError, TypeError, OverflowError, RecursionError, KeyError, IndexError):
        raise HTTPException(422, "invalid_canvas_request") from None
    with _store_lock:
        active = _match(request, payload)
        if not _same(current, active["snapshot"]):
            raise HTTPException(409, "canvas_revision_stale")
        plans = active["plans"]
        if len(plans) >= 16:
            raise HTTPException(429, "canvas_plan_limit")
        key = token_hex(16)
        public = {
            "canvas_id": payload.canvas_id,
            "revision": payload.revision,
            "plan_id": key,
            "diff": result["diff"],
            "warnings": result["warnings"],
        }
        plans[key] = (
            monotonic() + CANDIDATE_SECONDS,
            {**public, "operations": result["operations"]},
        )
        return public


@router.post("/send")
async def send(request: Request):
    payload = await _read(request, Send)
    with _store_lock:
        active = _active(request)
        if payload.canvas_id != active["canvas_id"]:
            raise HTTPException(409, "canvas_revision_stale")
        known = active["history"].get(payload.plan_id)
        if known and known[0] == payload.revision:
            return known[1]
        if payload.revision != active["snapshot"].revision:
            raise HTTPException(409, "canvas_revision_stale")
        if active["pending"]:
            if active["pending"]["plan_id"] == payload.plan_id:
                return {"status": "pending", "plan_id": payload.plan_id}
            raise HTTPException(409, "canvas_busy")
        proposal = active["plans"].pop(payload.plan_id, None)
        if not proposal:
            raise HTTPException(409, "canvas_plan_expired")
        active["pending"] = proposal[1]
        return {"status": "pending", "plan_id": payload.plan_id}


@router.post("/check")
async def check(request: Request):
    payload = await _read(request, Check)
    with _store_lock:
        active = _active(request, payload)
        pending = active["pending"]
        if not pending or payload.plan_id != pending["plan_id"]:
            raise HTTPException(409, "canvas_plan_expired")
        if not _same(active["snapshot"], payload.snapshot):
            _finish(active, "conflict")
            raise HTTPException(409, "canvas_revision_stale")
        active["checked"] = True
        return {"ok": True}


@router.post("/stop")
async def stop(request: Request):
    credentials = await _read(request, Credentials)
    with _store_lock:
        _active(request, credentials)
        request.app.state.flowrl_canvas = None
    return {"ok": True}


@router.post("/inspect")
async def inspect_canvas(request: Request):
    await _read(request, StrictModel)
    with _store_lock:
        active = _active(request)
        canvas_id, snapshot = active["canvas_id"], active["snapshot"]
        pending, last = active["pending"], active["last"]
        age = max(0, monotonic() - (active["expires"] - LEASE_SECONDS))
        info = {
            "pending_displayed": active["displayed"],
            "script_read_enabled": active["script_sources"] is not None and age < SYNC_DELAY,
            "last_sync_age_s": round(age, 3),
            "sync_delayed": age >= SYNC_DELAY,
            "status": "pending" if pending else last["status"] if last else "idle",
            "pending_plan_id": pending["plan_id"] if pending else None,
            "last": last,
        }
    return JSONResponse(
        {"canvas_id": canvas_id, **snapshot.model_dump(exclude_unset=True), **info},
        headers={"Cache-Control": "no-store"},
    )
