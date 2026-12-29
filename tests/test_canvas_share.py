"""Local in-memory snapshot lifecycle, with no graph execution or token files."""

from copy import deepcopy

import pytest

pytest.importorskip("app.core.node_registry", reason="requires CodefyUI")
from app.core import project_switch
from app.core.node_registry import registry
from fastapi import FastAPI
from fastapi.testclient import TestClient

from codefy import canvas_share
from codefy.editor_api import router
from flowrl_mcp.canvas_schema import MAX_BYTES
from flowrl_mcp.graphs import MODULE_ROLES

URL = "/api/flowrl/canvas/"


def example():
    return {
        "revision": 2,
        "saved_revision": 1,
        "unsaved": True,
        "nodes": [
            {
                "id": "obs",
                "type": "RLInput",
                "module": "input",
                "module_override": None,
                "inputs": [],
                "outputs": [{"name": "vector", "data_type": "ANY"}],
            },
            {
                "id": "π",
                "type": "RLLayer",
                "module": "user:策略",
                "module_override": "user:策略",
                "inputs": [{"name": "x", "data_type": "ANY"}],
                "outputs": [],
            },
        ],
        "edges": [
            {
                "id": "a",
                "source": "obs",
                "target": "π",
                "sourceHandle": "vector",
                "targetHandle": "x",
            }
        ],
        "module_roles": list(MODULE_ROLES),
        "modules": [
            {"id": "input", "nodes": ["obs"], "incoming": [], "outgoing": [0]},
            {"id": "user:策略", "nodes": ["π"], "incoming": [0], "outgoing": []},
        ],
    }


def local_client(host="127.0.0.1"):
    app = FastAPI()
    app.include_router(router)
    return TestClient(app, client=(host, 50000))


@pytest.fixture()
def client(monkeypatch):
    # Registration alone suffices. Looking up the class must not run any provider methods.
    monkeypatch.setattr(
        registry, "_nodes", dict.fromkeys(["RLInput", "RLLayer", "PythonScript"], object)
    )
    with local_client() as local:
        yield local


def test_explicit_share_saved_edit_stop_and_replacement(client):
    assert client.post(URL + "inspect", json={}).status_code == 404
    snapshot = example()
    old = client.post(URL + "share", json={"snapshot": snapshot}).json()
    assert set(old) == {"canvas_id", "lease"}
    view = client.post(URL + "inspect", json={})
    assert view.headers["cache-control"] == "no-store"
    assert 0 <= view.json()["last_sync_age_s"] < 5
    assert view.json() == {
        "pending_displayed": False,
        "script_read_enabled": False,
        "last_sync_age_s": view.json()["last_sync_age_s"],
        "sync_delayed": False,
        "canvas_id": old["canvas_id"],
        **snapshot,
        "status": "idle",
        "pending_plan_id": None,
        "last": None,
    }
    snapshot.update(revision=3, saved_revision=3, unsaved=False)
    assert client.post(URL + "update", json={**old, "snapshot": snapshot}).json()["ok"] is True
    assert client.post(URL + "update", json={**old, "snapshot": example()}).status_code == 409
    assert client.post(URL + "inspect", json={}).json()["saved_revision"] == 3
    new = client.post(URL + "share", json={"snapshot": example()}).json()
    assert old["canvas_id"] != new["canvas_id"] and old["lease"] != new["lease"]
    assert client.post(URL + "stop", json=old).status_code == 409
    assert client.post(URL + "update", json={**old, "snapshot": snapshot}).status_code == 409
    assert client.post(URL + "stop", json={**new, "lease": old["lease"]}).status_code == 409
    with local_client() as fresh:
        assert fresh.post(URL + "inspect", json={}).status_code == 404
        assert fresh.post(URL + "stop", json=new).status_code == 404
    assert client.post(URL + "stop", json=new).json()["ok"] is True
    assert client.post(URL + "inspect", json={}).json() == {"detail": "canvas_not_shared"}


def test_only_publisher_renews_and_cannot_revive_expired_lease(client, monkeypatch):
    now = 0
    monkeypatch.setattr(canvas_share, "monotonic", lambda: now)
    payload = {"snapshot": example()}
    credentials = client.post(URL + "share", json=payload).json()
    now = 10
    assert client.post(URL + "update", json={**credentials, **payload}).status_code == 200
    now = 10 + 86400 - 1
    assert client.post(URL + "inspect", json={}).status_code == 200
    now = 10 + 86400
    assert client.post(URL + "inspect", json={}).status_code == 404
    assert client.post(URL + "update", json={**credentials, **payload}).status_code == 404


def test_project_switch_revokes_even_without_publisher_stop(client, monkeypatch):
    payload = {"snapshot": example()}
    project = "A"
    monkeypatch.setattr(canvas_share, "_project_id", lambda: project)
    old = client.post(URL + "share", json=payload).json()
    # A client inspecting without a project header must not see the previous
    # project's graph. Its publisher's /stop may have been refused with 409.
    project = "B"
    assert client.post(URL + "inspect", json={}).status_code == 404
    current = client.post(URL + "share", json=payload).json()
    headers = {"X-CodefyUI-Project": "A"}
    assert client.post(URL + "share", headers=headers, json=payload).status_code == 409
    assert client.post(URL + "update", json={**old, **payload}).status_code == 409
    assert client.post(URL + "inspect", json={}).json()["canvas_id"] == current["canvas_id"]


def test_switch_away_and_back_while_share_is_uploading(client, monkeypatch):
    payload = {"snapshot": example()}
    old = client.post(URL + "share", json=payload).json()
    read = canvas_share._read

    async def delayed(request, model):
        if model is canvas_share.Share:
            await project_switch._clear_stores(request.app.state)
            await project_switch._clear_stores(request.app.state)
        return await read(request, model)

    monkeypatch.setattr(canvas_share, "_read", delayed)
    assert client.post(URL + "share", json=payload).status_code == 409
    assert client.post(URL + "inspect", json={}).status_code == 404
    assert client.post(URL + "update", json={**old, **payload}).status_code == 404


@pytest.mark.parametrize("kind", ["PythonScript", "RLFunction", "plugin:Unknown"])
def test_unregistered_and_script_ports_are_hidden_on_both_share_and_update(client, kind):
    snapshot = example()
    snapshot["nodes"][0]["type"] = kind
    snapshot["nodes"][0]["outputs"][0]["name"] = "PRIVATE"
    snapshot["edges"][0]["sourceHandle"] = "PRIVATE"
    credentials = client.post(URL + "share", json={"snapshot": snapshot}).json()
    for _ in range(2):
        view = client.post(URL + "inspect", json={})
        assert "PRIVATE" not in view.text
        assert view.json()["nodes"][0]["outputs"] == []
        assert view.json()["edges"][0]["sourceHandle"] is None
        assert view.json()["edges"][0]["targetHandle"] == "x"
        snapshot["revision"] += 1
        assert (
            client.post(URL + "update", json={**credentials, "snapshot": snapshot}).status_code
            == 200
        )


def test_strict_shape_does_not_echo_secrets_or_replace_canvas_on_failure(client):
    credentials = client.post(URL + "share", json={"snapshot": example()}).json()
    for change in [
        lambda s: s.update(code="PRIVATE"),
        lambda s: s["nodes"][0].update(params={"password": "PRIVATE"}),
        lambda s: s["nodes"][0]["outputs"][0].update(name="/PRIVATE"),
        lambda s: s["nodes"][0].update(module_override="actor"),
        lambda s: s["edges"][0].update(id="secret:PRIVATE"),
        lambda s: s["edges"][0].update(source="missing"),
        lambda s: s["edges"].append(deepcopy(s["edges"][0])),
        lambda s: s["modules"][0].update(outgoing=[1]),
        lambda s: s["modules"][0].update(outgoing=[False]),
        lambda s: s["modules"][0].update(nodes=["π"]),
        lambda s: s["module_roles"].pop(),
        lambda s: s.update(revision="3"),
        lambda s: s.update(saved_revision=4),
    ]:
        snapshot = example()
        change(snapshot)
        response = client.post(URL + "share", json={"snapshot": snapshot})
        assert response.status_code == 422 and "PRIVATE" not in response.text
    assert client.post(URL + "inspect", json=credentials).status_code == 422
    assert client.post(URL + "inspect", content=b'{"a":1,"a":1}').status_code == 422
    assert client.post(URL + "share", content=b" " * (MAX_BYTES + 1)).status_code == 413
    assert client.post(URL + "inspect", json={}).json()["canvas_id"] == credentials["canvas_id"]


def test_only_loopback_may_access_canvas_routes():
    with local_client("192.0.2.1") as remote:
        for action in ("share", "update", "inspect", "stop"):
            assert remote.post(URL + action, json={}).status_code == 403


def test_reader_hides_script_ports_and_unlisted_handles_without_a_registry():
    snapshot = example()
    snapshot["nodes"][0]["type"] = "PythonScript"
    snapshot["edges"][0]["targetHandle"] = "unknown"
    parsed = canvas_share.CanvasSnapshot.model_validate(snapshot)
    assert parsed.nodes[0].outputs == []
    assert parsed.edges[0].sourceHandle is None
    assert parsed.edges[0].targetHandle is None


def prepare(client):
    snapshot = example()
    auth = client.post(URL + "share", json={"snapshot": snapshot}).json()
    target = {"canvas_id": auth["canvas_id"], "revision": 2}
    ops = [{"op": "set_module", "node_id": "obs", "module": "frontend"}]
    response = client.post(URL + "preview", json={**target, "operations": ops})
    assert response.status_code == 200, response.text
    info = response.json()
    assert info["diff"] and "operations" not in info
    return auth, target, {**target, "plan_id": info["plan_id"]}, ops


@pytest.mark.parametrize("verdict", ["rejected", "failed", "applied"])
def test_review_requires_user_approval_and_authenticated_receipt(client, verdict):
    auth, target, send_body, ops = prepare(client)

    def inspect():
        return client.post(URL + "inspect", json={}).json()

    assert inspect()["status"] == "idle"
    assert (
        client.post(
            URL + "preview", json={**target, "operations": [*ops, {"op": "run"}]}
        ).status_code
        == 422
    )
    assert client.post(URL + "send", json={**send_body, "revision": 1}).status_code == 409
    assert client.post(URL + "send", json=send_body).json()["status"] == "pending"
    assert inspect()["status"] == "pending"
    update = {**auth, "snapshot": example()}
    assert client.post(URL + "update", json=update).json()["pending"]["operations"] == ops
    receipt = {"plan_id": send_body["plan_id"], "status": verdict}
    assert (
        client.post(
            URL + "update", json={**update, "receipt": receipt, "lease": "0" * 64}
        ).status_code
        == 409
    )
    if verdict == "applied":
        assert client.post(URL + "update", json={**update, "receipt": receipt}).status_code == 409
        assert (
            client.post(URL + "check", json={**update, "plan_id": send_body["plan_id"]}).status_code
            == 200
        )
        assert inspect()["status"] == "pending"
        new = update["snapshot"]
        new["revision"] += 1
        new["nodes"][0].update(module="frontend", module_override="frontend")
        new["modules"][0]["id"] = "frontend"
    assert client.post(URL + "update", json={**update, "receipt": receipt}).status_code == 200
    view = inspect()
    assert view["status"] == verdict and view["last"] == receipt and view["pending_plan_id"] is None
    assert view["nodes"] == update["snapshot"]["nodes"] and "operations" not in view
    # Lost transport response: neither a second send nor a repeated receipt
    # may enqueue an applied edit again, even though the revision advanced.
    assert client.post(URL + "send", json=send_body).json() == receipt
    assert (
        client.post(URL + "update", json={**update, "receipt": receipt}).json()["pending"] is None
    )
    assert inspect()["last"] == receipt


def test_changed_content_or_revision_never_applies(client):
    auth, _, body, _ = prepare(client)
    assert client.post(URL + "send", json=body).status_code == 200
    doc = example()
    doc["nodes"][0]["outputs"][0]["data_type"] = "VECTOR"
    assert (
        client.post(
            URL + "check", json={**auth, "plan_id": body["plan_id"], "snapshot": doc}
        ).status_code
        == 409
    )
    view = client.post(URL + "inspect", json={}).json()
    assert view["status"] == "conflict" and view["nodes"] == example()["nodes"]


def test_frozen_page_pending_is_not_a_ten_minute_candidate(client, monkeypatch):
    now = 0
    monkeypatch.setattr(canvas_share, "monotonic", lambda: now)
    auth, target, send, ops = prepare(client)

    def inspect():
        return client.post(URL + "inspect", json={}).json()

    other = {
        **target,
        "plan_id": client.post(URL + "preview", json={**target, "operations": ops}).json()[
            "plan_id"
        ],
    }
    assert client.post(URL + "send", json=send).status_code == 200
    now = 66
    delayed = inspect()
    assert delayed["last_sync_age_s"] == 66 and delayed["sync_delayed"]
    assert not delayed["pending_displayed"] and delayed["pending_plan_id"] == send["plan_id"]
    assert client.post(URL + "send", json=other).status_code == 409
    assert client.post(URL + "send", json=send).json()["status"] == "pending"
    now = 600
    update = {**auth, "snapshot": example(), "displayed_plan_id": send["plan_id"]}
    assert client.post(URL + "update", json=update).json()["pending"]["plan_id"] == send["plan_id"]
    assert inspect()["pending_displayed"] and not inspect()["sync_delayed"]
    now = 3600
    assert inspect()["status"] == "pending"
    old = {"plan_id": send["plan_id"], "status": "rejected"}
    client.post(URL + "update", json={**update, "receipt": old})
    assert client.post(URL + "send", json=send).json() == old
    assert client.post(URL + "send", json=other).json()["detail"] == "canvas_plan_expired"
    newer = {
        **target,
        "plan_id": client.post(URL + "preview", json={**target, "operations": ops}).json()[
            "plan_id"
        ],
    }
    assert client.post(URL + "send", json=newer).status_code == 200
    assert (
        client.post(URL + "update", json={**update, "receipt": old}).json()["pending"]["plan_id"]
        == newer["plan_id"]
    )
    assert not inspect()["pending_displayed"]
    assert (
        client.post(
            URL + "update", json={**auth, "snapshot": {**example(), "revision": 3}}
        ).status_code
        == 200
    )
    assert inspect()["last"] == {"plan_id": newer["plan_id"], "status": "invalidated"}
    assert client.post(URL + "stop", json=auth).status_code == 200
    assert client.post(URL + "send", json=newer).status_code == 404


def test_only_declared_numbers_in_public_fields(client):
    doc = example()
    for fields in [{"password": 2}, {"width": "PRIVATE"}, {"width": True}, {"width": 2**54}]:
        doc["nodes"][1]["fields"] = fields
        assert client.post(URL + "share", json={"snapshot": doc}).status_code == 422
    doc["nodes"][1]["fields"] = {"width": 32}
    assert client.post(URL + "share", json={"snapshot": doc}).status_code == 200
    assert client.post(URL + "inspect", json={}).json()["nodes"][1]["fields"] == {"width": 32}


def test_script_access_is_separate_from_snapshot_and_expires_on_delay(client, monkeypatch):
    now = 0
    monkeypatch.setattr(canvas_share, "monotonic", lambda: now)
    doc = example()
    doc["nodes"][0].update(
        type="PythonScript",
        inputs=[{"name": "in1", "data_type": "TENSOR"}],
        outputs=[{"name": "out1", "data_type": "ANY"}],
    )
    doc["edges"][0]["sourceHandle"] = "out1"
    auth = client.post(URL + "share", json={"snapshot": doc}).json()
    query = {"canvas_id": auth["canvas_id"], "revision": 2, "node_id": "obs"}
    source = "def run(inputs, params):\n    return 'PRIVATE'"

    def read():
        return client.post(URL + "script", json=query)

    assert read().status_code == 409
    update = {**auth, "snapshot": doc}
    bad = client.post(URL + "update", json={**update, "script_sources": {"π": source}})
    assert bad.status_code == 422 and "PRIVATE" not in bad.text
    ok = client.post(URL + "update", json={**update, "script_sources": {"obs": source}})
    assert ok.status_code == 200 and "PRIVATE" not in ok.text
    view = client.post(URL + "inspect", json={})
    assert view.json()["script_read_enabled"] and "PRIVATE" not in view.text
    assert view.json()["edges"][0]["sourceHandle"] == "out1"
    assert read().json()["code"] == source
    now = 16
    assert read().status_code == 409
    client.post(URL + "update", json=update)
    assert read().status_code == 409
    assert not client.post(URL + "inspect", json={}).json()["script_read_enabled"]
