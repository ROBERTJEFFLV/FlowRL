"""Exercise source inspection without starting the editor, training or loading a model."""

from pathlib import Path

import pytest

pytest.importorskip("app.core.node_registry", reason="requires the optional CodefyUI runtime")
from app.core.node_registry import registry
from fastapi import FastAPI
from fastapi.testclient import TestClient

from codefy.editor_api import router
from codefy.nodes import canvas_nodes
from codefy.nodes.flowrl_nodes import FlowRLEnv

ROOT = Path(__file__).resolve().parents[1]
URL = "/api/flowrl/architecture/source"


@pytest.fixture()
def client(monkeypatch):
    class Unavailable:
        def execute(self):
            raise AssertionError("must never execute a node")

    nodes = {k: v for k, v in vars(canvas_nodes).items() if k.startswith("RL")}
    nodes.update(FlowRLEnv=FlowRLEnv, Unavailable=Unavailable)
    monkeypatch.setattr(registry, "_nodes", nodes)
    api = FastAPI()
    api.include_router(router)
    with TestClient(api, client=("127.0.0.1", 50000)) as test:
        yield test


def test_real_lines_for_classes_and_every_expression(client, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("inspection must not instantiate nodes")

    monkeypatch.setattr(FlowRLEnv, "__init__", forbidden)
    monkeypatch.setattr(canvas_nodes._Expression, "__init__", forbidden)
    for name in registry.nodes:
        if name == "Unavailable":
            continue
        response = client.post(URL, json={"node_type": name})
        assert response.status_code == 200, (name, response.text)
        sections = response.json()["sections"]
        for section in sections:
            assert not Path(section["path"]).is_absolute()
            path = (ROOT / section["path"]).resolve()
            assert path.is_relative_to(ROOT)
            lines = path.read_text(encoding="utf-8").splitlines()
            code = section["code"].splitlines()
            start = section["line"] - 1
            assert start >= 0 and code and lines[start : start + len(code)] == code
        assert any("def execute(" in s["code"] for s in sections)
        if name == "RLContract":
            assert sections[0]["path"] == "codefy/nodes/canvas_nodes.py"
            assert 'return {"out": inputs["x"]}' in sections[0]["code"]
            assert "def define_params(" in sections[1]["code"]
        if issubclass(registry.nodes[name], canvas_nodes._Expression):
            assert sections[0]["path"] == "flowrl/canvas.py"
            assert any(name in s["code"] and "expression(" in s["code"] for s in sections)
        if name == "RLLoop":
            assert any(
                s["path"] == "flowrl/loops.py" and "def unroll(" in s["code"] for s in sections
            )
        if name == "RLSoftUpdate":
            assert "dst.lerp_" in sections[0]["code"]


@pytest.mark.parametrize(
    "name, variant",
    [
        ("RLLayer", "cnn"),
        ("RLMath", "mse"),
        ("RLDetach", "scale"),
        ("RLOptimize", "SGD"),
        ("RLJoin", "channel"),
    ],
)
def test_variant_is_scoped_to_the_operator(client, name, variant):
    response = client.post(URL, json={"node_type": name, "variant": variant})
    assert response.status_code == 200
    assert variant in response.json()["sections"][0]["title"]
    rejected = client.post(URL, json={"node_type": "RLSum", "variant": variant})
    assert rejected.status_code == 422 and rejected.json()["detail"] == "invalid_variant"


def test_request_limits_and_failures(client):
    for payload, status, detail in [
        ({"node_type": "missing"}, 404, "node_unregistered"),
        ({"node_type": "Unavailable"}, 422, "source_unavailable"),
        ({"node_type": "RLLayer", "variant": "../../secret.py"}, 422, "invalid_variant"),
        ({"node_type": "RLGRU", "variant": "mse"}, 422, "invalid_variant"),
    ]:
        result = client.post(URL, json=payload)
        assert result.status_code == status and result.json() == {"detail": detail}
    assert client.post(URL, json={"node_type": "RLSum", "path": "private.py"}).status_code == 422
    assert client.post(URL, json={"node_type": "RLMath", "variant": 123}).status_code == 422
    with TestClient(client.app, client=("192.0.2.1", 50000)) as remote:
        assert remote.post(URL, json={"node_type": "RLSum"}).status_code == 403


def test_extra_source_uses_loaded_code_and_never_a_request_path(client):
    from codefy.architecture_source import register_source_section
    from flowrl.canvas import gae

    def titles():
        return [s["title"] for s in client.post(URL, json={"node_type": "RLGAE"}).json()["sections"]]

    with pytest.raises(TypeError):
        register_source_section(canvas_nodes.RLGAE, "test", "flowrl/canvas.py")
    unregister = register_source_section(canvas_nodes.RLGAE, "GAE 递推", gae)
    try:
        assert titles()[-1] == "GAE 递推"
    finally:
        unregister()
    assert "GAE 递推" not in titles()
