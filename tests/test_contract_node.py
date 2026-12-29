"""A contract declaration cannot affect the executable graph or gradients."""

import pytest

pytest.importorskip("app.core.node_base", reason="requires CodefyUI")
from app.core.node_base import DataType, ParamType

from codefy.nodes import canvas_nodes
from codefy.nodes.canvas_nodes import RLContract
from flowrl.canvas import Op


def test_contract_ports_registration_and_field_defaults():
    assert RLContract.NODE_NAME == RLContract.FLOWRL_CONTRACT_KIND == "RLContract"
    assert RLContract.cacheable is False
    assert [(p.name, p.data_type) for p in RLContract.define_inputs()] == [("x", DataType.ANY)]
    assert [(p.name, p.data_type) for p in RLContract.define_outputs()] == [("out", DataType.ANY)]
    params = {p.name: p for p in RLContract.define_params()}
    gradient = params.pop("gradient")
    assert gradient.param_type == ParamType.SELECT
    assert gradient.options == ["unknown", "provided", "required", "detached"]
    assert gradient.default == "unknown"
    assert set(params) == {"shape", "quantity", "unit", "frame", "provides", "requires"}
    assert all(p.param_type == ParamType.STRING and p.default == "" for p in params.values())
    for name, cls in vars(canvas_nodes).items():
        if name.startswith("RL"):
            assert cls.FLOWRL_CONTRACT_KIND == name


@pytest.mark.parametrize("shape", ["", "B,3", "[B,3]"])
def test_pass_through_does_not_construct_an_expression(monkeypatch, shape):
    def forbidden(*args, **kwargs):
        raise AssertionError("a declaration is not an execution op")

    reference = Op("input", "RLInput", {}, {})["vector"]
    monkeypatch.setattr(canvas_nodes, "Op", forbidden)
    for value in (reference, object(), {"signal": [1, 2, 3]}):
        result = RLContract().execute({"x": value}, {"shape": shape, "unit": "rad/s"})
        assert result["out"] is value


def test_contract_does_not_create_or_cut_gradients():
    torch = pytest.importorskip("torch")
    x = torch.tensor([[1.0, 2.0, 3.0]], device="cpu", requires_grad=True)
    y = RLContract().execute({"x": x}, {"gradient": "detached"})["out"]
    assert y is x
    (grad,) = torch.autograd.grad(y.square().sum(), x)
    torch.testing.assert_close(grad, 2 * x)
    detached = x.detach()
    for state in ("provided", "required"):
        result = RLContract().execute({"x": detached}, {"gradient": state})["out"]
        assert result is detached and not result.requires_grad
