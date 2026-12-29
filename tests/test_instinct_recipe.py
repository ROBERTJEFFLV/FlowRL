from pathlib import Path

import pytest

from flowrl_instinct.recipe import (
    RecipeError,
    compile_recipe,
    dump_yaml,
    extend_recipe,
    load_yaml,
    seed_recipe,
)

SAMPLE = Path(__file__).parents[1] / "examples/instinct/plan.yaml"


def test_yaml_round_trip_and_precedence():
    data = load_yaml(SAMPLE.read_text())
    assert load_yaml(dump_yaml(data)) == data
    root = seed_recipe("V7", SAMPLE.read_text())
    expected = compile_recipe(root)
    assert (
        expected["stage"] == "plan"
        and expected["synthetic"]
        and not expected["executed"]
    )
    assert expected["config"]["task"]["name"] == "V0"
    assert expected["config"]["algorithm"]["lr"] == 0.0005
    assert (
        compile_recipe(root)
        == compile_recipe(seed_recipe("V4", expected["yaml"]))
        == expected
    )
    node = extend_recipe(root, "ILAlgorithm", {"lr": "1e-3", "name": "inherit"})
    assert compile_recipe(node)["config"]["algorithm"]["lr"] == 0.001
    assert (
        compile_recipe(extend_recipe(root, "ILAlgorithm", {"lr": "inherit"}))
        == expected
    )
    assert compile_recipe(root) == expected


@pytest.mark.parametrize(
    "text",
    [
        "algorithm: {lr: 0.1, lr: 0.2}",
        "task: {name: V0}\ntask: {name: V4}",
        "task: {name: !!str V0}",
        "task: &task {name: V0}\nrobot: *task",
        "task: {name: ${env:TEST}}",
        "defaults: [{task: ../V7}]",
        "defaults: [foo]",
        "defaults: [{task: V0}, {task: V0}]",
        "defaults: [_self_, {task: V7}]",
        "/etc/passwd",
        "runtime: {steps: true}",
        "robot: {name: custom}",
        "algorithm: {lr: .inf}",
        "algorithm: {lr: .nan}",
        "unknown: {foo: 2}",
        "task: {}\n---\nenv: {}",
        "task: !!python/object:example {}",
        "a: " * 20,
        "runtime: {steps: 0}",
        "model: {pool: 2.5}",
        "layers: [{activation: relu}]",
    ],
)
def test_deny_unregistered_yaml(text):
    with pytest.raises(RecipeError):
        seed_recipe("V0", text)


def test_explicit_contracts_at_plan_boundary():
    root = seed_recipe()
    with pytest.raises(RecipeError, match="控制"):
        compile_recipe(
            extend_recipe(root, "ILController", dict(control="angular_rate"))
        )
    for task in ("V0", "V4", "V7"):
        node = extend_recipe(seed_recipe(task), "ILEnv", dict(differentiable="false"))
        if task == "V0":
            assert not compile_recipe(node)["config"]["env"]["differentiable"]
        else:
            with pytest.raises(RecipeError, match="BPTT"):
                compile_recipe(node)


def test_inherited_layer_keeps_its_position():
    base = seed_recipe(
        "V0", "layers: [{width: 16, activation: relu}, {width: 32, activation: tanh}]"
    )
    first = extend_recipe(base, "ILLinear", dict(width="inherit", activation="inherit"))
    plan = compile_recipe(extend_recipe(first, "ILLinear", dict(width="128")))
    assert [layer["width"] for layer in plan["config"]["layers"]] == [16, 128]


@pytest.mark.parametrize(
    "field",
    [
        "runtime: {steps: 010}",
        "runtime: {steps: 1:30}",
        "env: {differentiable: yes}",
        " " * 32769,
    ],
)
def test_ambiguous_or_oversized_input_rejected(field):
    with pytest.raises(RecipeError):
        load_yaml(field)
