from pathlib import Path
import pytest

from flowrl_instinct.recipe import (
    compile_recipe,
    extend_recipe,
    seed_recipe,
    RecipeError,
)


def compile_demo(task, *ops):
    recipe = seed_recipe(task)
    for kind, params in ops:
        recipe = extend_recipe(recipe, kind, params)
    return compile_recipe(recipe)


@pytest.mark.parametrize(
    "task,algorithm,unit,grad",
    [
        ("V0", "ppo", "m/s", False),
        ("V4", "bptt", "m/s", True),
        ("V7", "bptt", "rad/s", True),
    ],
)
def test_ready_examples(task, algorithm, unit, grad):
    text = (
        Path(__file__).parents[1] / "examples/instinct" / (task + ".yaml")
    ).read_text()
    plan = compile_recipe(seed_recipe("V0", text))
    assert plan["config"]["algorithm"]["name"] == algorithm
    assert plan["contract"]["needs_physics_grad"] == grad
    assert plan["contract"]["unit"] == unit
    assert not plan["contract"]["native_sampler_verified"]
    assert not plan["contract"]["native_optimizer_verified"]
    assert plan["stage"] == "plan" and not plan["executed"]


def test_control_cost_and_frame_cannot_be_inferred_from_three_columns():
    ops = [
        ("ILController", {"control": "velocity"}),
        ("ILModel", {"control": "velocity"}),
    ]
    for count, code in [(1, "control"), (2, "cost")]:
        with pytest.raises(RecipeError) as info:
            compile_demo("V7", *ops[:count])
        assert info.value.code == code and "ILReward" in info.value.modules
    with pytest.raises(RecipeError) as info:
        compile_demo("V7", ("ILModel", {"frame": "world"}))
    assert info.value.code == "control"


def test_joint_encoder_and_explicit_zero():
    with pytest.raises(RecipeError, match="观测"):
        compile_demo("V0", ("ILModel", {"encoder": "mlp"}))
    plan = compile_demo(
        "V0",
        ("ILModel", {"encoder": "mlp"}),
        ("ILEnv", {"observation": "state"}),
        ("ILLoss", {"name": "smooth", "weight": "0"}),
    )
    assert plan["contract"]["smooth_weight"] == 0
    with pytest.raises(RecipeError, match="平滑"):
        compile_recipe(seed_recipe("V0", "losses: []"))
    with pytest.raises(RecipeError, match="额外"):
        compile_demo(
            "V0", ("ILReward", {"name": "effort", "weight": "1", "control": "velocity"})
        )


def test_sequence_preserves_order_and_blocks_duplicates():
    one = ("ILReward", {"name": "tracking", "weight": "2"})
    layers = [("ILLinear", {"width": str(n), "activation": "relu"}) for n in (128, 64)]
    plan = compile_demo(
        "V4",
        *layers,
        one,
        ("ILReward", {"name": "effort", "weight": "-0.1", "control": "velocity"}),
        ("ILLoss", {"name": "tracking", "weight": "1"}),
    )
    assert [r["width"] for r in plan["config"]["layers"]] == [128, 64]
    assert [r["name"] for r in plan["config"]["losses"]] == ["smooth", "tracking"]
    assert [r["weight"] for r in plan["config"]["rewards"]] == [2, -0.1]
    with pytest.raises(RecipeError, match="重复"):
        compile_demo("V4", one, one)
    with pytest.raises(RecipeError, match="重复"):
        compile_recipe(
            seed_recipe(
                "V4",
                "rewards:\n"
                + "  - {name: tracking, weight: 1, control: velocity}\n" * 2,
            )
        )
    with pytest.raises(RecipeError):
        compile_demo("V7", ("ILReward", {"script": "custom"}))
    with pytest.raises(RecipeError):
        compile_demo("V7", ("ILAlgorithm", {"name": "ppo"}))
