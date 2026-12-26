"""Build an editable feedback simulator in an empty, disposable UI workspace."""

import argparse
import json
import math
import tempfile
from pathlib import Path

from check_execution import compare, detailed, read
from gui_algorithms import base, block, layer
from gui_algorithms import math as math_node
from gui_canvas import Canvas
from gui_gradients import report
from playwright.sync_api import sync_playwright


def exercise(tab, url, out, pendulum=False, shared=False):
    s = Canvas(tab, out, 0)
    tab.set_default_timeout(16000)
    tab.goto(url)
    s.pause(1600)
    entry = tab.locator("script[src]").first.get_attribute("src")
    print("bundle", entry)
    name = "ActorLab" if shared else "PendulumLab" if pendulum else "LoopLab"
    base(s, name, "TorchRL-Pendulum-v0" if pendulum else "CartPole-v1")
    if pendulum:
        s.set("FlowRLEnv", num_envs=8)

    control = (
        [("RLCall", "Controller", {}), ("RLAction", None, {"deterministic": True})]
        if shared
        else [layer("Controller", "linear", width=1 if pendulum else 4)]
    )
    action = "RLAction.action" if shared else "Controller.out"
    owner = "Collector" if shared else "Controller"
    extra = (
        "Collector.model Controller.model\nController.out RLAction.x" if shared else ""
    )
    block(
        s,
        [
            layer("Collector", "actor"),
            ("RLSample", None, {"steps": 4, "updates": 1}),
            ("RLLoopFields", None, {}),
            *control,
        ],
        f"""RLInput.vector Collector.x
Collector.out RLSample.actor
RLSample.batch FlowRLRun.rollout
RLLoopFields.state Controller.x
{extra}""",
    )
    if pendulum:
        dynamics = ("RLPendulum", "Physics", {})
        wires = f"""RLLoopFields.state Physics.state
{action} Physics.action
Physics.next_state RLLoop.next_state
Physics.reward Penalty.a"""
    else:
        dynamics = math_node("Physics", "add")
        wires = """RLLoopFields.state Physics.a
Controller.out Physics.b
Physics.out RLLoop.next_state
Physics.out Penalty.a"""
    block(
        s,
        [
            dynamics,
            math_node("Penalty", "negative" if pendulum else "square"),
            ("RLLoop", None, {"horizon": 3}),
            ("RLOptimize", None, {"minibatch_envs": 4} if pendulum else {}),
        ],
        f"""RLInput.vector RLLoop.initial
{wires}
{action} RLLoop.action
Penalty.out RLLoop.cost
RLLoop.loss RLOptimize.loss
{owner}.model RLOptimize.parameters
RLOptimize.step FlowRLRun.optimize""",
    )
    s.arrange()
    s.execute("preview", "pre", audit="full")
    run = s.execute("train", "full", eval_steps=0)
    s.finish(name)
    export = out / (name + ".json")
    wiring = compare(export, run)
    ports = detailed(read(export), read(run / "execution.json"))
    print("Verified wires and execution", wiring, ports)
    s.arrange()
    model = s.node(owner).get_attribute("data-id")
    collector = s.node("Collector").get_attribute("data-id")
    steps = report(run)["history"][0]["steps"]
    if pendulum:
        assert [(r["minibatch"], r["environments"]) for r in steps] == [(1, 4), (2, 4)]
    ref = steps[0]
    for step in steps:
        assert step["action_grad"] > 0 and step["delta"][model] > 0
        if shared:
            assert set(step["delta"]) == {collector}
        else:
            assert step["delta"][collector] == 0
    results = {
        "bundle": entry,
        "loss": ref["loss"],
        "grad": ref["norm"],
        "action_grad": ref["action_grad"],
        "updated": owner,
        "delta": [s["delta"][model] for s in steps],
    }
    for label, bptt in (("cut", 1), ("restored", 0)):
        s.arrange()
        s.set("RLLoop", bptt=bptt)
        s.arrange()
        fixed_run = s.execute(
            "train",
            label,
            fixed_batch=str(run.resolve() / "batch.pt"),
            backward_only=True,
        )
        data = report(fixed_run)
        assert data["canvas"]["environment_steps"] == 0 and not data["checkpoint"]
        step = data["history"][0]["steps"][0]
        assert all(delta == 0 for delta in step["delta"].values())
        assert math.isclose(step["loss"], ref["loss"], abs_tol=1e-6)
        assert math.isclose(step["norm"], ref["norm"], abs_tol=1e-6) == (bptt == 0)
        results[label] = {"loss": step["loss"], "grad": step["norm"]}
    print(results)
    (out / "loop-result.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8150)
    parser.add_argument("--browser")
    parser.add_argument("--pendulum", action="store_true")
    parser.add_argument(
        "--shared",
        action="store_true",
        help="Reuse the collecting actor inside the pendulum loop",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.shared and not args.pendulum:
        parser.error("--shared requires --pendulum")
    if not args.out:
        Path("runs/ui").mkdir(exist_ok=True, parents=True)
        args.out = Path(tempfile.mkdtemp(prefix="loop-", dir="runs/ui"))
    print("Screenshots in", args.out)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.browser)
        tab = browser.new_page(viewport={"width": 1920, "height": 1080}, locale="zh-CN")
        try:
            exercise(
                tab,
                f"http://127.0.0.1:{args.port}",
                args.out,
                args.pendulum,
                args.shared,
            )
        except Exception:
            tab.screenshot(path=args.out / "problem.png")
            raise
        finally:
            browser.close()
