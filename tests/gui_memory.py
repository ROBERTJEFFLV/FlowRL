"""Real browser workflow for the memory and gate experiments on a fresh project."""

import argparse
from pathlib import Path
from shutil import copyfile

from playwright.sync_api import expect, sync_playwright
from gui_canvas import Canvas


def camera(s, name="P2_GRU"):
    s.begin(name)
    s.add("Start")
    s.add(
        "FlowRLEnv",
        env_id="FlowRL-CameraPendulum-v0",
        obs_key="cart",
        image_key="camera",
        max_steps=5,
    )
    s.add("RLInput")
    s.add("RLLayer", "CNN", kind="cnn")
    s.add("RLGRU", hidden=8, layers=2, bptt=2, sequence=4)
    s.arrange()
    s.links("""開始.trigger FlowRLEnv.__trigger
RLInput.pixels CNN.x
CNN.out RLGRU.x""")
    s.shot("first-wires")
    s.add("RLLayer", "Actor", kind="actor")
    s.add("RLLayer", "Critic", kind="critic")
    s.add("RLSample", steps=7, updates=2)
    s.arrange()
    s.links("""RLGRU.y Actor.x
RLGRU.y Critic.x
Actor.out RLSample.actor
Critic.out RLSample.critic""")
    s.add("RLClip")
    s.add("RLSum")
    s.add("RLOptimize")
    s.add("FlowRLRun")
    s.arrange()
    s.links("""FlowRLEnv.env FlowRLRun.env
RLSample.batch FlowRLRun.rollout
RLSample.batch RLClip.batch
RLClip.policy RLSum.a
RLClip.value RLSum.b
RLSum.out RLOptimize.loss
RLOptimize.step FlowRLRun.optimize""")
    s.arrange()
    s.save()


def run(s, mode, label, **params):
    s.arrange()
    root = s.execute(mode, label, **params)
    target = s.out / label
    target.mkdir(exist_ok=True)
    for f in root.iterdir():
        if (
            f.name
            in (
                "plan.json",
                "execution.json",
                "report.json",
                "metrics.jsonl",
                "first_frame.png",
            )
            or f.suffix == ".pt"
            and mode == "train"
        ):
            copyfile(f, target / f.name)
    return root


def variant(s, name):
    s.button("檔案").click()
    s.click("另存新檔...")
    s.prompt(name)
    s.pause(300)
    s.arrange()


def remove(s, name):
    s.choose(name)
    s.page.keyboard.press("Delete")
    expect(s.node(name)).to_have_count(0)
    s.arrange()


def check(s, name):
    run(s, "preview", name + "-preview")
    trained = run(s, "train", name + "-train", eval_steps=0)
    s.finish(name)
    run(s, "eval", name + "-eval", checkpoint=str(trained / "latest.pt"), eval_steps=6)
    s.set("FlowRLRun", mode="train", checkpoint="", eval_steps=0)
    s.save()


def swap(s, name="P2_LSTM"):
    variant(s, name)
    remove(s, "RLGRU")
    s.add("RLLSTM", hidden=12, bptt=3)
    s.add("RLState", initial=0.125, carry=False)
    s.arrange()
    s.pause(850)
    s.shot("replacement-clear")
    s.links("""CNN.out RLLSTM.x
RLState.state RLLSTM.c_in
RLLSTM.y Actor.x
RLLSTM.y Critic.x""")
    s.save()


def parallel(s, name="P2_Fusion"):
    variant(s, name)
    remove(s, "Actor")
    remove(s, "Critic")
    s.add("RLGRU", hidden=8, layers=2, bptt=2, sequence=4)
    s.add("RLJoin")
    s.add("RLLayer", "Actor", kind="actor")
    s.add("RLLayer", "Critic", kind="critic")
    s.arrange()
    s.links("""RLInput.vector RLGRU.x
RLGRU.y RLJoin.a
RLLSTM.y RLJoin.b
RLJoin.out Actor.x
RLJoin.out Critic.x
Actor.out RLSample.actor
Critic.out RLSample.critic""")
    s.save()


def action_paths(s):
    """Build and inspect the two-step calculation with ordinary tensor nodes."""
    s.begin("P2_ActionPaths")
    s.add("Start")
    s.add("TensorCreate", "T01", shape="2", fill="arange", requires_grad=True)
    s.add("TensorCreate", "Offset", shape="1", fill="ones")
    s.add("Add", "Actions")
    s.add("Split")
    s.arrange()
    s.links("""開始.trigger T01.__trigger
T01.tensor Actions.tensor_a
Offset.tensor Actions.tensor_b
Actions.tensor Split.tensor""")
    s.add("PythonScript", "State1")
    s.add("Add", "State2")
    s.add("Multiply", "Loss")
    s.add("BackwardOnce")
    s.arrange()
    s.links("""Split.chunk_0 State1.in1
State1.out1 State2.tensor_a
Split.chunk_1 State2.tensor_b
State2.tensor Loss.tensor_a
State2.tensor Loss.tensor_b
Loss.tensor BackwardOnce.tensor""")
    s.arrange()
    for cut, name in [(False, "P2_ActionPaths"), (True, "P2_ActionCut")]:
        if cut:
            variant(s, name)
        s.choose("State1")
        s.page.locator(".cm-content").click()
        s.page.keyboard.press("Control+a")
        s.page.keyboard.insert_text(
            "def run(inputs, params):\n    x = inputs['in1'] + 0.\n    return x"
            + (".detach()" if cut else "")
        )
        s.pause(700)
        s.clear()
        s.finish(name)
        s.button("設定").click()
        for key in ["錄製節點輸出", "擷取梯度"]:
            btn = s.button(key)
            if btn.get_attribute("aria-pressed") != "true":
                btn.click()
        s.page.keyboard.press("Escape")
        s.button("▶ 執行").click()
        s.pause(1250)
        expect(s.button("▶ 執行")).to_be_visible(timeout=30000)
        for label, tab, value in [
            ("Actions", "反向", "0\t6" if cut else "6\t6"),
            ("Loss", "前向", "9"),
        ]:
            s.arrange()
            s.choose(label)
            s.pause(350)
            s.click(tab)
            s.pause(500)
            text = (
                s.page.locator("body")
                .inner_text()
                .split("節點設定")[-1]
                .split("執行紀錄")[0]
            )
            (s.out / (name + "-" + label + ".txt")).write_text(text)
            s.shot(name + "-" + label)
            assert value in text.splitlines()
            s.clear()


def main(port, out, two_steps):
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(
            viewport={"width": 2690, "height": 1720}, locale="zh-CN"
        )
        s = Canvas(page, out, 0)
        page.goto(f"http://127.0.0.1:{port}/")
        s.pause(1400)
        try:
            if two_steps:
                action_paths(s)
                return
            for build, name in [
                (camera, "P2_GRU"),
                (swap, "P2_LSTM"),
                (parallel, "P2_Fusion"),
                (cell, "P2_Cell"),
                (edit, "P2_GateEdit"),
            ]:
                build(s)
                check(s, name)
        except Exception:
            s.shot("blocked")
            raise
        finally:
            browser.close()


MATH = [
    ("ResetIn", "add"),
    ("Reset", "sigmoid"),
    ("UpdateIn", "add"),
    ("Update", "sigmoid"),
    ("ResetHidden", "multiply"),
    ("CandidateIn", "add"),
    ("Candidate", "tanh"),
    ("Difference", "subtract"),
    ("Correction", "multiply"),
    ("NextHidden", "add"),
]


def gates(s, name="P2_Cell"):
    variant(s, name)
    s.add("RLGRUFields")
    for first, last, edges in [
        (
            0,
            2,
            """RLGRUFields.ir ResetIn.a
RLGRUFields.hr ResetIn.b
ResetIn.out Reset.a""",
        ),
        (
            2,
            4,
            """RLGRUFields.iz UpdateIn.a
RLGRUFields.hz UpdateIn.b
UpdateIn.out Update.a""",
        ),
        (
            4,
            7,
            """Reset.out ResetHidden.a
RLGRUFields.hn ResetHidden.b
RLGRUFields.inn CandidateIn.a
ResetHidden.out CandidateIn.b
CandidateIn.out Candidate.a""",
        ),
        (
            7,
            10,
            """RLGRUFields.prev Difference.a
Candidate.out Difference.b
Update.out Correction.a
Difference.out Correction.b
Candidate.out NextHidden.a
Correction.out NextHidden.b
NextHidden.out RLGRU.cell""",
        ),
    ]:
        for label, op in MATH[first:last]:
            s.add("RLMath", label, op=op)
        s.arrange()
        s.pause(640)
        s.links(edges)
        s.save()
    s.arrange()
    s.save()
    s.shot("cell-math")


def collapse(s, labels, name):
    s.arrange()
    for label in labels:
        s.node(label).click(modifiers=["Shift"], position={"x": 12, "y": 6})
        s.pause(120)
    expect(s.page.locator(".react-flow__node.selected")).to_have_count(len(labels))
    s.node(labels[0]).click(button="right", position={"x": 12, "y": 6})
    s.click("收合成子圖")
    s.prompt(name)
    s.pause(520)
    s.arrange()
    s.shot(name + "-collapsed")


def inspect_module(s, name):
    s.arrange()
    s.node(name).dblclick(position={"x": 25, "y": 8})
    expect(s.page.get_by_test_id("subgraph-breadcrumb")).to_be_visible()
    s.pause(380)
    s.arrange()
    s.shot(name + "-opened")


def back(s):
    s.page.get_by_test_id("subgraph-exit").click()
    s.pause(540)


def cell(s, name="P2_Cell"):
    gates(s, name)
    collapse(s, ["RLGRUFields"] + [label for label, _ in MATH], "GRU Gates")
    collapse(s, ["GRU Gates", "RLGRU"], "GRU Cell")
    s.save()
    inspect_module(s, "GRU Cell")
    inspect_module(s, "GRU Gates")
    back(s)
    back(s)
    s.arrange()
    s.save()


def edit(s):
    variant(s, "P2_GateEdit")
    inspect_module(s, "GRU Cell")
    inspect_module(s, "GRU Gates")
    edges = s.page.locator(".react-flow__edge")
    n = edges.count()
    b = s.node("UpdateIn").locator('[data-handleid="a"]').bounding_box()
    s.mouse.click(b["x"] - 19, b["y"] + b["height"] / 2)
    expect(s.page.locator(".react-flow__edge.selected")).to_have_count(1)
    s.page.keyboard.press("Delete")
    expect(edges).to_have_count(n - 1)
    s.link("RLGRUFields.ir", "UpdateIn.a")
    expect(edges).to_have_count(n)
    s.shot("edit-update")
    back(s)
    back(s)
    s.arrange()
    s.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8142)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--two-steps", action="store_true")
    args = parser.parse_args()
    main(args.port, args.out, args.two_steps)
