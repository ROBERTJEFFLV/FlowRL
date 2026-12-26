"""P1 from a blank disposable FlowRL project. Local browser actions only."""

from pathlib import Path
import argparse
from playwright.sync_api import expect, sync_playwright
from gui_canvas import Canvas


def cnn(s, name):
    s.add("SequentialModel")
    s.empty("CNN " + name, "3x64x32")
    s.append(
        "Conv2d", in_channels=3, out_channels=4, kernel_size=4, stride=4, padding=0
    )
    s.append("ReLU")
    s.append("Flatten")
    s.append("Linear", in_features=512, out_features=16)
    s.append("ReLU")
    panel = s.role("complementary", name="逐层检查")
    expect(panel).to_contain_text("数值前向通过")
    expect(panel).to_contain_text("8404")
    s.shot("02-cnn-" + name)
    s.commit()


def add_vision(s, label, left):
    cnn(s, label)
    s.add("RLCrop", "Crop" + label, left=left)
    s.add("RLNetwork", "Model" + label)
    s.add("RLCall", "Encode" + label)
    s.arrange()
    s.link("RLInput.pixels", "Crop" + label + ".x")
    s.link("Crop" + label + ".out", "Encode" + label + ".x")
    s.link("CNN " + label + ".model", "Model" + label + ".network")
    s.link("Model" + label + ".model", "Encode" + label + ".model")
    s.save()


def inputs(s, name):
    s.begin(name)
    s.add("Start")
    s.add(
        "FlowRLEnv",
        env_id="FlowRL-CameraPendulum-v0",
        obs_key="cart",
        image_key="camera",
    )
    s.add("FlowRLRun")
    s.add("RLInput")
    s.arrange()
    s.links("""開始.trigger FlowRLEnv.__trigger
FlowRLEnv.env FlowRLRun.env""")
    s.save()
    s.shot("01-inputs")
    add_vision(s, "A", 0)
    add_vision(s, "B", 32)
    s.arrange()
    s.shot("03-branches")


def fuse(s):
    p = s.page
    s.add("PythonScript", "Pair")
    s.choose("Pair")
    editor = p.locator(".cm-content")
    editor.click()
    p.keyboard.press("Control+a")
    p.keyboard.insert_text("""def run(inputs, params):
    def pair(a, b):
        return (a + 2 * b, 3 * a - b)
    return {"out1": pair}""")
    s.pause(900)
    s.shot("04-function")
    s.clear()
    s.add("RLFunction", "Mix")
    s.add("RLJoin", "Vision")
    s.add("RLJoin", "Features")
    s.arrange()
    s.links("""Pair.out1 Mix.fn
EncodeA.out Mix.a
EncodeB.out Mix.b
Mix.out Vision.a
Mix.second Vision.b
Vision.out Features.a
RLInput.vector Features.b""")
    s.save()


def heads(s):
    s.add("RLLayer", "Actor", kind="actor")
    s.add("RLLayer", "Critic", kind="critic")
    s.add("RLLayer", "Predict", kind="linear", width=2)
    s.add("RLMath", "Error", op="mse")
    s.add("RLDetach", "Cut")
    s.arrange()
    s.links("""Features.out Actor.x
Features.out Critic.x
Features.out Cut.x
Cut.out Predict.x
Predict.out Error.a
RLInput.next Error.b""")
    s.save()


def optimize(s):
    s.add("RLSample")
    s.add("RLClip")
    s.add("RLSum")
    s.add("RLOptimize")
    s.arrange()
    s.links("""Actor.out RLSample.actor
Critic.out RLSample.critic
RLSample.batch RLClip.batch
RLSample.batch FlowRLRun.rollout
RLClip.policy RLSum.a
RLClip.value RLSum.b
RLClip.entropy RLSum.c
Error.out RLSum.d
RLSum.out RLOptimize.loss
RLOptimize.step FlowRLRun.optimize""")
    s.arrange()
    s.save()
    s.shot("05-train-graph")


def ready(s):
    if s.button("收合面板").count():
        s.button("收合面板").click()
        s.pause(420)
    s.clear()
    s.page.locator("button[title='Fit View']").click()
    s.pause(550)


def execute(s, label, mode="preview", **params):
    from shutil import copyfile

    run = s.execute(mode, label, **params)
    folder = s.out / label
    folder.mkdir(exist_ok=True)
    s.export(label + "/graph")
    for pattern in (
        "execution.json",
        "plan.json",
        "report.json",
        "first_frame.png",
        "metrics.jsonl",
        "grad-*.pt",
        "batch.pt",
        "initial.pt",
        "latest.pt",
    ):
        for src in run.glob(pattern):
            copyfile(src, folder / src.name)
    ready(s)
    return run


def replace(s, a, b):
    def center(port, side):
        name, key = port.split(".")
        box = (
            s.node(name)
            .locator(f'.react-flow__handle.{side}[data-handleid="{key}"]')
            .bounding_box()
        )
        return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2

    edges = s.page.locator(".react-flow__edge")
    old = edges.count()
    x, y = center(a, "source")
    u, v = center(b, "target")
    s.mouse.move(x, y)
    s.mouse.down()
    s.mouse.move((x + u) / 2, (y + v) / 2, steps=5)
    s.mouse.move(*center(b, "target"), steps=8)
    s.mouse.move(*center(b, "target"))
    s.mouse.up()
    s.pause(325)
    expect(edges).to_have_count(old)


def perturb(s, checkpoint):
    execute(s, "09-reference", checkpoint=str(checkpoint))
    s.set("CropA", left=4)
    execute(s, "10-A")
    s.set("CropA", left=0)
    s.set("CropB", left=27)
    execute(s, "11-B")
    s.set("CropB", left=32)
    ready(s)
    replace(s, "EncodeB.out", "Mix.a")
    replace(s, "EncodeA.out", "Mix.b")
    s.export("swap")
    execute(s, "12-swapped")
    replace(s, "EncodeA.out", "Mix.a")
    replace(s, "EncodeB.out", "Mix.b")
    s.set("FlowRLRun", checkpoint="", mode="train", eval_steps=0)
    s.save()
    ready(s)


def copy_and_limit(s):
    s.clear()
    s.choose("CNN A")
    s.node("ModelA").click(modifiers=["Shift"], position={"x": 12, "y": 6})
    expect(s.page.locator(".react-flow__node.selected")).to_have_count(2)
    s.page.keyboard.press("Control+c")
    s.page.keyboard.press("Control+v")
    s.pause(400)
    s.arrange()
    s.shot("13-copy")
    for original, new in (("CNN A", "CNN Copy"), ("ModelA", "Copy")):
        item = (
            s.page.locator(".react-flow__node")
            .filter(has=s.page.get_by_text(original, exact=True))
            .last
        )
        item.click(button="right", position={"x": 12, "y": 6})
        s.click("重新命名")
        s.prompt(new)
    s.arrange()
    replace(s, "Copy.model", "EncodeB.model")
    s.arrange()
    s.link("ModelA.model", "RLOptimize.parameters")
    s.arrange()
    s.export("P1_Copy")
    execute(s, "13-only-A", "train")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="P1_Camera")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8141)
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        p = browser.new_page(viewport={"width": 3200, "height": 2060}, locale="zh-CN")
        s = Canvas(p, args.output, 0)
        p.goto(f"http://127.0.0.1:{args.port}/")
        s.pause(1650)
        inputs(s, args.name)
        fuse(s)
        heads(s)
        optimize(s)
        execute(s, "preview")
        training = execute(s, "train", "train", eval_steps=0)
        s.finish(args.name)
        ready(s)
        execute(
            s, "eval", "eval", checkpoint=str(training / "latest.pt"), eval_steps=16
        )
        perturb(s, training / "initial.pt")
        copy_and_limit(s)
        browser.close()


if __name__ == "__main__":
    main()
