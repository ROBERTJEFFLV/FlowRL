"""Create ordinary-screen camera graphs and inspect real runs on a disposable server."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from gui_canvas import Canvas
from gui_memory import camera, run


def ready(s):
    if s.button("收合面板").count():
        s.button("收合面板").click()
    s.clear()
    s.page.locator("button[title='Fit View']").click()
    s.pause(540)


def build(s, name):
    camera(s, name)
    s.set("RLSample", steps=8, updates=1)
    s.add("FlowRLReward", operation="delta", feature_weight=-0.5)
    s.add("RLLayer", "Predict", kind="linear", width=2)
    s.add("RLMath", "Error", op="mse")
    s.arrange()
    s.links("""FlowRLReward.reward_fn FlowRLRun.reward_fn
RLGRU.y Predict.x
Predict.out Error.a
RLInput.next Error.b
Error.out RLSum.d
RLClip.entropy RLSum.c""")
    s.set("FlowRLRun", mode="train", audit="full", eval_steps=0)
    s.arrange()
    expect(s.page.locator(".react-flow__edge")).to_have_count(20)
    s.save()
    s.shot("graph")
    s.node("FlowRLRun").click(button="right", position={"x": 12, "y": 6})
    s.click("開啟節點詳情")
    expect(s.dialog).to_contain_text("BPTT")
    s.shot("setup")
    s.page.keyboard.press("Escape")
    ready(s)


def wrap(s):
    s.node("RLGRU").click(button="right", position={"x": 12, "y": 6})
    s.click("開啟節點詳情")
    s.dialog.get_by_text("逐层结构", exact=True).click()
    expect(s.dialog).to_contain_text("第 2 层")
    s.shot("memory")
    s.hit("封装并进入子图")
    s.pause(580)
    expect(s.node("RLGRU")).to_be_visible()
    s.shot("inner")
    s.click("返回")
    s.pause(420)
    s.arrange()
    expect(s.node("RLGRU Block")).to_be_visible()
    s.shot("wrapped")


def trace(s, path):
    s.button("运行详情").click()
    s.hit("追踪与对比")
    s.dialog.locator("input[type=file]").first.set_input_files(path / "report.json")
    s.pause(480)
    for k, v in (
        ("阶段", "learn"),
        ("参数版本", "0"),
        ("环境号", "0"),
        ("时间索引", "2"),
    ):
        s.dialog.get_by_role("combobox", name=k).select_option(v)
    s.dialog.get_by_role("searchbox").fill(".y")
    s.shot("filtered")
    s.dialog.locator('tbody button[title$=".y"]').first.click()
    expect(s.dialog).to_contain_text("定位端口 · y")
    expect(s.dialog).to_contain_text("环境 0 · 时间 2")
    s.shot("jump")
    s.page.keyboard.press("Escape")
    s.click("返回")
    s.pause(500)
    ready(s)


def reward(s, path, events):
    s.button("运行详情").click()
    s.hit("样本与奖励")
    value = s.dialog.get_by_role("status", name="试算奖励")
    weight = s.dialog.get_by_role("spinbutton", name="base 试算权重")
    raw = json.loads((path / "report.json").read_text())["sample"]["terms"]["base"][
        "raw"
    ]
    expect(weight).to_have_value("1")
    s.shot("reward")
    before = float(value.inner_text())
    events.clear()
    weight.fill("2")
    after = float(value.inner_text())
    s.shot("trial")
    measurements = dict(before=before, after=after, raw=raw, events=events.copy())
    (s.out / "trial.json").write_text(json.dumps(measurements, indent=2))
    assert abs(after - before - raw) < 1e-5 and raw
    assert not events, events
    s.hit("应用到奖励节点")
    s.pause(370)
    s.export("applied")
    s.page.keyboard.press("Control+z")
    s.pause(400)
    s.export("undo")
    for label, weight in (("applied", 2), ("undo", 1)):
        graph = json.loads((s.out / (label + ".json")).read_text())
        reward = next(n for n in graph["nodes"] if n["type"] == "FlowRLReward")
        assert reward["data"]["params"]["base_weight"] == weight


def check(s, name, events):
    build(s, name)
    wrap(s)
    train = run(s, "train", "train", audit="full", eval_steps=0)
    ready(s)
    trace(s, train)
    reward(s, train, events)
    s.finish(name)
    run(s, "eval", "eval", checkpoint=str(train / "latest.pt"), eval_steps=8)
    ready(s)
    s.set("FlowRLRun", mode="train", checkpoint="", eval_steps=0)
    s.save()


def shape(s):
    """Reopen our UI export in a disposable project and repair a diagnostic failure."""
    s.tab("圖表")
    with s.page.expect_file_chooser() as chooser:
        s.click("匯入...")
    chooser.value.set_files("examples/round2/Regular1920.json")
    s.pause(820)
    for width, label in ((3, "shape-detail"), (2, "shape-repaired")):
        ready(s)
        s.set("Predict", width=width)
        s.button("▶ 執行").click()
        s.pause(950)
        expect(s.button("▶ 執行")).to_be_visible(timeout=45000)
        s.button("运行详情").click()
        s.pause(600)
        s.shot(label)
        (s.out / (label + ".txt")).write_text(s.dialog.inner_text())
        if width == 3:
            expect(s.dialog).to_contain_text("定位报错节点 Error")
            s.dialog.get_by_role("button", name="定位报错节点 Error").click()
            expect(s.dialog).to_contain_text("定位端口 · out")
            s.shot("shape-jump")
            s.page.keyboard.press("Escape")
        else:
            expect(s.dialog).to_contain_text("总损失")
            s.hit("关闭结果")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8152)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix", default="Regular")
    parser.add_argument("--shape", action="store_true")
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        sizes = [(1920, 1080)] if args.shape else [(1366, 768), (1920, 1080)]
        for w, h in sizes:
            size = {"width": w, "height": h}
            p = browser.new_page(viewport=size, locale="zh-CN")
            events = []
            p.on("request", lambda req: events.append(req.method))
            p.on(
                "websocket",
                lambda ws: ws.on("framesent", lambda f: events.append("WS")),
            )
            s = Canvas(p, args.output / str(w), 0)
            p.goto(f"http://127.0.0.1:{args.port}/")
            s.pause(1350)
            try:
                if args.shape:
                    shape(s)
                else:
                    check(s, args.prefix + str(w), events)
                assert p.viewport_size == size
            except Exception:
                s.shot("failure")
                raise
            finally:
                p.close()
        browser.close()


if __name__ == "__main__":
    main()
