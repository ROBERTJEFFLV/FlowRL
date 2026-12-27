"""Exercise the production bundle on a disposable local server with an empty project.
Use a Playwright environment. Only the browser creates or modifies the graph.
Read the resulting reports to verify the effects of the UI actions.
"""

import argparse
import json
import math
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright, expect

from check_execution import compare as check_wires, detailed, read
from gui_algorithms import p0
from gui_canvas import Canvas
from gui_round2 import perturb


def report(run):
    d = json.loads((run / "report.json").read_text())
    assert d["status"] == "completed"
    return d


def exercise(tab, url, out):
    s = Canvas(tab, out, 0)
    tab.set_default_timeout(20000)
    tab.goto(url)
    s.pause(1600)
    entry = tab.locator("script[src]").first.get_attribute("src")
    print("bundle", entry)
    p0(s)
    s.set("RLOptimize", repeats=2)
    s.set("RLSample", steps=8, updates=1)
    s.arrange()
    s.execute("preview", "pre", audit="full")
    run = s.execute("train", "on", eval_steps=0)
    original = report(run)["history"][0]["steps"]
    assert len(original) == 2
    assert (run / "initial.pt").is_file() and (run / "batch.pt").is_file()
    s.arrange()
    source = s.node("RLInput").get_attribute("data-id") + ".vector"
    s.button("运行结果与梯度").click()
    s.hit("追踪与对比")
    s.dialog.get_by_label("载入本次完整报告").set_input_files(
        str(run.resolve() / "report.json")
    )
    expect(s.dialog.get_by_text("本次报告已载入", exact=True)).to_be_visible()
    s.hit("数据示波器")
    scope = s.dialog.get_by_role("region", name="连线数据示波器")
    scope.get_by_role("combobox", name="输出端口").select_option(source)
    scope.get_by_role("combobox", name="阶段").select_option("collect")
    expect(scope.get_by_role("img", name="分量随时间步的变化")).to_be_visible()
    cursor = scope.get_by_role("slider", name="示波器游标")
    expect(cursor).to_have_attribute("max", "7")
    scope.get_by_role("button", name="后一点").click()
    expect(cursor).to_have_value("1")
    s.shot("scope-wave")
    scope.get_by_role("button", name="分布").click()
    expect(scope.get_by_role("img", name="窗口内分量值分布")).to_be_visible()
    s.shot("scope-histogram")
    s.hit("关闭结果")
    s.pause(300)
    ids = [s.node(k).get_attribute("data-id") for k in ("Shared", "Actor", "Critic")]
    s.finish("P0")
    export = out / "P0.json"
    wiring = check_wires(export, run)
    ports = detailed(read(export), read(run / "execution.json"))
    print("Verified wires and execution", wiring, ports)
    s.arrange()
    assert ids == [
        s.node(k).get_attribute("data-id") for k in ("Shared", "Actor", "Critic")
    ]
    batch = str(run.resolve() / "batch.pt")
    for name, compare in (("compare", True), ("repeat", True), ("forward", False)):
        check = report(
            s.execute(
                "train",
                name,
                fixed_batch=batch,
                compare_policy=compare,
                forward_only=not compare,
            )
        )
        assert check["canvas"]["intent"] == ("compare" if compare else "forward")
        assert check["canvas"]["version"] == check["canvas"]["environment_steps"] == 0
        assert not check["checkpoint"]
        for step in check["history"][0]["steps"]:
            assert not step["delta"]
            assert math.isclose(original[0]["loss"], step["loss"], abs_tol=1e-6)
    s.set("FlowRLRun", forward_only=False)
    stats = {"bundle": entry, "readonly_version": 0, "loss": original[0]["loss"]}
    value = s.node("RLClip").get_attribute("data-id") + ".value"

    def backward(label):
        result = report(s.execute("train", label + "-grad", backward_only=True))
        canvas = result["canvas"]
        assert canvas["intent"] == "backward" and not result["checkpoint"]
        assert canvas["version"] == canvas["environment_steps"] == 0
        step = result["history"][0]["steps"][0]
        assert step["order"] == ["zero_grad", "backward", "clip"]
        assert not any(step["delta"].values())
        assert math.isclose(step["loss"], stats["loss"], abs_tol=1e-6)
        grad = step["paths"][value][ids[0]]
        stats[label + "_value_grad"] = grad
        if label == "cut":
            assert grad is None
        else:
            assert grad > 0 and math.isclose(grad, original[0]["paths"][value][ids[0]], abs_tol=1e-6)

    backward("before")

    def probe(mode, label):
        backward(label)
        result = report(s.execute(mode, label, backward_only=False))
        assert not result["canvas"]["environment_steps"]
        steps = result["history"][0]["steps"]
        rows = steps[0]["edge_gradients"]
        assert math.isclose(steps[0]["loss"], original[0]["loss"], abs_tol=1e-6)
        if label == "cut":
            assert any(
                r["source"] == ids[0] + ".out" and r["state"] == "无路径" for r in rows
            )
            assert any(r["target"] == ids[1] + ".x" and r["norm"] > 0 for r in rows)
            s.button("运行结果与梯度").click()
            s.pause(540)
            tab.get_by_role("button", name="在画布显示梯度").first.click()
            legend = tab.get_by_role("region", name="画布梯度图例")
            expect(legend).to_contain_text(f"{len(rows)}/{len(rows)} 条")
            s.pause(600)
            wires = tab.locator(".react-flow__edge-path").evaluate_all(
                "ls=>ls.map(l=>l.getAttribute('style')||'')"
            )
            assert any("9, 5" in x or "9 5" in x for x in wires)
            assert any("--status-success" in x for x in wires)
            stats["mapped"] = len(rows)
            s.shot("gradient-map")
            size = tab.viewport_size
            tab.set_viewport_size({"width": 1366, "height": 768})
            s.pause(450)
            tab.locator('button[title="Fit View"]').click()
            s.pause(500)
            s.shot("gradient-fit-small")
            box = legend.bounding_box()
            for card in tab.locator(".react-flow__node").all():
                rect = card.bounding_box()
                if rect["x"] < box["x"] + box["width"] and rect["x"] + rect["width"] > box["x"]:
                    assert rect["y"] >= box["y"] + box["height"], card.inner_text()
            tab.set_viewport_size(size)
            s.set("RLDetach", mode="scale", factor=1)
            expect(legend).to_have_count(0)
        else:
            assert label == "back"
            assert any(r["target"] == ids[2] + ".x" and r["norm"] > 0 for r in rows)
            assert len(steps) == len(original)
            for old, new in zip(original, steps):
                assert math.isclose(old["loss"], new["loss"], abs_tol=1e-6)
                for key in ids:
                    assert math.isclose(
                        old["delta"][key], new["delta"][key], abs_tol=1e-6
                    )
            stats["restored_steps"] = len(steps)

    perturb(s, probe, short=True)
    restored = report(s.execute("preview", "online", fixed_batch=""))
    assert not restored["canvas"]["offline"]
    assert restored["hardware"]["device"] == report(run)["hardware"]["device"]
    assert restored["physics"]["device"] == report(run)["physics"]["device"]
    s.set("FlowRLRun", mode="train")
    s.save()
    s.export("P0-restored")
    s.button("關閉「P0」").click()
    (out / "result.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8150)
    parser.add_argument("--browser")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.out:
        Path("runs/ui").mkdir(exist_ok=True, parents=True)
        args.out = Path(tempfile.mkdtemp(prefix="gradient-", dir="runs/ui"))
    print("Screenshots in", args.out)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.browser)
        tab = browser.new_page(viewport=dict(width=1920, height=1080), locale="zh-CN")
        try:
            exercise(tab, f"http://127.0.0.1:{args.port}", args.out)
        except Exception:
            tab.screenshot(path=args.out / "problem.png")
            raise
        finally:
            browser.close()
