"""Mouse-only canvas tests for a disposable local CodefyUI workspace.

Use a server on 8141 with its own FLOWRL_CODEFY_DATA and CODEFYUI_PROJECTS_ROOT.
Run via a Python installation with Playwright and its Chromium browser.
"""

import argparse
import json
import math
from pathlib import Path
import re

from playwright.sync_api import expect, sync_playwright
import gui_external as ui


def center(handle):
    b = handle.bounding_box()
    return b["x"] + b["width"] / 2, b["y"] + b["height"] / 2


def port(s, node, name):
    return s.node(node).locator(f'.react-flow__handle[data-handleid="{name}"]')


def hit(handle):
    return handle.evaluate(
        """element => {
            const b = element.getBoundingClientRect();
            const target = document.elementFromPoint(b.x + b.width/2, b.y + b.height/2);
            return element.contains(target) ? 'hit' : target?.tagName;
        }"""
    )


def wire(s, start, end):
    # At the edge of the viewport React Flow may pan during a drag.
    # Follow the actual port under the mouse instead of its old position.
    assert hit(start) == hit(end) == "hit"
    x, y = center(start)
    u, v = center(end)
    s.mouse.move(x, y)
    s.mouse.down()
    s.mouse.move((x + u) / 2, (y + v) / 2, steps=6)
    s.mouse.move(*center(end), steps=9)
    s.mouse.move(*center(end))
    s.mouse.up()
    expect(s.page.locator(".react-flow__edge")).to_have_count(1)


def zoom(s):
    transform = s.page.locator(".react-flow__viewport").get_attribute("style")
    return float(re.search(r"scale\(([^)]+)", transform)[1])


def measure(s):
    p = s.page
    h = port(s, ui.ENV, "env")
    s.pause(300)
    box = h.bounding_box()
    s.pause(160)
    assert box == h.bounding_box(), "port still moving"
    assert hit(h) == "hit", f"env port intercepted by {hit(h)}"
    rects = {}
    for name, selector in (
        ("canvas", ".react-flow"),
        ("mini", ".react-flow__minimap"),
        ("controls", ".react-flow__controls"),
        ("inspector", '[class*="_rightColumn_"]'),
        ("drawer", 'button[title$="面板"]'),
    ):
        loc = p.locator(selector).first
        if name == "drawer":
            loc = loc.locator("../../..")
        rects[name] = loc.bounding_box() if loc.count() else None
    assert rects["inspector"], "inspector must stay open"
    rects.update(node=s.node(ui.ENV).bounding_box(), port=box, hit=hit(h), zoom=zoom(s))
    return rects


def blank(browser, url, out, w, h):
    p = browser.new_page(viewport={"width": w, "height": h}, locale="zh-CN")
    s = ui.Studio(p, out, 0)
    p.goto(url)
    s.pause(900)
    s.click("空白圖")
    s.tab("節點")
    expect(p.locator(".react-flow__node")).to_have_count(0)
    return s


def case(browser, url, out, w, h, factor, execute=False):
    s = blank(browser, url, out, w, h)
    p = s.page
    label = f"{w}x{h}-{factor * 100:.0f}"
    result = {
        "viewport": p.viewport_size,
        "bundle": p.locator("script[src]").first.get_attribute("src"),
    }
    try:
        s.shot(label + "-blank")
        if factor != zoom(s):
            s.mouse.move(530, 330)
            s.mouse.wheel(0, -math.log2(factor / zoom(s)) / 0.002)
            s.pause(340)
        assert abs(zoom(s) - factor) < 0.001
        s.drag(ui.ENV, w - 420, h - 187, ui.ENV)
        s.choose(ui.ENV)
        s.pause(470)
        field = s.role("textbox").nth(1)
        field.click()
        expect(field).to_be_focused()
        result["selected"] = measure(s)
        assert abs(zoom(s) - factor) < 0.001
        s.shot(label + "-selected")
        s.drag(ui.RUN, 540 if w > 1500 else 380, 165 if w > 1500 else 138, ui.RUN)
        wire(s, port(s, ui.ENV, "env"), port(s, ui.RUN, "env"))
        result["wired"] = measure(s)
        s.shot(label + "-wired")
        s.button("展開面板").click()
        result["drawer"] = measure(s)
        p.locator('button[title="Fit View"]').click()
        result["fit"] = measure(s)
        s.shot(label + "-fit")
        p.locator('button[title^="收合側邊欄"]').click()
        result["sidebar_closed"] = measure(s)
        s.button("收合面板").click()
        result["bottom_closed"] = measure(s)
        if execute:
            s.tab("節點")
            s.clear()
            s.drag("Start", 475, 148, "Start")
            s.layout()
            p.locator('button[title="Fit View"]').click()
            s.pause(530)
            from gui_canvas import Canvas

            Canvas.wire(s, "開始", "trigger", ui.ENV, "__trigger")
            result["edges"] = p.locator(".react-flow__edge").count()
            assert result["edges"] == 2
            s.button("▶ 執行").click()
            s.pause(520)
            expect(s.button("▶ 執行")).to_be_visible(timeout=60000)
            s.button("运行详情").click()
            expect(s.dialog).to_contain_text("首个实际样本")
            result["preview"] = s.dialog.inner_text()
            assert "preview" in result["preview"]
            s.shot(label + "-preview")
            s.hit("关闭结果")
            s.button("匯出").click()
            with p.expect_download() as saved:
                s.click("匯出為 JSON")
                s.prompt(label + "-graph")
            saved.value.save_as(out / (label + "-graph.json"))
            assert p.viewport_size == {"width": w, "height": h}
        print(label, "OK", flush=True)
    except Exception:
        s.shot(label + "-failure")
        raise
    finally:
        (out / (label + ".json")).write_text(json.dumps(result, indent=2) + "\n")
        p.close()


def threshold(browser, url, out):
    s = blank(browser, url, out, 1920, 1080)
    s.drag(ui.ENV, 1500, 893, ui.ENV)
    s.choose(ui.ENV)
    s.pause(450)
    rows = []
    for width, height, visible in (
        (1584, 1080, True),
        (1583, 1080, False),
        (1584, 1080, True),
        (1650, 509, True),
        (1650, 508, False),
        (1650, 509, True),
    ):
        s.page.set_viewport_size({"width": width, "height": height})
        row = measure(s)
        assert (row["mini"] is not None) == visible, row
        rows.append({"viewport": s.page.viewport_size, **row})
    (out / "threshold.json").write_text(json.dumps(rows, indent=2) + "\n")
    s.page.close()


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--port", type=int, default=8141)
    arg.add_argument("--output", type=Path, required=True)
    arg.add_argument(
        "--execute",
        action="store_true",
        help="Preview at each fixed screen size, skipping resize boundaries",
    )
    args = arg.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        url = f"http://127.0.0.1:{args.port}/"
        for width, height in ((1920, 1080), (1366, 768)):
            for scale in (1, 0.75, 1.25):
                case(browser, url, args.output, width, height, scale, args.execute)
        if not args.execute:
            threshold(browser, url, args.output)
        browser.close()


if __name__ == "__main__":
    main()
