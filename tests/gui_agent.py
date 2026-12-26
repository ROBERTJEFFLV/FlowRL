"""Build a broken graph from blank and repair it through FlowRL's local advisor.

Point --port at an isolated, empty Codefy server, with no user project open.
"""

import argparse
import json
from pathlib import Path
import tempfile

from playwright.sync_api import expect, sync_playwright

from gui_algorithms import p0
from gui_canvas import Canvas
from gui_round2_modules import unlink


def exercise(page, url, out):
    s = Canvas(page, out, 0)
    page.set_default_timeout(16000)
    page.goto(url)
    s.pause(1600)
    p0(s)
    s.arrange()
    unlink(s, "Shared", "x")
    s.link("RLInput.next", "Shared.x")
    s.arrange()
    s.node("FlowRLRun").click(position={"x": 40, "y": 26})
    s.pause(450)
    s.node("FlowRLRun").dblclick(position={"x": 40, "y": 26})
    s.button("Agent 接线预检").click()
    expect(s.dialog).to_contain_text("未来信息")
    expect(s.dialog).to_contain_text("替换 .next")
    s.shot("agent-review")
    s.button("应用此接线").click()
    expect(s.dialog).to_contain_text("已改一条连线")
    s.button("Agent 接线预检").click()
    expect(s.dialog).to_contain_text("静态检查通过")
    s.shot("agent-fixed")
    page.keyboard.press("Escape")
    s.arrange()
    run = s.execute("preview", "agent-preview")
    report = json.loads((run / "report.json").read_text())
    assert (
        report["status"] == "completed" and report["canvas"]["environment_steps"] == 1
    )
    print("Repaired in the editor, one-step preview completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8150)
    parser.add_argument("--browser")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.out:
        Path("runs/ui").mkdir(exist_ok=True, parents=True)
        args.out = Path(tempfile.mkdtemp(prefix="agent-", dir="runs/ui"))
    print("Screenshots in", args.out)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.browser)
        tab = browser.new_page(viewport=dict(width=1920, height=1080), locale="zh-CN")
        try:
            exercise(tab, f"http://127.0.0.1:{args.port}", args.out)
        except Exception:
            tab.screenshot(path=args.out / "problem.png")
            print(tab.locator("body").inner_text()[-1100:])
            raise
        finally:
            browser.close()
