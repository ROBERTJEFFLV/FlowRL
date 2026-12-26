"""Reopen exports in new tabs and reject swapped semantics before evaluation."""

from pathlib import Path
import argparse
import tempfile
from playwright.sync_api import sync_playwright, expect
from gui_canvas import Canvas
from gui_round2_modules import unlink
import gui_external


def recheck(s, name, dst, bad, good, why):
    s.tab("圖表")
    with s.page.expect_file_chooser() as chooser:
        s.click("匯入...")
    chooser.value.set_files("examples/round2/" + name + ".json")
    gui_external.DEMO = name
    s.pause(1000)
    s.arrange()
    s.set(
        "FlowRLRun",
        mode="train",
        checkpoint="examples/round2/" + name + ".pt",
        eval_steps=0,
    )
    s.arrange()
    unlink(s, *dst.split("."))
    s.link(bad, dst)
    s.button("▶ 執行").click()
    s.pause(900)
    expect(s.button("▶ 執行")).to_be_visible(timeout=45000)
    s.pause(500)
    s.button("运行详情").click()
    s.pause(550)
    s.shot(name + "-blocked")
    (s.out / (name + "-blocked.txt")).write_text(s.dialog.inner_text())
    expect(s.dialog).to_contain_text(why)
    s.hit("关闭结果")
    s.arrange()
    unlink(s, *dst.split("."))
    s.link(good, dst)
    s.arrange()
    s.execute("train", name + "-continue", eval_steps=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8150)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if not args.out:
        Path("runs/ui").mkdir(parents=True, exist_ok=True)
        args.out = Path(tempfile.mkdtemp(prefix="axes-", dir="runs/ui"))
    print("Screenshots in", args.out)
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        for trial in [
            ("P4_SAC", "TD.terminated", "RLInput.reward", "RLInput.terminated", "bool"),
            ("R2_Maps", "CropA.x", "RLInput.vector", "RLInput.pixels", "空间"),
        ]:
            p = b.new_page(viewport=dict(width=1920, height=1080), locale="zh-CN")
            s = Canvas(p, args.out, 0)
            p.set_default_timeout(12000)
            p.goto(f"http://127.0.0.1:{args.port}/")
            s.pause(1450)
            try:
                recheck(s, *trial)
            except Exception:
                s.shot(trial[0] + "-error")
                print(p.locator("body").inner_text()[-420:])
                raise
            finally:
                p.close()
        b.close()
