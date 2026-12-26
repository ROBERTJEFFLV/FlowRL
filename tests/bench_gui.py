"""Rebuild the original FlowRL single-window benchmark from a blank project.

Only use a newly launched, private FCEUX demo with its disposable 4522 save.
Run from tests/ with a separate Playwright Python environment. No graph import.
"""

import argparse
import json
from pathlib import Path
import re
import time

from playwright.sync_api import expect, sync_playwright

import gui_external as ui


class BenchStudio(ui.Studio):
    def prepare(self):
        self.hit("动作与时间")
        self.hit("启用控制")
        self.pause(450)
        self.click("准备窗口 · 手动按键（校准前可用）")
        for key in ("period", "comma", "backslash", "p", "backslash"):
            self.fill("窗口快捷键", key)
            self.hit("发送一次")
            expect(self.dialog.get_by_role("status")).to_contain_text("按键已释放")
            self.pause(280)
        self.dialog.get_by_role("img").screenshot(path=self.out / "04-read-counter.png")
        self.hit("紧急释放")
        self.hit("画面与张量")
        # The counter's full value and each tick are checked by calibrate().
        return "4522"

    def timed(self, label):
        self.save()
        button = self.button("▶ 執行")
        start = time.monotonic()
        button.click()
        self.pause(520)
        expect(button).to_be_visible(timeout=100000)
        finish = time.monotonic()
        self.button("运行结果与梯度").click()
        expect(self.dialog).to_contain_text("train · Categorical")
        result = re.search("结果目录 (.+)", self.dialog.inner_text()).group(1).strip()
        details = dict(
            begin=start, end=finish, elapsed_s=finish - start, run=Path(result).name
        )
        (self.out / f"ui-timing-{label}.json").write_text(json.dumps(details))
        self.shot(f"run-{label}")
        self.hit("关闭结果")
        self.pause(300)
        print(label, details, flush=True)

    def bench(self):
        self.blank()
        self.configure()
        self.network()
        self.ppo(8, model="mlp", limit=4)
        self.choose(ui.RUN)
        self.advanced()
        self.role("textbox").nth(2).fill("runs/p0p4/fcbench")
        self.page.keyboard.press("Tab")
        self.clear()
        self.run("26-preview", "preview", views=("动作与时序", "设备与输入"))
        self.mode("train")
        self.run("27-cnn-train", "train")
        self.ppo(5, 2)
        self.run("28-gru", "train", views=("GRU 序列",), reuse="用此检查点评估 8 步")
        self.reward()
        self.auxiliary()
        self.button("設定").click()
        seed = self.dialog.locator("input[type=number]")
        seed.fill("7")
        seed.press("Tab")
        self.pause(230)
        self.page.keyboard.press("Escape")
        expect(self.role("dialog")).to_have_count(0)
        self.unbind()
        self.layout()
        self.save()
        self.export("FC_Seeded")
        self.bind()
        self.layout()
        self.mode("preview")
        self.run("40-preview-seeded", "preview", views=("设备与输入",))
        self.mode("train")
        for n in (5, 6, 7):
            self.timed(n)
        self.choose("FlowRLPPO")
        self.advanced()
        self.role("checkbox", name="inspect_updates", exact=True).uncheck()
        self.clear()
        self.timed(8)
        self.choose("FlowRLPPO")
        self.advanced()
        self.role("checkbox", name="inspect_updates", exact=True).check()
        self.clear()
        self.unbind()
        self.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ui.DEMO = "FC_Timing"
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(
            viewport={"width": 1920, "height": 1250}, locale="zh-CN"
        )
        studio = BenchStudio(page, args.out, args.pid)
        try:
            page.goto(f"http://127.0.0.1:{args.port}/")
            studio.pause(1200)
            studio.bench()
        except Exception:
            studio.shot("failure")
            raise
        finally:
            browser.close()
