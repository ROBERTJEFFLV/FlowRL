"""Real mouse/keyboard regression helpers for empty, disposable FlowRL workspaces."""

import re
from pathlib import Path
from playwright.sync_api import expect
import gui_external as g


class Canvas(g.Studio):
    def begin(self, name):
        g.DEMO = name
        self.page.locator("button").first.click()
        self.click("新增專案…")
        self.dialog.get_by_role("textbox").fill(name)
        self.click("建立並開啟")
        self.pause(1300)
        self.click("空白圖")
        self.save()
        expect(self.page.locator(".react-flow__node")).to_have_count(0)
        self.tab("節點")
        self.button("設定").click()
        self.dialog.locator('input[type="number"]').fill("7")
        self.page.keyboard.press("Tab")
        self.page.keyboard.press("Escape")
        self.pause(240)
        if self.button("收合面板").count():
            self.button("收合面板").click()
        self.shot(name + "-blank")

    def arrange(self):
        self.clear()
        self.button("自動排版").click()
        self.pause(420)
        self.page.locator("button[title='Fit View']").click()
        self.pause(470)

    def add(self, node_type, label=None, **params):
        kind = node_type
        self.tab("節點")
        # Place the new card on a clear part of the canvas before editing it.
        area = self.page.locator(".react-flow").first.bounding_box()
        nodes = self.page.locator(".react-flow__node")
        boxes = nodes.evaluate_all(
            "cards => Object.fromEntries(cards.map(c => [c.dataset.id, c.getBoundingClientRect().toJSON()]))"
        )
        # A crowded graph can leave gaps between the usual grid positions.
        # Never drop another card at a fixed fallback behind a selected header.
        x, y = next(
            (x, y)
            for dx, dy in ((235, 178), (58, 44))
            for x in range(420, int(area["x"] + area["width"] - 180), dx)
            for y in range(160, int(area["y"] + area["height"] - 145), dy)
            if not any(
                b["left"] - 60 < x < b["right"] + 30 and b["top"] - 60 < y < b["bottom"] + 30
                for b in boxes.values()
            )
        )
        self.drag(kind, x, y, kind)
        self.pause(125)
        title = "開始" if kind == "Start" else kind
        expect(self.node(title)).to_be_visible()
        if label and label != title:
            # A second optimizer can still have the same default label as the
            # first. Rename only the card just dropped by this mouse action.
            candidates = nodes.filter(has=self.page.get_by_text(title, exact=True))
            new, = [n for n in candidates.all() if n.get_attribute("data-id") not in boxes]
            new.click(button="right", position={"x": 12, "y": 6})
            self.click("重新命名")
            self.prompt(label)
            title = label
        if params:
            self.set(title, **params)
        print("add", title, flush=True)

    def choose(self, name):
        self.node(name).click(position={"x": 12, "y": 6})
        self.pause(120)

    def set(self, label, **params):
        self.choose(label)
        for key, v in params.items():
            item = (
                self.page.locator("label")
                .filter(has_text=re.compile("^" + re.escape(key) + "$"))
                .last
            )
            if not item.count():
                self.advanced()
            if isinstance(v, bool):
                self.role("checkbox", name=key, exact=True).set_checked(v)
            else:
                f = item.locator("..").locator("input,select,textarea").first
                if f.evaluate("el => el.tagName") == "SELECT":
                    f.select_option(str(v))
                else:
                    f.fill(str(v))
                    f.press("Tab")
            self.pause(90)
        self.clear()

    def link(self, a, b):
        node, port = a.split(".")
        target, key = b.split(".")
        self.wire(node, port, target, key)
        print("wire", a, b, flush=True)

    def links(self, edges):
        for edge in edges.strip().splitlines():
            if edge.strip():
                self.link(*edge.split())

    def execute(self, mode, label, **params):
        self.set("FlowRLRun", mode=mode, **params)
        self.save()
        self.button("▶ 執行").click()
        self.pause(450)
        expect(self.button("▶ 執行")).to_be_visible(timeout=120000)
        self.pause(440)
        self.shot(label + "-graph")
        self.button("运行结果与梯度").click()
        self.pause(500)
        self.shot(label)
        txt = self.dialog.inner_text()
        (self.out / (label + ".txt")).write_text(txt)
        match = re.search("结果目录 (.+)", txt)
        if not match:
            raise RuntimeError(txt[:720])
        if self.dialog.get_by_text("执行图", exact=True).count():
            self.hit("执行图")
            self.shot(label + "-trace")
        self.hit("关闭结果")
        self.pause(185)
        print(mode, match[1])
        return Path(match[1].strip())

    def finish(self, name):
        self.save()
        self.export(name)
        self.button("關閉「" + name + "」").click()
        self.pause(380)
        if self.page.get_by_text("開啟已儲存的圖表", exact=True).count():
            self.click("開啟已儲存的圖表")
        self.pause(400)
        self.tab("圖表")
        self.role("tabpanel").first.get_by_text(name, exact=True).click()
        self.pause(600)
        self.tab("節點")
        self.shot(name + "-reopened")

    def wire(self, source, output, target, port):
        def handle(node, name, side):
            item = self.node(node).locator(
                f'.react-flow__handle.{side}[data-handleid="{name}"]'
            )
            box = item.bounding_box()
            return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2

        edges = self.page.locator(".react-flow__edge")
        old = edges.count()
        x, y = handle(source, output, "source")
        a, b = handle(target, port, "target")
        self.mouse.move(x, y)
        self.mouse.down()
        self.mouse.move((a + x) / 2, (b + y) / 2, steps=6)
        self.mouse.move(*handle(target, port, "target"), steps=9)
        self.mouse.up()
        expect(edges).to_have_count(old + 1)
