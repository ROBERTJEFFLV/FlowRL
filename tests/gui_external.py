"""Optional Playwright walkthrough for a disposable local FlowRL workspace.

Run from the repository root in a separate Playwright environment. Only the
browser interacts with FlowRL. The operator starts and focuses a private FCEUX
display and restarts the server between build and restore. No ROM is included.
"""

import argparse
from pathlib import Path
import re

from playwright.sync_api import Page, expect, sync_playwright

DEMO = "External_Simulator_RL_Demo"
TRANSFER = "MuJoCo_Camera_Transfer"
ENV, RUN, CNN = "FlowRLEnv", "FlowRLRun", "CNN Encoder"


class Studio:
    def __init__(self, page: Page, output: Path, pid: int):
        self.page = page
        self.role = page.get_by_role
        self.pause = page.wait_for_timeout
        self.mouse = page.mouse
        self.pid = pid
        self.out = output
        output.mkdir(parents=True, exist_ok=True)
        page.set_default_timeout(6000)
        page.on("pageerror", lambda e: self.log(f"page error {e}"))
        page.on(
            "console",
            lambda m: self.log(f"{m.type} {m.text[:500]}")
            if m.type in ("warning", "error")
            else None,
        )
        page.on(
            "response",
            lambda r: self.log(f"HTTP {r.status} {r.url.split('?')[0]}")
            if r.status >= 400 or (r.status == 204 and "/outputs/" in r.url)
            else None,
        )

    def log(self, line):
        with (self.out / "browser.log").open("a", encoding="utf-8") as stream:
            safe = re.sub(r"(?i)([?&]token=|Authorization: Bearer )[^\s&'\"#]+", r"\1[REDACTED]", line)
            print(safe, file=stream)

    def shot(self, label):
        self.pause(280)
        self.page.screenshot(path=self.out / (label + ".png"))
        print(label, flush=True)

    def button(self, name):
        return self.role("button", name=name, exact=True)

    def click(self, name):
        self.page.get_by_text(name, exact=True).first.click()

    @property
    def dialog(self):
        return self.role("dialog").last

    def hit(self, name):
        self.dialog.get_by_role("button", name=name, exact=True).click()

    def fill(self, label, value):
        kind = "textbox" if isinstance(value, str) else "spinbutton"
        self.role(kind, name=label, exact=True).fill(str(value))

    def numbers(self, *values):
        fields = self.role("spinbutton")
        for i, value in enumerate(values):
            fields.nth(i).fill(str(value))
            fields.nth(i).press("Tab")

    def tab(self, label):
        tab = self.role("tab", name=label, exact=True)
        if (
            tab.get_attribute("aria-selected") != "true"
            or self.button("展開側邊欄").count()
        ):
            tab.click()

    def prompt(self, name):
        self.dialog.get_by_role("textbox").fill(name)
        self.button("確定").click()
        self.pause(280)

    def save(self):
        self.button("儲存").click()
        self.pause(300)
        if self.role("dialog").count():
            self.prompt(DEMO)

    def export(self, filename):
        self.button("匯出").click()
        with self.page.expect_download() as download:
            self.click("匯出為 JSON")
        download.value.save_as(self.out / (filename + ".json"))

    def blank(self):
        self.shot("00-new-workspace")
        self.click("沒有專案")
        self.click("新增專案…")
        self.dialog.get_by_role("textbox").fill(DEMO)
        self.shot("01-create")
        self.click("建立並開啟")
        self.pause(1100)
        self.click("空白圖")
        self.save()
        expect(self.page.locator(".react-flow__node")).to_have_count(0)
        self.shot("02-blank")

    def reopen(self):
        self.tab("圖表")
        self.role("tabpanel").first.get_by_text(DEMO, exact=True).click()
        self.pause(500)
        self.tab("節點")
        expect(self.page.locator(".react-flow__node")).to_have_count(11)
        expect(self.page.locator(".react-flow__edge")).to_have_count(12)

    def drag(self, label, x, y, query=None):
        if query:
            self.role("textbox", name="搜尋節點...").fill(query)
            self.pause(200)
        item = self.page.get_by_text(label, exact=True).first
        item.scroll_into_view_if_needed()
        box = item.bounding_box()
        self.mouse.move(box["x"] + 10, box["y"] + 9)
        self.mouse.down()
        self.mouse.move(x, y, steps=16)
        self.mouse.move(x + 2, y)
        self.mouse.up()
        self.pause(220)
        expect(self.node("開始" if label == "Start" else label)).to_be_visible()

    def node(self, name):
        return (
            self.page.locator(".react-flow__node")
            .filter(has=self.page.get_by_text(name, exact=True))
            .first
        )

    def choose(self, name):
        self.node(name).click(position={"x": 30, "y": 14})

    def clear(self):
        self.mouse.click(365, 97)
        self.pause(120)

    def layout(self):
        if self.button("收合面板").count():
            self.button("收合面板").click()
        self.button("自動排版").click()
        self.pause(650)

    def wire(self, source, output, target, port):
        def handle(node, name):
            box = (
                self.node(node)
                .locator(f'.react-flow__handle[data-handleid="{name}"]')
                .bounding_box()
            )
            return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2

        edges = self.page.locator(".react-flow__edge")
        old = edges.count()
        x, y = handle(source, output)
        u, v = handle(target, port)
        self.mouse.move(x, y)
        self.mouse.down()
        self.mouse.move(x + 13, y, steps=3)
        self.mouse.move(u, v, steps=12)
        self.mouse.up()
        expect(edges).to_have_count(old + 1)

    def window(self):
        self.choose(ENV)
        self.button("窗口与画面 · Window Capture").click()
        self.pause(280)

    def target(self):
        selector = self.dialog.get_by_role("combobox", name="目标窗口")
        entry = selector.locator("option").filter(
            has_text=re.compile(rf"FCEUX.*512×470 · PID {self.pid}$")
        )
        expect(entry).to_have_count(1)
        selector.select_option(label=entry.inner_text())
        expect(self.dialog).to_contain_text("目标已聚焦")

    def apply_window(self):
        self.pause(350)
        self.hit("应用到节点")
        self.clear()

    def region(self, x, y, w, h, *, counter=False):
        # Drag a rectangle first, then use the exposed numeric fields for subpixel rounding.
        box = self.dialog.get_by_role("img").bounding_box()

        def move(a, b):
            self.mouse.move(
                box["x"] + a * box["width"] / 512,
                box["y"] + b * box["height"] / 470,
                steps=6,
            )

        move(x, y)
        self.mouse.down()
        move(x + w, y + h)
        self.mouse.up()
        self.pause(240)
        labels = (
            ("计数 X", "计数 Y", "计数宽", "计数高")
            if counter
            else ("横坐标", "纵坐标", "区域宽", "区域高")
        )
        for key, n in zip(labels, (x, y, w, h)):
            self.fill(key, n)
        self.pause(300)

    def prepare(self):
        self.hit("动作与时间")
        self.hit("启用控制")
        self.pause(400)
        self.click("准备窗口 · 手动按键（校准前可用）")
        for key in [
            "period",
            "comma",
            "backslash",
            "Return+backslash",
            "Return+backslash",
            *(["backslash"] * 12),
            "i",
            "p",
            "backslash",
        ]:
            self.fill("窗口快捷键", key)
            self.hit("发送一次")
            self.pause(270)
            expect(self.dialog.get_by_role("status")).to_contain_text("按键已释放")
        self.dialog.get_by_role("img").screenshot(path=self.out / "04-read-counter.png")
        self.shot("05-prepare")
        digits = input(
            "Read the four- or five-digit counter in 04-read-counter.png > "
        ).strip()
        if not re.fullmatch(r"[1-9][0-9]{3,4}", digits):
            raise ValueError(
                "Expected the visible FCEUX counter after loading and stepping"
            )
        self.hit("紧急释放")
        self.hit("画面与张量")
        return digits

    def arm(self):
        self.hit("启用控制")
        self.hit("校准 10 帧")
        expect(self.dialog.get_by_role("status")).to_contain_text("已校准 10 个数字")
        self.pause(250)

    def bind(self):
        self.window()
        self.target()
        self.hit("动作与时间")
        self.arm()
        self.apply_window()

    def unbind(self):
        self.window()
        self.dialog.get_by_role("combobox", name="目标窗口").select_option("")
        self.hit("保留设置并解绑")
        self.clear()

    def configure(self):
        self.drag(ENV, 530, 130, "Capture")
        self.choose(ENV)
        self.role("combobox").nth(1).select_option("window")
        self.button("窗口与画面 · Window Capture").click()
        self.target()
        self.hit("实时预览")
        self.pause(1150)
        self.shot("03-live")
        self.hit("捕获单帧")
        digits = self.prepare()
        self.region(16, 30, 480, 376)
        for i, stage in enumerate(
            ("Crop", "Resize", "Grayscale", "Normalize", "Tensor", "Window"), 6
        ):
            self.dialog.get_by_role("button").filter(has_text=stage).first.click()
            self.pause(180)
            self.shot(f"{i:02}-{stage}")
        expect(self.dialog).to_contain_text("1 × 84 × 84")
        self.hit("动作与时间")
        self.fill("单帧键", "backslash")
        self.fill("复位键", "p")
        self.fill("起始值", int(digits))
        self.hit("框选计数器")
        self.region(6, 412, len(digits) * 12, 14, counter=True)
        self.hit("框选计数器")
        self.fill("持续帧数", 5)
        actions = {
            "UP": "Up",
            "DOWN": "Down",
            "A": "f",
            "B": "d",
            "UP_A": "Up+f",
            "DOWN_A": "Down+f",
        }
        for i, (name, key) in enumerate(actions.items(), 1):
            self.hit("添加动作")
            self.fill(f"动作名 {i}", name)
            self.fill(f"按键 {i}", key)
        self.arm()
        self.shot("12-calibrated")
        for i, action in enumerate(
            ("UP_A", "NOOP", "DOWN_A", "UP", "DOWN", "A", "B"), 13
        ):
            self.hit("触发 " + action)
            expect(self.dialog.get_by_role("status")).to_contain_text(
                f"采集帧 {int(digits) + (i - 12) * 5}"
            )
            self.shot(f"{i}-{action}")
        self.fill("持续帧数", 3)
        self.hit("复位")
        expect(self.dialog.get_by_role("status")).to_contain_text("采集帧 " + digits)
        self.shot("20-reset")
        self.apply_window()
        self.save()

    def edit(self, name):
        self.node(name).get_by_role("button", name="編輯模型架構").click()
        self.pause(270)

    def empty(self, name, shape):
        self.node("SequentialModel").click(button="right", position={"x": 28, "y": 12})
        self.click("重新命名")
        self.prompt(name)
        self.edit(name)
        self.button("从空白重建").click()
        self.button("清空层").click()
        self.pause(190)
        self.fill("样例输入", shape)

    def layer_params(self, **values):
        for field, value in values.items():
            self.fill(field, value)
            self.page.keyboard.press("Tab")

    def append(self, kind, **values):
        self.button("追加 " + kind).click()
        self.layer_params(**values)

    def change(self, i, **values):
        self.role("complementary", name="逐层检查").get_by_role("button").nth(
            i - 1
        ).click()
        self.layer_params(**values)
        self.pause(520)

    def commit(self):
        self.pause(480)
        self.button("套用").click()
        self.pause(220)
        self.clear()

    def head(self, name, inputs, outputs):
        self.empty(name, str(inputs))
        self.append("Linear", in_features=inputs, out_features=outputs)
        self.commit()

    def network(self):
        self.drag("FlowRLPPO", 525, 302, "FlowRL")
        self.drag(RUN, 1060, 308)
        self.drag("SequentialModel", 525, 530, "SequentialModel")
        self.empty(CNN, "1x84x84")
        self.shot("21-blank-network")
        for i, o, k, s in [(1, 32, 8, 4), (32, 64, 4, 2), (64, 64, 3, 1)]:
            self.append(
                "Conv2d",
                in_channels=i,
                out_channels=o,
                kernel_size=k,
                stride=s,
                padding=0,
            )
            self.append("ReLU")
        self.append("Flatten")
        self.append("Linear", in_features=3136, out_features=256)
        self.append("ReLU")
        panel = self.role("complementary", name="逐层检查")
        expect(panel).to_contain_text("874912")
        expect(panel).to_contain_text("数值前向通过")
        self.shot("22-network")
        self.change(8, out_features=128)
        expect(panel).to_contain_text("128 → 128")
        self.shot("23-downstream")
        self.layer_params(out_features=256)
        self.pause(480)
        self.change(1, out_channels=31)
        expect(self.button("套用")).to_be_disabled()
        self.shot("24-channel-error")
        self.layer_params(out_channels=32)
        self.commit()
        self.drag("SequentialModel", 524, 683)
        self.head("Actor", 256, 7)
        self.drag("SequentialModel", 524, 841)
        self.head("Critic", 256, 1)
        for source, op, ip in [
            (ENV, "env", "env"),
            ("FlowRLPPO", "ppo", "ppo"),
            (CNN, "model", "encoder"),
            ("Actor", "model", "actor"),
            ("Critic", "model", "critic"),
        ]:
            self.wire(source, op, RUN, ip)
        self.drag("Start", 422, 1030, "Start")
        self.wire("開始", "trigger", ENV, "__trigger")
        self.layout()
        self.shot("25-cnn-wiring")

    def advanced(self):
        expand = self.role("button", name=re.compile("^進階")).first
        if expand.get_attribute("aria-expanded") != "true":
            expand.click()

    def ppo(self, steps, updates=1, epochs=1, model="gru", limit=None):
        self.choose("FlowRLPPO")
        self.role("combobox").nth(1).select_option(model)
        self.numbers(256, steps, updates, epochs)
        self.clear()
        if limit is not None:
            self.choose(ENV)
            self.advanced()
            self.role("spinbutton").last.fill(str(limit))
            self.page.keyboard.press("Tab")
            self.clear()

    def mode(self, name, steps=0, clear_checkpoint=False):
        self.choose(RUN)
        if clear_checkpoint:
            self.role("textbox").nth(1).fill("")
            self.page.keyboard.press("Tab")
        self.role("combobox").nth(1).select_option(name)
        self.pause(180)
        if name != "preview":
            self.numbers(steps)
        self.clear()

    def run(self, label, mode, *, views=(), reuse="", dist="Categorical"):
        self.save()
        start = self.button("▶ 執行")
        start.click()
        self.pause(330)
        expect(start).to_be_visible(timeout=100000)
        self.pause(500)
        self.button("运行结果与梯度").click()
        expect(self.dialog).to_contain_text(mode + " · " + dist, timeout=8000)
        self.shot(label)
        records = [self.dialog.inner_text()]
        for name in views:
            self.hit(name)
            self.shot(label + "-" + name)
            records.append(self.dialog.inner_text())
            if name == "设备与输入":
                expect(self.dialog.get_by_alt_text("模型输入首帧")).to_be_visible()
        (self.out / (label + ".txt")).write_text("\n\n".join(records), encoding="utf-8")
        self.hit(reuse or "关闭结果")
        self.pause(200)

    def reward(self):
        self.window()
        self.hit("测量区域")
        self.region(24, 264, 16, 16)
        self.shot("30-measure")
        self.hit("结束区域")
        self.region(432, 38, 16, 18)
        self.fill("结束阈值", 0.05)
        self.shot("31-terminal")
        self.apply_window()
        self.layout()
        self.drag("FlowRLReward", 495, 265, "FlowRLReward")
        self.choose("FlowRLReward")
        self.numbers(0.5, 3, 0.1, -1, 0)
        self.clear()
        self.wire("FlowRLReward", "reward_fn", RUN, "reward_fn")
        self.layout()
        self.mode("preview")
        self.run("32-weight-01", "preview")
        self.choose("FlowRLReward")
        self.numbers(0.5, 3, 0.3, -1, 0)
        self.clear()
        self.run("33-weight-03", "preview")
        self.mode("train", clear_checkpoint=True)

    def auxiliary(self):
        self.layout()
        self.drag("SequentialModel", 470, 136, "SequentialModel")
        self.head("Predict next", 263, 256)
        self.drag("Loss", 466, 376, "Loss")
        self.choose("Loss")
        self.role("combobox").nth(1).select_option("MSELoss")
        self.clear()
        aux = "FlowRLAuxLoss"
        self.drag(aux, 480, 616, "Stop Gradient")
        self.choose(aux)
        self.numbers(0.2)
        for name in ("stop_gradient", "learn_encoder", "learn_predictor"):
            self.role("checkbox", name=name, exact=True).check()
        self.shot("34-prediction")
        self.clear()
        for source, op, ip in [
            (CNN, "model", "source"),
            (CNN, "model", "target"),
            ("Predict next", "model", "predictor"),
            ("Loss", "loss_fn", "criterion"),
        ]:
            self.wire(source, op, aux, ip)
        self.wire(aux, "auxiliary", RUN, "auxiliary")
        self.layout()
        self.shot("35-loss-wiring")
        self.run("36-prediction-ppo", "train", views=("GRU 序列",))
        self.window()
        self.hit("动作与时间")
        self.fill("持续帧数", 30)
        self.apply_window()
        self.ppo(13, 3, 2, limit=16)
        self.unbind()
        self.layout()
        self.save()
        self.export(DEMO)
        self.shot("37-portable")
        self.bind()
        self.layout()
        self.shot("38-ready")

    def build(self):
        self.blank()
        self.configure()
        self.network()
        self.ppo(8, model="mlp", limit=4)
        self.run("26-preview", "preview", views=("动作与时序", "设备与输入"))
        self.mode("train")
        self.run("27-cnn-train", "train")
        self.unbind()
        self.export("Window_CNN_PPO")
        self.bind()
        self.layout()
        self.ppo(5, 2)
        self.run("28-gru", "train", views=("GRU 序列",), reuse="用此检查点评估 8 步")
        self.reward()
        self.auxiliary()
        self.run(
            "39-final-train",
            "train",
            views=("GRU 序列", "样本与奖励", "动作与时序", "设备与输入"),
            reuse="用此检查点评估 8 步",
        )
        self.mode("eval", 32)
        self.run("40-eval", "eval", views=("动作与时序", "设备与输入"))
        self.choose(RUN)
        empty = self.page.get_by_text("這次執行沒有值", exact=True).last
        empty.scroll_into_view_if_needed()
        expect(self.page.get_by_text("執行資料已過期", exact=False)).to_have_count(0)
        self.shot("41-no-curve")
        self.clear()
        self.button("紧急释放").click()
        self.save()
        self.button(f"關閉「{DEMO}」").click()
        self.shot("42-closed")

    def restore(self):
        self.reopen()
        self.shot("43-loaded")
        self.bind()
        self.run(
            "44-repeated-eval",
            "eval",
            views=("动作与时序",),
            reuse="从此检查点继续训练",
        )
        self.mode("train")
        self.ppo(13, 1, 2)
        self.run("45-restored", "train", views=("GRU 序列",))
        self.mode("train", clear_checkpoint=True)
        self.ppo(13, 3, 2)
        self.unbind()
        self.layout()
        self.save()
        self.button(f"關閉「{DEMO}」").click()

    def transfer(self):
        self.reopen()
        self.button("檔案").click()
        self.button("另存新檔...").click()
        self.prompt(TRANSFER)
        self.pause(470)
        expect(self.role("tablist").first).to_contain_text(TRANSFER)
        self.choose(ENV)
        self.role("combobox").nth(1).select_option("gym")
        self.advanced()
        for i, s in ((1, "FlowRL-CameraPendulum-v0"), (2, "cart"), (4, "camera")):
            self.role("textbox").nth(i).fill(s)
            self.page.keyboard.press("Tab")
        self.role("checkbox", name="shared_visual").check()
        self.numbers(1, 0, 6)
        self.shot("46-camera-env")
        self.clear()
        self.choose("FlowRLReward")
        self.numbers(1, 0, -0.5, -1, 0)
        self.role("combobox").nth(1).select_option("square_error")
        self.shot("47-new-reward")
        self.clear()
        self.layout()
        self.edit(CNN)
        self.fill("样例输入", "3x64x64")
        self.pause(520)
        self.change(1, in_channels=3)
        self.shot("48-change-size")
        self.change(8, in_features=1024)
        self.shot("49-camera-model")
        self.commit()
        self.edit("Actor")
        self.change(1, out_features=2)
        self.commit()
        self.edit("Predict next")
        self.fill("样例输入", "257")
        self.pause(480)
        self.change(1, in_features=257)
        self.commit()
        self.ppo(8)
        self.mode("preview")
        self.layout()
        self.run(
            "50-physical-step", "preview", views=("设备与输入",), dist="TanhNormal"
        )
        self.mode("train")
        self.save()
        self.export(TRANSFER)
        self.run(
            "51-mujoco-ppo",
            "train",
            views=("GRU 序列", "样本与奖励", "设备与输入"),
            reuse="用此检查点评估 8 步",
            dist="TanhNormal",
        )
        self.run("52-mujoco-eval", "eval", dist="TanhNormal")
        self.mode("train", clear_checkpoint=True)
        self.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["build", "restore", "transfer"])
    parser.add_argument(
        "--pid", type=int, help="PID of the isolated, focused FCEUX window"
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--headed", action="store_true")
    args = parser.parse_args()
    if args.phase != "transfer" and (not args.pid or args.pid <= 1):
        parser.error("Pass the isolated FCEUX PID")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not args.headed)
        page = browser.new_page(
            viewport={"width": 1920, "height": 1250},
            locale="zh-CN",
            accept_downloads=True,
        )
        session = Studio(page, args.out, args.pid)
        try:
            page.goto(f"http://127.0.0.1:{args.port}/")
            session.pause(1250)
            getattr(session, args.phase)()
        except Exception:
            session.shot("error-" + args.phase)
            raise
        finally:
            browser.close()


if __name__ == "__main__":
    main()
