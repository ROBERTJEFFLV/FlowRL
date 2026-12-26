"""Visible, non-forced gestures on a disposable FlowRL workspace only.

Start a fresh private Xvfb/FCEUX demonstration with a duplicate 4522 test save,
then launch FlowRL on that display. The emulator is never addressed here.
"""

import json
import time
from pathlib import Path
from playwright.sync_api import expect

import gui_external as ui
from bench_gui import BenchStudio
from gui_canvas import Canvas
from gui_algorithms import block, layer, expanded
from gui_viewport import measure
from bench_fc_canvas import ppo

OUTPUT = "runs/round2/external"


class External(Canvas, BenchStudio):
    def arrange(self):
        if self.button("收合面板").count():
            self.button("收合面板").click()
            self.pause(250)
        super().arrange()

    def drag(self, label, x, y, query=None):
        if label == ui.ENV:
            area = self.page.viewport_size
            super().drag(label, area["width"] - 420, area["height"] - 187, query)
            self.choose(label)
            self.pause(450)
            self.viewport("01-selected")
        else:
            super().drag(label, x, y, query)

    def viewport(self, label):
        data = measure(self)
        data["viewport"] = self.page.viewport_size
        data["bundle"] = self.page.locator("script[src]").first.get_attribute("src")
        (self.out / (label + ".json")).write_text(json.dumps(data, indent=2))
        self.shot(label)

    def reopen(self, name):
        ui.DEMO = name
        self.tab("圖表")
        self.role("tabpanel").first.get_by_text(name, exact=True).click()
        self.pause(670)
        self.tab("節點")
        self.arrange()

    def run(self, mode, label, **params):
        result = self.execute(mode, label, **params)
        self.arrange()
        return result

    def failure(self, label):
        self.save()
        self.button("▶ 執行").click()
        self.pause(650)
        expect(self.button("▶ 執行")).to_be_visible(timeout=60000)
        self.button("运行结果与梯度").click()
        expect(self.dialog).to_contain_text("节点执行失败")
        self.shot(label)
        msg = self.dialog.inner_text()
        (self.out / (label + ".txt")).write_text(msg)
        print(msg[-230:], flush=True)
        self.hit("关闭结果")
        self.arrange()

    def stop(self, label):
        self.save()
        self.button("▶ 執行").click()
        self.pause(850)
        self.shot(label + "-before")
        self.page.get_by_text("停止", exact=True).first.click()
        expect(self.button("▶ 執行")).to_be_visible(timeout=30000)
        self.shot(label + "-after")
        self.arrange()

    def capture_setup(self, name):
        self.begin(name)
        self.configure()
        self.window()
        self.hit("测量区域")
        self.region(24, 264, 16, 16)
        self.hit("结束区域")
        self.region(432, 38, 16, 18)
        self.fill("结束阈值", 0.05)
        self.hit("动作与时间")
        self.fill("持续帧数", 30)
        self.shot("21-configured")
        self.apply_window()
        self.add("FlowRLRun", output=OUTPUT, audit="full")
        self.choose(ui.ENV)
        self.viewport("22-lower-right")
        self.link("FlowRLEnv.env", "FlowRLRun.env")
        self.viewport("23-connected")
        self.clear()
        self.add("Start")
        self.add(
            "FlowRLReward", base_weight=0.5, index=3, feature_weight=0.3, end_weight=-1
        )
        self.arrange()
        self.link("開始.trigger", "FlowRLEnv.__trigger")
        self.link("FlowRLReward.reward_fn", "FlowRLRun.reward_fn")
        self.save()

    def encoder(self):
        self.add("SequentialModel")
        self.empty("Encoder", "1x84x84")
        self.append(
            "Conv2d", in_channels=1, out_channels=4, kernel_size=6, stride=6, padding=0
        )
        self.append("ReLU")
        self.append("Flatten")
        self.append("Linear", in_features=784, out_features=16)
        self.append("ReLU")
        panel = self.role("complementary", name="逐层检查")
        expect(panel).to_contain_text("数值前向通过")
        self.shot("24-encoder")
        self.commit()
        block(
            self,
            [
                ("RLInput", None, {}),
                ("RLNetwork", "Visual", {}),
                ("RLCall", "Encode", {}),
            ],
            """Encoder.model Visual.network
Visual.model Encode.model
RLInput.pixels Encode.x""",
        )
        self.arrange()

    def heads(self, source):
        block(
            self,
            [
                ("RLGRU", "Memory", dict(hidden=16, bptt=4)),
                layer("ActionHead", "actor"),
                layer("ValueHead", "critic"),
                ("RLSample", None, dict(steps=8)),
            ],
            f"""{source} Memory.x
RLInput.reset Memory.reset
Memory.y ActionHead.x
Memory.y ValueHead.x
ActionHead.out RLSample.actor
ValueHead.out RLSample.critic
RLSample.batch FlowRLRun.rollout""",
        )
        self.arrange()
        self.shot("25-shared")

    def add_aux(self):
        self.set("Loss", d=0.2)
        block(
            self,
            [
                ("RLCall", "NextImage", {}),
                ("RLDetach", "TargetCut", {}),
                ("RLJoin", "Condition", {}),
                layer("Predictor", "linear", width=16),
                ("RLMath", "NextMSE", dict(op="mse")),
            ],
            """RLInput.next_pixels NextImage.x
Visual.model NextImage.model
NextImage.out TargetCut.x
Encode.out Condition.a
RLInput.action Condition.b
Condition.out Predictor.x
Predictor.out NextMSE.a
TargetCut.out NextMSE.b
NextMSE.out Loss.d""",
        )
        self.arrange()
        self.shot("27-target")

    def build_window(self, name):
        self.capture_setup(name)
        self.encoder()
        self.heads("Encode.out")
        expanded(self, heads=False)
        self.arrange()
        self.shot("26-expanded")
        self.add_aux()

    def build_process(self, name, n=2):
        self.begin(name)
        self.add("FlowRLEnv")
        self.add("FlowRLRun", output=OUTPUT, audit="full")
        self.choose(ui.ENV)
        self.link("FlowRLEnv.env", "FlowRLRun.env")
        self.viewport("23-connected")
        self.clear()
        self.set(ui.ENV, workers="process", num_envs=n)
        self.add("Start")
        self.add("RLInput")
        self.arrange()
        self.link("開始.trigger", "FlowRLEnv.__trigger")
        self.heads("RLInput.vector")
        ppo(self)
        self.set("RLOptimize", repeats=2)
        self.set("RLSample", steps=16)
        self.arrange()
        self.save()

    def speed_trial(self, label):
        self.save()
        button = self.button("▶ 執行")
        begin = time.monotonic()
        button.click()
        self.pause(450)
        expect(button).to_be_visible(timeout=90000)
        end = time.monotonic()
        self.button("运行结果与梯度").click()
        expect(self.dialog).to_contain_text("train · explicit · Categorical")
        txt = self.dialog.inner_text()
        path = Path(txt.split("结果目录 ")[1].splitlines()[0])
        (self.out / (label + ".json")).write_text(
            json.dumps(dict(begin=begin, end=end, path=path.name), indent=2)
        )
        self.shot(label)
        self.hit("关闭结果")
        return path
