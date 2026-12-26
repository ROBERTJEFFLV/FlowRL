"""Browser-only gestures for the explicit single-window PPO and its camera variant."""


def shared(s):
    s.add("RLInput")
    s.add("RLLayer", "Visual", kind="cnn", width=16)
    s.add("RLGRU", "Memory", hidden=16, bptt=4)
    s.arrange()
    s.links("""RLInput.pixels Visual.x
Visual.out Memory.x
RLInput.reset Memory.reset""")
    s.add("RLLayer", "ActionHead", kind="actor")
    s.add("RLLayer", "ValueHead", kind="critic")
    s.add("RLSample", steps=8)
    s.arrange()
    s.links("""Memory.y ActionHead.x
Memory.y ValueHead.x
ActionHead.out RLSample.actor
ValueHead.out RLSample.critic
RLSample.batch FlowRLRun.rollout""")
    s.save()
    s.shot("11-shared")


def ppo(s):
    s.add("RLClip")
    s.add("RLSum", d=0.2)
    s.add("RLOptimize", lr=0.0003)
    s.arrange()
    s.links("""RLSample.batch RLClip.batch
RLClip.policy RLSum.a
RLClip.value RLSum.b
RLClip.entropy RLSum.c
RLSum.out RLOptimize.loss
RLOptimize.step FlowRLRun.optimize""")
    s.arrange()
    s.save()
    s.shot("12-ppo")


def auxiliary(s, loss="RLSum"):
    s.add("RLCall", "NextImage")
    s.add("RLDetach", "TargetCut")
    s.add("RLJoin", "Condition")
    s.add("RLLayer", "Predictor", kind="linear", width=16)
    s.add("RLMath", "NextMSE", op="mse")
    s.arrange()
    s.links(f"""RLInput.next_pixels NextImage.x
Visual.model NextImage.model
NextImage.out TargetCut.x
Visual.out Condition.a
RLInput.action Condition.b
Condition.out Predictor.x
Predictor.out NextMSE.a
TargetCut.out NextMSE.b
NextMSE.out {loss}.d""")
    s.arrange()
    s.save()
    s.shot("13-aux")


def build(s, name, *, expanded):
    from gui_algorithms import expanded as expand

    s.begin(name)
    s.configure()
    s.window()
    s.hit("测量区域")
    s.region(24, 264, 16, 16)
    s.hit("结束区域")
    s.region(432, 38, 16, 18)
    s.fill("结束阈值", 0.05)
    s.hit("动作与时间")
    s.fill("持续帧数", 30)
    s.shot("21-configured")
    s.apply_window()
    s.add("Start")
    s.add("FlowRLRun", output="runs/p0p4/fc")
    s.add("FlowRLReward", base_weight=0.5, index=3, feature_weight=0.3, end_weight=-1)
    s.arrange()
    s.links("""開始.trigger FlowRLEnv.__trigger
FlowRLEnv.env FlowRLRun.env
FlowRLReward.reward_fn FlowRLRun.reward_fn""")
    s.save()
    s.shot("22-from-window")
    shared(s)
    if expanded:
        expand(s, heads=False)
        s.arrange()
        s.shot("23-expanded")
        s.set("Loss", d=0.2)
        auxiliary(s, "Loss")
    else:
        ppo(s)
        auxiliary(s)


def camera(s, name):
    import gui_external as ui

    s.button("檔案").click()
    s.click("另存新檔...")
    s.prompt(name)
    s.pause(430)
    ui.DEMO = name
    s.set(
        "FlowRLEnv",
        backend="gym",
        env_id="FlowRL-CameraPendulum-v0",
        obs_key="cart",
        image_key="camera",
        shared_visual=True,
        max_steps=6,
    )
    s.set(
        "FlowRLReward",
        base_weight=1,
        index=0,
        operation="square_error",
        feature_weight=-0.5,
        end_weight=-1,
    )
    s.arrange()
    s.execute("preview", "camera-preview")
    train = s.execute("train", "camera-train", eval_steps=0)
    s.arrange()
    s.finish(name)
    s.execute("eval", "camera-eval", checkpoint=str(train / "latest.pt"), eval_steps=8)
    s.arrange()
    s.set(ui.RUN, mode="train", checkpoint="", eval_steps=0)
    s.save()


def isolate_critic(s, train):
    source = s.node("Memory").get_attribute("data-id")
    target = s.node("ValueHead").get_attribute("data-id")
    edge = s.page.locator(
        f'.react-flow__edge[aria-label="Edge from {source} to {target}"]'
    )
    # Hit test only. Selection, insertion and reconnection use regular input.
    point = edge.locator(".react-flow__edge-path").evaluate("""
      path => {
        for(const k of [.5,.6,.35,.8,.9,.2,.12]){
          const p=path.getPointAtLength(path.getTotalLength()*k).matrixTransform(path.getScreenCTM())
          if(document.elementFromPoint(p.x,p.y)?.closest(".react-flow__edge")===path.closest(".react-flow__edge")) return [p.x,p.y]
        }
      }""")
    if not point:
        raise RuntimeError("Cannot find a visible segment of the critic input")
    s.mouse.click(*point, button="right")
    s.shot("17-critic-edge")
    s.click("截斷梯度 · RLDetach")
    s.pause(350)
    s.arrange()
    s.shot("34-detach")
    s.execute("train", "35-cut", fixed_batch=str(train / "batch.pt"))
    s.arrange()
    s.choose("RLDetach")
    s.page.keyboard.press("Delete")
    s.pause(350)
    s.clear()
    s.arrange()
    s.link("Memory.y", "ValueHead.x")
    s.arrange()
    s.execute("train", "36-restore", fixed_batch=str(train / "batch.pt"))
    s.arrange()
    s.set("FlowRLRun", fixed_batch="")


def main():
    import argparse
    from pathlib import Path
    from playwright.sync_api import sync_playwright
    from gui_canvas import Canvas
    from bench_gui import BenchStudio

    class User(Canvas, BenchStudio):
        def arrange(self):
            if self.button("收合面板").count():
                self.button("收合面板").click()
            super().arrange()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--pid",
        type=int,
        required=True,
        help="Private, focused demo emulator with disposable 4522 save",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    suffix = "Explicit" if args.compact else "Expanded"
    name = "FC_" + suffix
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(
            viewport={"width": 3020, "height": 2050}, locale="zh-CN"
        )
        s = User(page, args.out, args.pid)
        try:
            page.goto(f"http://127.0.0.1:{args.port}/")
            s.pause(1300)
            build(s, name, expanded=not args.compact)
            s.execute("preview", "24-expanded-preview")
            s.arrange()
            train = s.execute("train", "25-expanded-train", eval_steps=0)
            s.arrange()
            s.unbind()
            s.finish(name)
            s.bind()
            s.arrange()
            s.execute(
                "eval", "31-eval", checkpoint=str(train / "latest.pt"), eval_steps=8
            )
            s.arrange()
            s.set("FlowRLRun", mode="train", checkpoint="", eval_steps=0)
            isolate_critic(s, train)
            s.unbind()
            s.save()
            camera(s, "MuJoCo_" + suffix)
        except Exception:
            s.shot("failure")
            raise
        finally:
            browser.close()


if __name__ == "__main__":
    main()
