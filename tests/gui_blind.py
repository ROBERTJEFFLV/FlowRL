"""A clean second build, with the environment at the lower right of a standard screen."""

from pathlib import Path
import argparse
import tempfile
import shutil
from playwright.sync_api import sync_playwright, expect

from gui_canvas import Canvas
from gui_algorithms import shared_ppo
from gui_viewport import wire, port
from gui_round2 import perturb
import gui_external


def privilege(s):
    from gui_round2_modules import unlink

    s.arrange()
    unlink(s, "RLSample", "actor")
    s.link("RLInput.critic", "RLSample.actor")
    s.save()
    s.button("▶ 執行").click()
    s.pause(520)
    expect(s.button("▶ 執行")).to_be_visible(timeout=30000)
    s.pause(480)
    s.shot("wrong")
    text = s.page.locator("body").inner_text()
    (s.out / "wrong.txt").write_text(text[-1700:])
    assert "critic 仅供价值头" in text, text[-500:]
    s.arrange()
    unlink(s, "RLSample", "actor")
    s.link("Actor.out", "RLSample.actor")
    s.execute("preview", "repaired")


def review(s, name):
    s.begin(name)
    s.drag("FlowRLEnv", 1500, 893, "FlowRLEnv")
    s.choose("FlowRLEnv")
    s.pause(470)
    s.role("textbox").nth(1).click()
    s.shot("01-environment")
    s.drag("FlowRLRun", 540, 165, "FlowRLRun")
    wire(s, port(s, "FlowRLEnv", "env"), port(s, "FlowRLRun", "env"))
    s.shot("02-wire")
    s.arrange()
    s.set("FlowRLEnv", env_id="CartPole-v1")
    s.add("Start")
    s.add("RLInput")
    s.add("FlowRLReward")
    s.arrange()
    s.link("開始.trigger", "FlowRLEnv.__trigger")
    s.link("FlowRLReward.reward_fn", "FlowRLRun.reward_fn")
    s.save()
    shared_ppo(s)
    s.set("RLOptimize", repeats=2)
    s.arrange()
    s.execute("preview", "03-preview", audit="full")
    if name == "Guard":
        privilege(s)
    s.set("RLSample", updates=20, steps=64)
    s.set("FlowRLRun", mode="train", eval_steps=0, audit="summary")
    s.save()
    s.button("▶ 執行").click()
    s.pause(700)
    s.shot("04-live")
    s.page.get_by_text("停止", exact=True).first.click()
    expect(s.button("▶ 執行")).to_be_visible(timeout=30000)
    s.pause(450)
    s.shot("05-stop")
    s.arrange()
    s.set("RLSample", updates=1, steps=8)
    first = s.execute("train", "06-train", audit="full")
    s.arrange()
    s.finish(name)
    shutil.copyfile(s.out / (name + ".json"), EX / (name + ".json"))
    base = EX / (name + "_Batch")
    base.mkdir(exist_ok=True)
    for f in ["initial.pt", "batch.pt", "latest.pt"]:
        shutil.copyfile(first / f, base / f)
    s.arrange()
    s.execute("train", "07-offline", fixed_batch=str(base / "batch.pt"))
    for weight, label in [(2, "08-double"), (1, "09-back")]:
        s.set("FlowRLReward", base_weight=weight)
        s.execute("train", label)
    if name == "Release":
        perturb(s, s.execute, short=True)
    s.set("FlowRLRun", fixed_batch="")
    s.save()


def reload(s, name):
    gui_external.DEMO = name
    s.tab("圖表")
    s.role("tabpanel").first.get_by_text(name, exact=True).click()
    s.pause(850)
    s.tab("節點")
    s.arrange()
    ck = EX / (name + "_Batch") / "latest.pt"
    s.execute("eval", "10-reloaded-eval", checkpoint=str(ck), eval_steps=48)
    s.execute("train", "11-resume", eval_steps=0)
    s.set("FlowRLRun", checkpoint="")
    s.save()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reload", action="store_true")
    ap.add_argument("--port", type=int, default=8150)
    ap.add_argument("--guard", action="store_true")
    ap.add_argument("--release", action="store_true")
    ap.add_argument("--out", type=Path, help="New run folder, reuse it only with --reload")
    args = ap.parse_args()
    if args.reload and not args.out:
        ap.error("--reload needs --out from the original build")
    if args.out:
        dest = args.out.resolve()
        if not args.reload:
            dest.mkdir(parents=True, exist_ok=False)
    else:
        base = Path("runs/ui")
        base.mkdir(exist_ok=True, parents=True)
        dest = Path(tempfile.mkdtemp(prefix="blind-", dir=base)).resolve()
    EX = dest / "exports"
    EX.mkdir(exist_ok=True)
    print("UI output", dest, flush=True)
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        page = b.new_page(viewport=dict(width=1920, height=1080), locale="zh-CN")
        s = Canvas(page, dest, 0)
        page.set_default_timeout(18000)
        page.goto(f"http://127.0.0.1:{args.port}/")
        s.pause(1450)
        (dest / ("reload-bundle.txt" if args.reload else "bundle.txt")).write_text(
            page.locator("script[src]").first.get_attribute("src")
        )
        try:
            (reload if args.reload else review)(
                s, "Release" if args.release else "Guard" if args.guard else "Recheck"
            )
        except Exception:
            s.shot("failure")
            print(page.locator("body").inner_text()[-700:])
            raise
        finally:
            b.close()
