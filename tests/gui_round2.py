"""Round two. Blank projects, visible controls and actual downloads only."""

import argparse
import tempfile
import shutil
from pathlib import Path
from playwright.sync_api import sync_playwright
from gui_algorithms import p0, base, block, expanded, sac, world, math
from gui_canvas import Canvas

ROOT = Path("evidence/round2/algorithms")
EX = Path("examples/round2")


def archive(run, label):
    target = ROOT / "runs" / label
    target.mkdir(parents=True, exist_ok=True)
    for f in run.iterdir():
        if f.suffix in (".pt", ".json", ".jsonl", ".csv") and not f.name.startswith(
            "checkpoint_"
        ):
            shutil.copyfile(f, target / f.name)
    return target


def run(s, name):
    reopening = name.startswith("reopen-")
    if reopening:
        import gui_external

        name = gui_external.DEMO = name.removeprefix("reopen-")
        s.tab("圖表")
        s.role("tabpanel").first.get_by_text(name, exact=True).click()
        s.pause(800)
        s.tab("節點")
        if name == "P4_PPO" and s.page.locator(".react-flow__node").count() == 4:
            expanded(s)
            block(
                s,
                [math("Aux", "mse")],
                "RLProbability.value Aux.a\nRLInput.reward Aux.b\nAux.out Loss.d",
            )
            s.set("Loss", d=0.03)
    elif name == "P0":
        p0(s)
        s.set("RLOptimize", repeats=2)
    elif name == "P4_PPO":
        base(s, name)
        expanded(s)
        block(
            s,
            [math("Aux", "mse")],
            """RLProbability.value Aux.a
RLInput.reward Aux.b
Aux.out Loss.d""",
        )
        s.set("Loss", d=0.03)
    elif name == "P4_SAC":
        sac(s)
        s.set("RLReplay", capacity=24)
    else:
        world(s, name)
    s.arrange()

    def go(mode, case, **kwargs):
        label = name + "-" + case
        return archive(s.execute(mode, label, **kwargs), label)

    if name == "P0" and reopening:
        s.set("FlowRLRun", fixed_batch="")
    go("preview", "preview", audit="full")
    train = go("train", "train", eval_steps=0)
    s.arrange()
    s.finish(name)
    shutil.copyfile(s.out / (name + ".json"), EX / (name + ".json"))
    s.arrange()
    ck = EX / (name + ".pt")
    shutil.copyfile(train / "latest.pt", ck)
    go("eval", "eval", checkpoint=str(ck), eval_steps=96)
    s.export(name + "_Eval")
    resume = go("train", "resume", eval_steps=0)
    if name == "P4_SAC":
        go("train", "wrap", checkpoint=str(resume / "latest.pt"))
    fixed = str(train / "batch.pt")
    go("train", "base", checkpoint="", fixed_batch=fixed)
    if name == "P0":
        perturb(s, go)
    else:
        label, attr, before, after, case = {
            "P4_PPO": ("Clip", "k", 0.2, 0.0001, "clip"),
            "P4_SAC": ("Polyak", "tau", 0.005, 0.1, "tau"),
            "P4_World": ("Fit", "repeats", 5, 2, "two"),
        }[name]
        s.set(label, **{attr: after})
        go("train", case)
        s.export(name + "_" + case)
        s.set(label, **{attr: before})
        go("train", "back")
    s.set("FlowRLRun", fixed_batch="")
    s.save()
    if name == "P0":
        quality(s, go)


def perturb(s, go, *, short=False):
    from gui_round2_modules import unlink
    from playwright.sync_api import expect

    s.arrange()
    source = s.node("Shared").get_attribute("data-id")
    target = s.node("Critic").get_attribute("data-id")
    edge = s.page.locator(
        f'.react-flow__edge[aria-label="Edge from {source} to {target}"]'
    )
    point = edge.locator(".react-flow__edge-path").evaluate("""
      path => {
        for(const k of [.5,.6,.35,.8,.9,.2,.12]){
          const p=path.getPointAtLength(path.getTotalLength()*k).matrixTransform(path.getScreenCTM())
          if(document.elementFromPoint(p.x,p.y)?.closest(".react-flow__edge")===path.closest(".react-flow__edge")) return [p.x,p.y]
        }
      }""")
    s.mouse.click(*point, button="right")
    s.shot("P0-edge")
    s.click("截斷梯度 · RLDetach")
    s.pause(370)
    s.arrange()
    go("train", "cut")
    for scale in () if short else (0.0, 0.5, 1.0):
        s.set("RLDetach", mode="scale", factor=scale)
        go("train", "scale" + str(scale))
    s.choose("RLDetach")
    s.page.keyboard.press("Delete")
    s.pause(350)
    s.arrange()
    s.link("Shared.out", "Critic.x")
    go("train", "back")
    if short:
        return
    s.set("Critic", freeze=True)
    go("train", "frozen")
    s.set("Critic", freeze=False)
    s.set("RLSum", b=0)
    go("train", "zero")
    s.arrange()
    unlink(s, "RLSum", "b")
    go("train", "omitted")
    s.arrange()
    unlink(s, "RLSum", "c")
    s.link("RLClip.policy", "RLSum.b")
    s.set("RLSum", b=-1)
    go("train", "cancel")
    s.arrange()
    unlink(s, "RLSum", "b")
    s.link("RLClip.value", "RLSum.b")
    s.link("RLClip.entropy", "RLSum.c")
    s.set("RLSum", b=0.5)
    go("train", "restored")
    s.arrange()
    unlink(s, "RLOptimize", "loss")
    s.add("RLDetach")
    s.arrange()
    s.link("RLSum.out", "RLDetach.x")
    s.link("RLDetach.out", "RLOptimize.loss")
    s.save()
    s.button("▶ 執行").click()
    s.pause(500)
    expect(s.button("▶ 執行")).to_be_visible(timeout=25000)
    s.pause(480)
    s.shot("P0-no-grad")
    logs = s.page.locator("body").inner_text()
    (s.out / "P0-no-grad.txt").write_text(logs[-1650:])
    assert "梯度" in logs or "求导" in logs, logs[-500:]
    s.choose("RLDetach")
    s.page.keyboard.press("Delete")
    s.pause(350)
    s.arrange()
    s.link("RLSum.out", "RLOptimize.loss")
    go("train", "reconnected")


def quality(s, go):
    s.set("RLSample", steps=64, updates=4)
    for seed in (7, 17, 27):
        s.button("設定").click()
        s.dialog.locator('input[type="number"]').fill(str(seed))
        s.page.keyboard.press("Tab")
        s.page.keyboard.press("Escape")
        s.pause(250)
        train = go("train", "seed" + str(seed))
        go(
            "eval",
            "held" + str(seed),
            checkpoint=str(train / "latest.pt"),
            eval_steps=300,
        )
        s.set("FlowRLRun", mode="train", checkpoint="", eval_steps=0)
    s.set("RLSample", steps=8, updates=1)
    s.save()


def main():
    global EX, ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--port", type=int, default=8150)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--examples", type=Path)
    args = parser.parse_args()
    if args.out is None:
        base = Path("runs/ui")
        base.mkdir(parents=True, exist_ok=True)
        ROOT = Path(tempfile.mkdtemp(prefix="algorithms-", dir=base)).resolve()
    else:
        ROOT = args.out.resolve()
    EX = args.examples or ROOT / "exports"
    print("UI output", ROOT, "examples", EX, flush=True)
    EX.mkdir(exist_ok=True, parents=True)
    (ROOT / "ui").mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for name in args.names:
            page = browser.new_page(
                viewport={"width": 1920, "height": 1080}, locale="zh-CN"
            )
            page.on("pageerror", lambda err: print("pageerror", err))
            s = Canvas(page, ROOT / "ui", 0)
            page.set_default_timeout(25000)
            page.goto(f"http://127.0.0.1:{args.port}/")
            s.pause(1400)
            try:
                run(s, name)
            except Exception:
                s.shot(name + "-failure")
                print(page.locator("body").inner_text()[-1200:])
                raise
            finally:
                page.close()
        browser.close()


if __name__ == "__main__":
    main()
