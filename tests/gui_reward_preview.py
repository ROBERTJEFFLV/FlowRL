"""Exercise sample-local reward edits and trace metadata on an empty canvas."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

from playwright.sync_api import expect, sync_playwright

from gui_canvas import Canvas


def create(s, name):
    s.begin(name)
    s.add("Start")
    s.add("FlowRLEnv", env_id="InvertedPendulum-v5")
    s.add("FlowRLRun")
    s.add("FlowRLReward", feature_weight=-0.5, operation="delta")
    s.arrange()
    s.links("""開始.trigger FlowRLEnv.__trigger
FlowRLEnv.env FlowRLRun.env
FlowRLReward.reward_fn FlowRLRun.reward_fn""")
    s.add("RLInput")
    s.add("RLLayer", "Actor", kind="actor")
    s.add("RLLayer", "Critic", kind="critic")
    s.add("RLSample")
    s.arrange()
    s.links("""RLInput.vector Actor.x
RLInput.vector Critic.x
Actor.out RLSample.actor
Critic.out RLSample.critic
RLSample.batch FlowRLRun.rollout""")
    s.add("RLClip")
    s.add("RLSum")
    s.add("RLOptimize")
    s.arrange()
    s.links("""RLSample.batch RLClip.batch
RLClip.policy RLSum.a
RLClip.value RLSum.b
RLSum.out RLOptimize.loss
RLOptimize.step FlowRLRun.optimize""")
    s.arrange()
    s.save()
    run = s.execute("train", "train", eval_steps=0)
    for filename in ("report.json", "execution.json", "plan.json", "metrics.jsonl"):
        copyfile(run / filename, s.out / filename)
    s.export(name)
    s.button("运行结果与梯度").click()
    s.hit("样本与奖励")
    s.shot("sample")
    (s.out / "sample.txt").write_text(s.dialog.inner_text())
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8141)
    parser.add_argument("--name", default="RewardCheck")
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(
            viewport={"width": 2400, "height": 1600}, locale="zh-CN"
        )
        events = []
        page.on("request", lambda request: events.append(request.method))
        page.on(
            "websocket",
            lambda ws: ws.on("framesent", lambda frame: events.append("WS")),
        )
        s = Canvas(page, args.output, 0)
        page.goto(f"http://127.0.0.1:{args.port}/")
        s.pause(1400)
        run = create(s, args.name)
        sample = json.loads((run / "report.json").read_text())["sample"]
        value = s.dialog.get_by_role("status", name="试算奖励")
        field = s.dialog.get_by_role("spinbutton", name="base 试算权重")
        expect(field).to_have_value("1")
        events.clear()
        before = float(value.inner_text())
        field.fill("2")
        s.shot("trial")
        after = float(value.inner_text())
        assert abs(after - before - sample["terms"]["base"]["raw"]) < 1e-5
        field.fill("")
        expect(value).to_have_text("不可计算")
        s.hit("恢复原权重")
        assert float(value.inner_text()) == before
        assert before != after
        edits = list(events)
        assert not edits, edits
        s.hit("执行图")
        row = (
            s.dialog.get_by_role("row")
            .filter(has_text="next.observation")
            .filter(has_text="environment · time")
            .last
        )
        expect(row).to_contain_text("before_reset")
        row.scroll_into_view_if_needed()
        s.shot("axes")
        s.hit("关闭结果")
        s.export("unchanged")
        assert json.loads((s.out / (args.name + ".json")).read_text()) == json.loads(
            (s.out / "unchanged.json").read_text()
        )
        assert (s.out / "execution.json").read_bytes() == (
            run / "execution.json"
        ).read_bytes()
        result = dict(
            before=before,
            after=after,
            reverted=before,
            network_events=edits,
            graph_unchanged=True,
            execution_unchanged=True,
        )
        (s.out / "trial.json").write_text(json.dumps(result, indent=2))
        print(result)
        browser.close()


if __name__ == "__main__":
    main()
