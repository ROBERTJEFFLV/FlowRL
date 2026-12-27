"""Round two module walkthrough. Every edit is a visible browser interaction."""

import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright
from gui_canvas import Canvas
import gui_memory as gm


def predict(s, text):
    print("predict", text, flush=True)
    with (s.out / "predictions.txt").open("a") as f:
        print(text, file=f)


def unlink(s, target, port):
    """Choose the wire ending at this visible port. Geometry reads only."""
    edges = s.page.locator(".react-flow__edge")
    count = edges.count()
    b = (
        s.node(target)
        .locator(f'.react-flow__handle.target[data-handleid="{port}"]')
        .bounding_box()
    )
    end = [b["x"] + b["width"] / 2, b["y"] + b["height"] / 2]
    x, y = edges.evaluate_all(
        """(edges, end) => {
        const paths = edges.map(edge=>edge.querySelector("path"));
        function point(path, d) {return path.getPointAtLength(Math.max(0,path.getTotalLength()-d)).matrixTransform(path.getScreenCTM())}
        function dist(path){const p=point(path,0);return Math.hypot(p.x-end[0],p.y-end[1])}
        const target=paths.sort((a,b)=>dist(a)-dist(b))[0];
        if(dist(target)>8) throw Error('No edge at input');
        for(const d of [22,32,45,60,80,120,170,240]){
            const p=point(target,d);
            if(document.elementFromPoint(p.x,p.y)?.closest('.react-flow__edge')===target.closest('.react-flow__edge')) return [p.x,p.y];
        }
        throw Error('Edge occluded');
    }""",
        end,
    )
    s.mouse.click(x, y)
    expect(s.page.locator(".react-flow__edge.selected")).to_have_count(1)
    s.page.keyboard.press("Delete")
    expect(edges).to_have_count(count - 1)
    print("unlink", target, port, flush=True)


def train(s, label, **params):
    return gm.run(s, "train", label, audit="full", eval_steps=0, **params)


def baseline(s, name):
    predict(
        s,
        f"{name} 预览后正常采样，训练完成时每个参与的模块应有更新。重开后从最新检查点评估，权重不写入。",
    )
    gm.run(s, "preview", name + "-preview", audit="full")
    root = train(s, name)
    s.finish(name)
    gm.run(s, "eval", name + "-eval", checkpoint=str(root / "latest.pt"), eval_steps=8)
    s.set("FlowRLRun", mode="train", checkpoint="", eval_steps=0)
    s.save()
    return root / "batch.pt"


def select_only(s, key, name, source):
    predict(
        s,
        f"{name} 仅选 {key}。初值、批次与首个损失不变。写入仅发生在所选记忆，撤销选择后全网更新恢复。",
    )
    s.arrange()
    s.link(key + ".model", "RLOptimize.parameters")
    train(s, name + "-only", fixed_batch=str(source))
    s.arrange()
    unlink(s, "RLOptimize", "parameters")
    train(s, name + "-all")
    s.set("FlowRLRun", fixed_batch="")
    s.save()
    s.arrange()


def gru(s):
    gm.camera(s, "R2_GRU")
    s.set("FlowRLEnv", num_envs=2, max_steps=8)
    s.set("RLSample", steps=10, updates=1)
    s.set("RLOptimize", clip=0.25)
    s.arrange()
    s.link("RLClip.entropy", "RLSum.c")
    batch = baseline(s, "R2_GRU")
    select_only(s, "RLGRU", "R2_GRU", batch)
    predict(s, "冻结 GRU。仅该组无梯度、无参数变化、无 Adam 状态，CNN 和头继续写入。")
    s.set("RLGRU", freeze=True)
    train(s, "Frozen", fixed_batch=str(batch))
    s.set("RLGRU", freeze=False)
    train(s, "Thawed")
    predict(
        s,
        "只在 CNN → GRU 之间插入 Detach，CNN 梯度消失，GRU 与头的原始梯度不变，接回后全部恢复。",
    )
    s.arrange()
    unlink(s, "RLGRU", "x")
    s.add("RLDetach")
    s.arrange()
    s.links("""CNN.out RLDetach.x
RLDetach.out RLGRU.x""")
    train(s, "Cut")
    s.arrange()
    gm.remove(s, "RLDetach")
    s.link("CNN.out", "RLGRU.x")
    train(s, "Rejoined")
    s.set("FlowRLRun", fixed_batch="")
    s.save()
    s.arrange()


def lstm(s):
    gm.swap(s, "R2_LSTM")
    s.node("RLState").click(button="right", position={"x": 10, "y": 6})
    s.click("重新命名")
    s.prompt("CellInit")
    s.add("RLState", "HiddenInit", initial=-0.25)
    s.set("RLLSTM", sequence=5)
    s.arrange()
    s.link("HiddenInit.state", "RLLSTM.h_in")
    batch = baseline(s, "R2_LSTM")
    select_only(s, "RLLSTM", "R2_LSTM", batch)


def fusion(s):
    gm.parallel(s, "R2_Fusion")
    batch = baseline(s, "R2_Fusion")
    predict(
        s,
        "并联记忆按四种学习率同时更新，价值头未选。保持首步前向与选择组梯度，恢复原参数组后匹配原增量。",
    )
    s.add(
        "RLParameters",
        lr_first=0.0001,
        lr_second=0.0002,
        lr_third=0.0003,
        lr_fourth=0.0004,
    )
    s.arrange()
    s.links("""CNN.model RLParameters.first
RLGRU.model RLParameters.second
Actor.model RLParameters.third
RLLSTM.model RLParameters.fourth
RLParameters.group RLOptimize.parameters""")
    s.save()
    s.export("R2_Rates")
    train(s, "R2_Rates", fixed_batch=str(batch))
    s.arrange()
    gm.remove(s, "RLParameters")
    train(s, "R2_SingleRate")
    s.set("FlowRLRun", fixed_batch="")
    s.save()
    s.arrange()


def gates(s):
    predict(
        s,
        "将双层 GRU 展开，两组投影不变，门顺序 r/z/n，候选状态在隐藏投影后乘复位门。输出和梯度应匹配并联基线。",
    )
    gm.cell(s, "R2_Cell")
    batch = baseline(s, "R2_Cell")
    for port, label in [("ir", "GateChanged"), ("iz", "GateRestored")]:
        predict(
            s,
            f"{label} 仅改 UpdateIn.a 为 {port}。ir 只读对比应改变动作概率，iz 接回后应恢复基线梯度。",
        )
        gm.inspect_module(s, "GRU Cell")
        gm.inspect_module(s, "GRU Gates")
        unlink(s, "UpdateIn", "a")
        s.link("RLGRUFields." + port, "UpdateIn.a")
        s.shot(label + "-edge")
        gm.back(s)
        gm.back(s)
        s.save()
        train(s, label, fixed_batch=str(batch), compare_policy=port == "ir")
    s.set("FlowRLRun", fixed_batch="")
    s.save()
    s.arrange()


def features(s):
    predict(
        s,
        "新空图。MuJoCo 单相机双裁剪，分支 A 与 B 各自保留 4×16×8，第一层卷积后先预测，再分到策略和价值。",
    )
    s.begin("R2_Maps")
    s.add("Start")
    s.add(
        "FlowRLEnv",
        env_id="FlowRL-CameraPendulum-v0",
        obs_key="cart",
        image_key="camera",
        max_steps=8,
    )
    s.add("FlowRLRun", audit="full")
    s.add("RLInput")
    s.arrange()
    s.links("""開始.trigger FlowRLEnv.__trigger
FlowRLEnv.env FlowRLRun.env""")
    s.add("FlowRLTarget", source="csv")
    s.add("FlowRLTracking", reward_mode="add", weight=0.2)
    s.arrange()
    s.links("""FlowRLTarget.reference FlowRLRun.reference
FlowRLTracking.tracking FlowRLRun.tracking""")
    s.save()
    for name, left in [("A", 0), ("B", 32)]:
        s.add("SequentialModel")
        s.empty("CNN " + name, "3x64x32")
        s.append(
            "Conv2d", in_channels=3, out_channels=4, kernel_size=4, stride=4, padding=0
        )
        s.append("ReLU")
        expect(s.role("complementary", name="逐层检查")).to_contain_text("数值前向通过")
        s.shot("conv-" + name)
        s.commit()
        s.add("RLCrop", "Crop" + name, left=left)
        s.add("RLNetwork", "Model" + name)
        s.add("RLCall", "Encode" + name)
        s.arrange()
        s.links(f"""RLInput.pixels Crop{name}.x
Crop{name}.out Encode{name}.x
Model{name}.model Encode{name}.model""")
        s.link("CNN " + name + ".model", "Model" + name + ".network")
        s.save()


def local(s):
    s.add("PythonScript", "Pair")
    s.choose("Pair")
    s.page.locator(".cm-content").click()
    s.page.keyboard.press("Control+a")
    s.page.keyboard.insert_text("""def run(inputs, params):
    def pair(a, b):
        return a + 2*b, 3*a - b
    return {"out1": pair}""")
    s.pause(800)
    s.shot("local-python")
    s.clear()
    s.add("RLFunction", "Mix")
    s.add("RLLayer", "TailA", kind="cnn", width=8)
    s.add("RLLayer", "TailB", kind="cnn", width=8)
    s.add("RLJoin", "Vision", axis="channel")
    s.arrange()
    s.links("""Pair.out1 Mix.fn
EncodeA.out Mix.a
EncodeB.out Mix.b
Mix.out TailA.x
Mix.second TailB.x
TailA.out Vision.a
TailB.out Vision.b""")
    s.add("RLJoin", "State")
    s.add("RLJoin", "Features")
    s.add("RLMath", "Target", op="scale", k=1.0)
    s.arrange()
    s.links("""Vision.out State.a
RLInput.vector State.b
RLInput.goal Target.a
State.out Features.a
Target.out Features.b""")
    s.save()
    s.add("SequentialModel")
    s.empty("Map predictor", "4x16x8")
    s.append(
        "Conv2d", in_channels=4, out_channels=4, kernel_size=1, stride=1, padding=0
    )
    s.commit()
    s.add("RLNetwork", "Predictor")
    s.button("排版模式").click()
    s.click("排版全部")
    s.pause(550)
    s.arrange()
    s.add("RLCall", "Predict")
    s.add("RLDetach", "Stop")
    s.add("RLMath", "Error", op="mse")
    s.arrange()
    s.link("Map predictor.model", "Predictor.network")
    s.links("""Predictor.model Predict.model
EncodeA.out Predict.x
EncodeB.out Stop.x
Predict.out Error.a
Stop.out Error.b""")
    s.shot("before-flatten")
    s.save()


def branches(s):
    s.add("RLGRU", hidden=8, bptt=2, sequence=4)
    s.add("RLLSTM", hidden=12, bptt=3, sequence=5)
    s.add("RLJoin", "Merged")
    s.add("RLLayer", "Actor", kind="actor")
    s.add("RLLayer", "Critic", kind="critic")
    s.arrange()
    s.links("""Features.out RLGRU.x
Features.out RLLSTM.x
RLGRU.y Merged.a
RLLSTM.y Merged.b
Merged.out Actor.x
Merged.out Critic.x""")
    s.add("RLSample", steps=8, updates=1)
    s.add("RLClip")
    s.add("RLSum", d=0.15)
    s.add("RLOptimize", clip=0.25)
    s.arrange()
    s.links("""Actor.out RLSample.actor
Critic.out RLSample.critic
RLSample.batch RLClip.batch
RLSample.batch FlowRLRun.rollout
RLClip.policy RLSum.a
RLClip.value RLSum.b
RLClip.entropy RLSum.c
Error.out RLSum.d
RLSum.out RLOptimize.loss
RLOptimize.step FlowRLRun.optimize""")
    s.arrange()
    s.save()


def experiments(s, batch):
    from gui_vision import replace

    s.arrange()
    s.set("FlowRLRun", fixed_batch=str(batch), compare_policy=True)
    for label, port, change, restore in [
        ("A", "CropA", dict(left=4), dict(left=0)),
        ("B", "CropB", dict(left=28), dict(left=32)),
        ("Goal", "Target", dict(k=0), dict(k=1)),
    ]:
        predict(
            s,
            f"仅改 {port}，第一处分歧为 {port}.out。其他来源、初始权重与行为样本不变。",
        )
        for suffix, attrs in [("Changed", change), ("Restored", restore)]:
            s.arrange()
            s.set(port, **attrs)
            train(s, label + suffix)
    predict(
        s, "交换局部函数两个输入，两个非对称输出均应不同，权重和两支输入不变。再接回。"
    )
    for order, label in [("BA", "Swapped"), ("AB", "Original")]:
        s.arrange()
        replace(s, "Encode" + order[0] + ".out", "Mix.a")
        replace(s, "Encode" + order[1] + ".out", "Mix.b")
        train(s, label)
    s.set("FlowRLRun", compare_policy=False)
    predict(s, "只改奖励系数，当前决策和预测误差不变，奖励、优势和更新改变。再恢复。")
    for weight, label in [(0.75, "RewardChanged"), (0.2, "RewardRestored")]:
        s.arrange()
        s.set("FlowRLTracking", weight=weight)
        train(s, label)
    s.arrange()
    predict(s, "仅更新第一支，另一支的权重及状态不应变化。")
    s.link("ModelA.model", "RLOptimize.parameters")
    train(s, "SelectA")
    s.arrange()
    unlink(s, "RLOptimize", "parameters")
    s.set("FlowRLRun", fixed_batch="")
    s.save()
    gm.variant(s, "R2_Shared")
    predict(s, "将第二次调用改接第一套权重，ModelA 参数唯一，两输入仍产生独立输出。")
    replace(s, "ModelA.model", "EncodeB.model")
    s.save()
    baseline(s, "R2_Shared")


def goal_probe(s):
    p = s.page
    s.tab("圖表")
    s.role("tabpanel").first.get_by_text("R2_Maps", exact=True).click()
    s.pause(650)
    s.tab("節點")
    s.arrange()
    gm.variant(s, "R2_Goal")
    s.choose("FlowRLTarget")
    predict(
        s,
        "旧 targets.csv 在 0.28 秒内全零。换用独立 0.04 秒间隔非对称目标探针，固定批后将 Target.k 置零，Target 后的决策改变，原始奖励和目标保持。",
    )
    with p.expect_file_chooser() as choose:
        p.get_by_text("↑", exact=True).click()
    choose.value.set_files(str(Path("examples/round2/goal_probe.csv").resolve()))
    s.pause(650)
    s.shot("csv")
    s.clear()
    s.arrange()
    probe = baseline(s, "R2_Goal")
    s.arrange()
    s.set("Target", k=0)
    train(s, "ZeroGoal", fixed_batch=str(probe), compare_policy=True)
    s.arrange()
    s.set("Target", k=1)
    train(s, "ResetGoal", compare_policy=False)
    s.set("FlowRLRun", fixed_batch="")
    s.save()
    predict(
        s,
        "融合后用一层 20 维 Tanh 替代并联记忆。输入特征和局部损失保留，决策不再有隐藏状态。",
    )
    gm.variant(s, "R2_MLP")
    s.arrange()
    for name in ("RLGRU", "RLLSTM", "Merged"):
        gm.remove(s, name)
    s.add("RLLayer", "Dense", kind="dense", width=20)
    s.arrange()
    s.links("""Features.out Dense.x
Dense.out Actor.x
Dense.out Critic.x""")
    s.save()
    baseline(s, "R2_MLP")


def copy_nested(s):
    """Continue on the GUI-built R2_Cell graph, in a separate variant."""
    gm.variant(s, "R2_Nested")
    s.choose("GRU Cell")
    p = s.page
    p.keyboard.press("Control+c")
    p.keyboard.press("Control+v")
    s.pause(430)
    s.arrange()
    s.shot("copied")
    copied = (
        p.locator(".react-flow__node")
        .filter(has=p.get_by_text("GRU Cell", exact=True))
        .last
    )
    rename(s, copied, "Dormant")
    s.arrange()
    s.link("RLInput.vector", "Dormant.x")
    s.save()


def rename(s, item, caption):
    item.click(button="right", position={"x": 12, "y": 6})
    s.click("重新命名")
    s.prompt(caption)
    s.pause(400)


def nested(s):
    from gui_vision import replace

    p = s.page
    gm.variant(s, "R2_Instances")
    predict(
        s,
        "两处子图调用各自命名，未连接输出时不应进入策略。换线后应使用另一条实例路径，输出仍一致。",
    )
    panels = p.locator(".react-flow__node").filter(
        has=p.get_by_text("GRU Cell", exact=True)
    )
    if panels.count() == 2:
        rename(s, panels.last, "Dormant")
    rename(s, s.node("GRU Cell"), "Active")
    s.arrange()
    s.save()
    s.shot("instances")
    baseline(s, "R2_Instances")
    s.arrange()
    for name in ["Active", "Dormant"]:
        expect(s.node(name)).to_have_count(1)
    gm.inspect_module(s, "Active")
    gm.inspect_module(s, "GRU Gates")
    s.set("UpdateIn", op="subtract")
    s.clear()
    expect(s.node("UpdateIn")).to_contain_text("subtract")
    s.shot("nested-edit")
    p.keyboard.press("Control+z")
    s.pause(480)
    expect(s.node("UpdateIn")).to_contain_text("add")
    s.shot("nested-undo")
    for menu in (True, False):
        if menu:
            s.node("NextHidden").click(button="right", position={"x": 14, "y": 7})
            s.click("刪除")
        else:
            s.choose("NextHidden")
            p.keyboard.press("Delete")
        s.pause(380)
        s.shot("warning-menu" if menu else "warning-key")
        chunks = [
            v
            for v in p.locator("body").inner_text().split("\n")
            if "删除影响共享子图端口" in v
        ]
        print(chunks)
        assert all(t in chunks[-1] for t in ["Active", "Dormant", "GRU Gates", "out"])
        p.keyboard.press("Control+z")
        s.pause(430)
        assert s.node("NextHidden").count() == 1
    gm.back(s)
    gm.back(s)
    s.arrange()
    gm.variant(s, "R2_Rerouted")
    replace(s, "Dormant.y", "RLJoin.a")
    s.save()
    baseline(s, "R2_Rerouted")


def script_cases(s):
    p = s.page
    base = s.out.parent
    s.out = base / "scripts"
    s.out.mkdir(exist_ok=True)
    from gui_vision import replace

    predict(
        s,
        "CNN 连接二元局部算子，正常预览后断开 b，预期函数局部报错。补回 b，清空代码，执行应再次被拒绝。",
    )
    s.tab("圖表")
    s.role("tabpanel").first.get_by_text("R2_GRU", exact=True).click()
    s.pause(500)
    s.tab("節點")
    s.arrange()
    gm.variant(s, "R2_Script")
    s.add("PythonScript", "Duo")
    s.add("RLFunction")
    s.arrange()
    s.links("Duo.out1 RLFunction.fn\nCNN.out RLFunction.a\nCNN.out RLFunction.b")
    replace(s, "RLFunction.out", "RLGRU.x")

    def script(code):
        s.choose("Duo")
        p.locator(".cm-content").click()
        p.keyboard.press("Control+a")
        p.keyboard.press("Backspace")
        if code:
            p.keyboard.insert_text(code)
        s.pause(650)
        s.shot("ready" if code else "empty")
        s.clear()

    def error(label):
        s.arrange()
        s.save()
        s.button("▶ 執行").click()
        s.pause(1150)
        if label == "empty-fn":
            record = s.node("Duo").inner_text()
            assert "script defines none" in record and "尚未輸入程式碼" in record
            (s.out / "empty-retry.txt").write_text(record)
            s.shot("empty-retry")
        if s.button("运行结果与梯度").is_enabled():
            s.button("运行结果与梯度").click()
            s.pause(430)
        raw = (
            s.dialog.inner_text()
            if s.dialog.count()
            else p.locator("body").inner_text()[-540:]
        )
        s.shot(label)
        (s.out / (label + ".txt")).write_text(raw)
        print(raw[:300])
        if label == "missing-b":
            assert "missing 1 required positional argument: 'b'" in raw
        if s.dialog.count():
            s.hit("关闭结果")
        s.pause(260)

    source = "def run(inputs, params):\n    return {'out1': lambda a,b:a+0.2*b}"
    script(source)
    gm.run(s, "preview", "First")
    s.arrange()
    unlink(s, "RLFunction", "b")
    error("missing-b")
    s.arrange()
    s.link("CNN.out", "RLFunction.b")
    script("")
    error("empty-fn")
    s.arrange()
    script(source)
    gm.run(s, "preview", "Last")
    s.save()
    s.finish("R2_Script")
    s.out = s.out / "retry"
    s.out.mkdir(exist_ok=True)
    show_script_failure(s)


def show_script_failure(s):
    p = s.page
    predict(
        s,
        "重开已保存的 R2_Script，仅清空 Duo。执行应在此节点终止，下游结果入口能显示本次上游错误，点击后应选中 Duo。修复后预览应恢复正常。",
    )
    s.arrange()
    s.choose("Duo")
    editor = p.locator(".cm-content")
    source = editor.inner_text()
    assert "lambda a,b" in source
    editor.click()
    p.keyboard.press("Control+a")
    p.keyboard.press("Backspace")
    s.pause(650)
    s.clear()
    s.arrange()
    s.save()
    s.button("▶ 執行").click()
    expect(s.node("Duo")).to_contain_text("script defines none", timeout=15000)
    s.shot("failed-node")
    s.button("运行结果与梯度").click()
    s.pause(480)
    raw = s.dialog.inner_text()
    (s.out / "upstream.txt").write_text(raw)
    s.shot("upstream")
    assert "script defines none" in raw and "RunDataExpiredError" not in raw
    s.dialog.get_by_role("button", name="定位报错节点 Duo", exact=False).click()
    s.pause(700)
    s.shot("located")
    selected = p.locator(".react-flow__node.selected")
    expect(selected).to_have_count(1)
    expect(selected).to_contain_text("Duo")
    (s.out / "located.txt").write_text(selected.inner_text())
    expect(s.dialog).to_contain_text("PythonScript")
    editor = s.dialog.locator(".cm-content")
    editor.click()
    p.keyboard.press("Control+a")
    p.keyboard.insert_text(source)
    s.pause(720)
    s.shot("correction")
    p.keyboard.press("Escape")
    s.pause(350)
    s.clear()
    gm.run(s, "preview", "Recovered")
    s.save()


def maps(s):
    features(s)
    local(s)
    branches(s)
    batch = baseline(s, "R2_Maps")
    experiments(s, batch)
    goal_probe(s)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--port", type=int, default=8151)
    arg.add_argument("--out", type=Path, required=True)
    arg.add_argument("--task", choices=("memory", "maps", "actions"), default="memory")
    args = arg.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        p = browser.new_page(viewport=dict(width=1920, height=1080), locale="zh-CN")
        s = Canvas(p, args.out, 0)
        p.goto(f"http://127.0.0.1:{args.port}/")
        s.pause(1400)
        print(
            "browser",
            browser.version,
            p.viewport_size,
            p.locator("script[src]").evaluate_all("els=>els.map(t=>t.src)"),
        )
        try:
            if args.task == "actions":
                predict(s, "只截断 h1 之后的梯度，L=9，输入梯度应从 6,6 到 0,6。")
                gm.action_paths(s)
            elif args.task == "memory":
                for build in (gru, lstm, fusion, gates):
                    build(s)
                s.out = args.out.parent / "nested"
                s.out.mkdir(parents=True, exist_ok=True)
                copy_nested(s)
                nested(s)
                script_cases(s)
            else:
                maps(s)
        except Exception:
            s.shot("blocked")
            raise
        finally:
            browser.close()


if __name__ == "__main__":
    main()
