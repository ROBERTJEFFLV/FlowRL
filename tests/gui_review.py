"""Test the built FlowRL editor through native controls and the local stdio MCP.

From the checkout root, in an environment with Playwright, Pillow and mcp:
    python tests/gui_review.py [--browser /path/to/chromium]

FLOWRL_PYTHON and FLOWRL_MCP_PYTHON can select separate installed interpreters.
The launcher serves the production files with the normal editor backend and no
device doctor. This checks review and undo, never training, simulators or gradients.
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import socket
import sys
import tempfile
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image
from playwright.async_api import async_playwright, expect

ROOT = Path.cwd()
CODEFY = ROOT / "vendor/CodefyUI"
DIST = CODEFY / "frontend/dist"


@asynccontextmanager
async def isolated_editor(out):
    """Use one disposable local session. Never read a user's workspace or project."""
    with tempfile.TemporaryDirectory(prefix="flowrl-editor-") as scratch:
        data = Path(scratch) / "data"
        projects = Path(scratch) / "projects"
        projects.mkdir()
        for directory in ("graphs", "models", "images", "media", "files", "presets"):
            (data / directory).mkdir(parents=True)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = str(sock.getsockname()[1])
        env = {
            k: os.environ[k]
            for k in ("PATH", "HOME", "LANG", "TMPDIR", "VIRTUAL_ENV")
            if k in os.environ
        }
        env.update(
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=os.pathsep.join([str(ROOT), str(CODEFY / "backend")]),
            FLOWRL_PYTHON=os.environ.get("FLOWRL_PYTHON", sys.executable),
            FLOWRL_MCP_PYTHON=os.environ.get("FLOWRL_MCP_PYTHON", sys.executable),
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES="",
            HF_HUB_OFFLINE="1",
            FLOWRL_ORIGIN_TAGS="1",
            FLOWRL_EDITOR="1",
            FLOWRL_CODEFY_HOME=str(CODEFY),
            FLOWRL_CODEFY_DATA=str(data),
            CODEFYUI_PROJECTS_ROOT=str(projects),
            CODEFYUI_DEFAULT_PROJECT="false",
            CODEFYUI_USER_DATA_DIR=str(data),
            CODEFYUI_FLAT_DATA_DIR=str(data),
            CODEFYUI_CUSTOM_NODES_DIR=str(ROOT / "codefy/nodes"),
            CODEFYUI_SKILLS_EXTRA_DIRS=str(ROOT / "codefy/skills"),
            CODEFYUI_DB_PATH=str(data / "codefyui.db"),
            CODEFYUI_DATA_FILES_DIR=str(data / "files"),
            CODEFYUI_USER_PRESETS_DIR=str(data / "presets"),
            PORT=port,
            CODEFYUI_PORT=port,
            CODEFYUI_HOST="127.0.0.1",
        )
        url = f"http://127.0.0.1:{port}"
        with (out / "server.log").open("xb") as log:
            server = await asyncio.create_subprocess_exec(
                env["FLOWRL_PYTHON"],
                "-B",
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                port,
                "--no-access-log",
                env=env,
                stdout=log,
                stderr=log,
            )
            try:
                for _ in range(180):
                    if server.returncode is not None:
                        raise RuntimeError("Editor startup failed. Check server.log")
                    if (data / "session.token").exists():
                        try:
                            _, writer = await asyncio.open_connection(
                                "127.0.0.1", int(port)
                            )
                        except OSError:
                            pass
                        else:
                            writer.close()
                            await writer.wait_closed()
                            break
                    await asyncio.sleep(0.5)
                else:
                    raise TimeoutError("Local editor startup timed out")
                params = StdioServerParameters(
                    command="bash",
                    args=["mcp.sh", "--canvas-port", port, "--allow-write"],
                    env=env,
                )
                async with (
                    stdio_client(params) as streams,
                    ClientSession(*streams) as session,
                ):
                    await session.initialize()
                    yield url, session
            finally:
                if server.returncode is None:
                    server.terminate()
                    try:
                        await asyncio.wait_for(server.wait(), timeout=8)
                    except TimeoutError:
                        server.kill()
                        await server.wait()


async def verify_served(request, url):
    """Check each HTTP response against the file included in the release hash."""
    digest = hashlib.sha256()
    counts = Counter()
    for file in sorted(DIST.rglob("*")):
        if not file.is_file():
            continue
        name = file.relative_to(DIST).as_posix()
        response = await request.get(
            url + "/" + (name if name != "index.html" else ""), max_redirects=0
        )
        data = await response.body()
        assert response.status == 200 and data == file.read_bytes(), name
        await response.dispose()
        counts[file.suffix] += 1
        digest.update(name.encode() + b"\0")
        digest.update(hashlib.sha256(data).digest())
    html = (DIST / "index.html").read_text(encoding="utf-8")
    (bundle,) = re.findall(r'<script[^>]+src="([^"]+)"', html)
    return {
        "bundle": bundle,
        "dist_sha256": digest.hexdigest(),
        "served_files": dict(counts),
    }


def signature(graph):
    return (
        {n["id"]: (n["type"], n["data"]["params"]) for n in graph["nodes"]},
        Counter(
            (e["source"], e["sourceHandle"], e["target"], e["targetHandle"])
            for e in graph["edges"]
        ),
    )


def same_graph(before, after):
    assert all(
        before[k] == after[k] for k in ("edges", "nodes", "modules", "canvas_id")
    )


class Review:
    def __init__(self, page, session, out):
        self.page, self.session, self.out = page, session, out
        self.dialog = page.get_by_role("dialog").last
        self.nodes = page.locator(".react-flow__node")
        self.tex = page.locator("section[aria-label=执行公式] annotation")
        self.errors = []
        page.on("pageerror", lambda exc: self.errors.append(str(exc)))
        page.on("request", self.request)
        page.on("websocket", lambda ws: ws.on("framesent", self.outgoing))
        page.set_default_timeout(10000)

    def button(self, label):
        return self.page.get_by_role("button", name=label, exact=True)

    def text(self, label):
        return self.page.get_by_text(label, exact=True)

    async def shot(self, name):
        await self.page.wait_for_timeout(280)
        await self.page.screenshot(path=self.out / (name + ".png"))
        print(self.out.name, name, flush=True)

    async def blank(self, project):
        await self.page.locator("button").first.click()
        await self.text("新建项目…").first.click()
        await self.dialog.get_by_role("textbox").fill(project)
        await self.text("创建并打开").first.click()
        await self.text("空白图").first.click()
        await expect(self.button("AI 编辑")).to_be_visible()
        await expect(self.nodes).to_have_count(0)
        await self.shot("00-blank")

    async def open_file(self, path):
        await self.button("文件").click()
        async with self.page.expect_file_chooser() as choice:
            await self.text("导入...").first.click()
        await (await choice.value).set_files(path)
        await self.page.wait_for_timeout(800)

    async def diagram(self, name, title, *, code=False):
        for kind in ("SVG", "PNG"):
            async with self.page.expect_download(timeout=20000) as transfer:
                if code:
                    panel = self.page.locator("section[aria-label=节点源码]")
                    await panel.get_by_role("button", name=kind, exact=True).click()
                else:
                    await self.button("导出").click()
                    await self.text(f"导出架构图 ({kind})").first.click()
            path = self.out / f"{name}.{kind.lower()}"
            await (await transfer.value).save_as(path)
            if kind == "SVG":
                root = ElementTree.parse(path).getroot()
                assert title in root.findtext("{http://www.w3.org/2000/svg}title")
            else:
                with Image.open(path) as image:
                    assert min(image.size) > 0
                    image.verify()

    async def export_json(self, name):
        await self.button("导出").click()
        async with self.page.expect_download() as file:
            await self.text("导出为 JSON").first.click()
            await self.dialog.get_by_role("textbox").fill(name)
            await self.dialog.get_by_role("button", name="确定", exact=True).click()
        dest = self.out / f"{name}.json"
        await (await file.value).save_as(dest)
        return dest

    async def actor(self):
        path = ROOT / "docs/ActorLab.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        await self.open_file(path)
        overview = self.page.locator("[aria-label=网络架构总览]")
        await expect(overview).to_contain_text("13 节点 · 7 模块")
        await self.shot("01-actorlab")
        await self.diagram("02-overview", "网络架构总览")
        await self.button("全部跨模块连线 ›").click()
        detail = self.page.locator("aside[aria-label=跨模块连线详情]")
        await expect(detail.locator("code")).to_have_count(12)
        valid = {
            f"{e['source']}.{e['sourceHandle']} → {e['target']}.{e['targetHandle']}"
            for e in original["edges"]
        }
        assert all(
            edge in valid for edge in await detail.locator("code").all_inner_texts()
        )
        await self.shot("03-cross-module")
        await detail.get_by_role("button", name="关闭").click()
        await self.button("进入Actor 策略").click()
        await expect(
            self.page.locator("[aria-label=外部来源] button[data-edge-id]")
        ).to_have_count(1)
        await expect(
            self.page.locator("[aria-label=下游去向] button[data-edge-id]")
        ).to_have_count(3)
        await self.shot("04-actor-internal")
        await self.diagram("05-actor", "Actor 策略")
        await expect(self.nodes).to_have_count(1)
        await self.nodes.first.click(position={"x": 24, "y": 14})
        src = self.page.locator("section[aria-label=节点源码]")
        await expect(src.locator("small")).to_contain_text("flowrl/canvas.py")
        assert len(await src.locator("pre code").inner_text()) > 50
        await self.button("内部结构").click()
        await expect(self.page.locator("section[aria-label=内部结构]")).to_contain_text(
            "self.head.width"
        )
        await self.page.get_by_role("button", name=re.compile("查看模型实现")).click()
        await expect(src.locator("small")).to_contain_text("flowrl/canvas.py")
        await expect(src.locator("pre code")).to_contain_text("def model")
        await self.shot("06-source")
        await src.locator("summary").click()
        await self.diagram("07-code", "RLLayer", code=True)
        dest = await self.export_json("ActorReview")
        assert signature(original) == signature(
            json.loads(dest.read_text(encoding="utf-8"))
        )
        await self.open_file(dest)
        await expect(overview).to_contain_text("13 节点 · 7 模块")
        await self.button("全部节点").click()
        await expect(self.nodes).to_have_count(len(original["nodes"]))
        assert {
            await n.get_attribute("data-id") for n in await self.nodes.all()
        } == set(signature(original)[0])
        await expect(self.page.locator(".react-flow__edge")).to_have_count(
            len(original["edges"])
        )
        await self.shot("08-reopened")

    async def subgraph(self):
        await self.open_file(ROOT / "codefy/graphs/02_mujoco.json")
        await self.page.get_by_role(
            "button", name=re.compile("，2 条连线")
        ).first.click()
        detail = self.page.locator("aside[aria-label=跨模块连线详情]")
        await expect(detail.locator("code")).to_have_count(2)
        await detail.get_by_role("button", name="关闭").click()
        await self.button("全部节点").click()
        model = self.page.locator(".react-flow__node[data-id=models]")
        await model.dblclick()
        await expect(self.page.get_by_test_id("subgraph-breadcrumb")).to_contain_text(
            "Actor · Critic"
        )
        await expect(self.text("编辑模型架构")).to_have_count(2)
        await self.shot("09-subgraph")
        await self.button("主图").click()
        await expect(model).to_be_visible()

    async def formula(self):
        await self.open_file(ROOT / "examples/round2/P0.json")
        for name in ("Actor 策略", "Critic 价值"):
            control = self.button("进入" + name)
            await expect(control).to_be_in_viewport()
            await control.click()
            for side in ("外部来源", "下游去向"):
                await expect(
                    self.page.locator(f"[aria-label={side}] button[data-edge-id]")
                ).to_have_count(1)
            await self.button("← 网络架构").click()
        await self.button("进入损失").click()
        target = self.nodes.filter(has=self.text("加权求和"))
        await target.click(position={"x": 18, "y": 12})
        await expect(self.tex).to_contain_text("0.5")
        field = self.page.get_by_role("spinbutton").nth(1)
        for value in ("0.08", "0.16"):
            await field.fill(value)
            await field.press("Tab")
            await expect(self.tex).to_contain_text(value)
            await self.page.locator(
                "section[aria-label=执行公式]"
            ).scroll_into_view_if_needed()
            await self.shot("10-weight-" + value)
            # Native undo coalesces typing on the same node within one second.
            await self.page.wait_for_timeout(1100)
        await self.page.keyboard.press("Control+z")
        await expect(self.tex).to_contain_text("0.08")
        await self.shot("11-undo-weight")

    async def tool(self, name, **params):
        result = await self.session.call_tool(name, params)
        assert not result.isError, result.content
        assert isinstance(result.structuredContent, dict)
        return result.structuredContent

    async def inspect(self):
        return await self.tool("inspect_current_canvas")

    async def synced(self, check):
        async with asyncio.timeout(15):
            while True:
                view = await self.inspect()
                if check(view):
                    return view
                await asyncio.sleep(0.25)

    async def propose(self, before, operations):
        target = {k: before[k] for k in ("canvas_id", "revision")}
        plan = await self.tool("preview_canvas_edit", operations=operations, **target)
        preview = await self.inspect()
        same_graph(before, preview)
        assert preview["revision"] == target["revision"]
        send = await self.tool("send_canvas_edit", plan_id=plan["plan_id"], **target)
        assert send["status"] == "pending"
        await expect(self.button("确认应用")).to_be_enabled(timeout=15000)
        pending = await self.synced(lambda view: view.get("pending_displayed", False))
        same_graph(before, pending)
        assert (
            pending["pending_plan_id"] == plan["plan_id"]
            and pending["revision"] == target["revision"]
        )
        return plan["plan_id"]

    async def restore_pending(self, before, plan_id):
        # Suspend the real tab. There is no mocked clock or injected JavaScript.
        page = self.page
        cd = await page.context.new_cdp_session(page)
        tab = await page.context.new_page()
        await tab.bring_to_front()
        await cd.send("Debugger.enable")
        await cd.send("Debugger.pause")
        try:
            await asyncio.sleep(66)
            late = await self.inspect()
            same_graph(before, late)
            assert late["status"] == "pending" and late["pending_plan_id"] == plan_id
            assert late["sync_delayed"] and late["last_sync_age_s"] >= 60
        finally:
            await cd.send("Debugger.resume")
            await cd.send("Debugger.disable")
            await cd.detach()
            await tab.close()
            await page.bring_to_front()
        await expect(self.button("确认应用")).to_be_enabled()
        now = await self.synced(lambda view: not view.get("sync_delayed", False))
        same_graph(before, now)
        assert (
            now["pending_plan_id"] == plan_id and now["revision"] == before["revision"]
        )
        if before["nodes"]:
            await self.shot("13-resume")
        return late["last_sync_age_s"]

    async def share(self):
        await self.button("AI 编辑").click()
        await self.button("分享当前画布").click()
        await expect(self.dialog).to_contain_text("正在分享 · 修订")
        return await self.inspect()

    async def stop(self):
        await self.button("停止分享").click()
        await expect(self.dialog).to_contain_text("未分享")
        await self.dialog.get_by_role("button", name="关闭", exact=True).click()

    def outgoing(self, payload):
        if isinstance(payload, str):
            try:
                packet = json.loads(payload)
            except ValueError:
                return
            if isinstance(packet, dict) and packet.get("action") == "execute":
                self.errors.append("Unexpected execution request")

    def request(self, request):
        if (
            request.method == "POST"
            and urlsplit(request.url).path.rstrip("/") == "/api/runs"
        ):
            self.errors.append("Unexpected job submission")

    async def breakout(self):
        """Review the teaching proposal on a shared blank tab. Never execute its scripts."""
        before = await self.share()
        assert not before["nodes"] and not before["edges"]
        assert not before.get("script_read_enabled", False)
        program = ROOT / "examples/breakout114/proposal.py"
        result = await asyncio.create_subprocess_exec(
            sys.executable,
            "-B",
            str(program),
            stdout=asyncio.subprocess.PIPE,
        )
        stdout, _ = await result.communicate()
        assert result.returncode == 0
        operations = json.loads(stdout)
        plan_id = await self.propose(before, operations)
        await expect(
            self.dialog.locator("section[aria-label=脚本改动] pre code")
        ).to_have_count(2)
        await expect(self.nodes).to_have_count(0)
        age = await self.restore_pending(before, plan_id)
        await self.button("确认应用").click()
        await expect(self.button("撤销本次修改")).to_be_enabled()
        applied = await self.synced(lambda view: view.get("status") == "applied")
        assert applied["last"]["plan_id"] == plan_id
        kinds = {node["id"]: node["type"] for node in applied["nodes"]}
        assert Counter(kinds.values()) == Counter(
            op["node_type"] for op in operations if op["op"] == "add_node"
        )
        assert len(applied["edges"]) == sum(op["op"] == "connect" for op in operations)
        scripts = [node for node in applied["nodes"] if node["type"] == "PythonScript"]
        assert len(scripts) == 2
        for script in scripts:
            assert script["outputs"] == [{"name": "out1", "data_type": "ANY"}]
        targets = {
            (kinds[e["target"]], e["targetHandle"])
            for e in applied["edges"]
            if kinds[e["source"]] == "PythonScript" and e["sourceHandle"] == "out1"
        }
        assert targets == {("FlowRLRun", "observation_fn"), ("FlowRLReward", "formula")}
        assert not self.errors, self.errors
        await self.dialog.get_by_role("button", name="关闭", exact=True).click()
        dest = await self.export_json("TeachingReview")
        exported = json.loads(dest.read_text(encoding="utf-8"))
        params, wires = signature(exported)
        assert len(params) == len(kinds) == 6 and len(exported["edges"]) == 5
        assert {key: kind for key, (kind, _) in params.items()} == kinds
        assert wires == Counter(
            (e["source"], e["sourceHandle"], e["target"], e["targetHandle"])
            for e in applied["edges"]
        )
        assert (
            next(p["mode"] for k, p in params.values() if k == "FlowRLRun") == "preview"
        )
        assert (
            next(p["base_weight"] for k, p in params.values() if k == "FlowRLReward")
            == 0
        )
        for source, handle, target, port in wires:
            if kinds[source] == "PythonScript":
                script_name = {"observation_fn": "observation", "formula": "reward"}[
                    port
                ]
                assert params[source][1]["code"] == program.with_name(
                    script_name + ".py"
                ).read_text(encoding="utf-8")
        await self.button("AI 编辑").click()
        await self.shot("00-applied-example")
        await self.button("撤销本次修改").click()
        restored = await self.synced(lambda v: v["revision"] > applied["revision"])
        same_graph(before, restored)
        await self.stop()
        await expect(self.nodes).to_have_count(0)
        await self.shot("00-restored-example")
        return age, {
            "nodes": len(kinds),
            "edges": len(applied["edges"]),
            "scripts": len(scripts),
        }

    async def review(self, *, freeze):
        before = await self.share()
        node = next(n for n in before["nodes"] if n["type"] == "RLSum")
        assert node["fields"]["b"] == 0.08
        op = [
            {"op": "multiply_field", "node_id": node["id"], "field": "b", "factor": 2}
        ]
        first = await self.propose(before, op)
        await self.button("拒绝").click()
        rejected = await self.synced(lambda v: v.get("status") == "rejected")
        same_graph(before, rejected)
        assert (
            rejected["revision"] == before["revision"]
            and rejected["last"]["plan_id"] == first
        )
        plan_id = await self.propose(before, op)
        await self.shot("12-pending")
        age = await self.restore_pending(before, plan_id) if freeze else None
        await self.button("确认应用").click()
        await expect(self.button("撤销本次修改")).to_be_enabled()
        applied = await self.synced(lambda v: v.get("status") == "applied")
        assert applied["last"]["plan_id"] == plan_id
        assert (
            next(n for n in applied["nodes"] if n["type"] == "RLSum")["fields"]["b"]
            == 0.16
        )
        await expect(self.tex).to_contain_text("0.16")
        await self.shot("14-applied")
        await self.button("撤销本次修改").click()
        restored = await self.synced(lambda v: v["revision"] > applied["revision"])
        same_graph(before, restored)
        await expect(self.tex).to_contain_text("0.08")
        await self.shot("15-restored")
        await self.stop()
        return age


async def run(args):
    if not __debug__:
        raise RuntimeError("This verification requires assertions enabled")
    if not (DIST / "index.html").is_file():
        raise FileNotFoundError("Build vendor/CodefyUI/frontend first")
    out = Path(tempfile.mkdtemp(prefix="flowrl-review-", dir=args.output))
    print("Evidence", out, flush=True)
    async with isolated_editor(out) as (url, session), async_playwright() as pw:
        browser = await pw.chromium.launch(
            executable_path=args.browser, args=["--disable-gpu"]
        )
        try:
            request = await pw.request.new_context()
            report = await verify_served(request, url)
            report.update(browser=browser.version, checks=[], training=False)
            for width, height in [(1366, 768), (1920, 1080)]:
                label = f"{width}x{height}"
                destination = out / label
                destination.mkdir()
                context = await browser.new_context(
                    viewport={"width": width, "height": height}, accept_downloads=True
                )
                page = await context.new_page()
                ui = Review(page, session, destination)
                try:
                    await page.goto(url)
                    await expect(page.locator("script[type=module]")).to_have_attribute(
                        "src", report["bundle"]
                    )
                    await expect(
                        ui.text("没有项目") if width == 1366 else ui.text("Review1366")
                    ).to_be_visible()
                    await ui.blank("Review" + str(width))
                    age = None
                    if width == 1366:
                        age, report["teaching_example"] = await ui.breakout()
                    await ui.actor()
                    await ui.subgraph()
                    await ui.formula()
                    weight_age = await ui.review(freeze=width == 1920)
                    if width == 1920:
                        age = weight_age
                    assert age is not None
                    assert not ui.errors, ui.errors
                    report["checks"].append(
                        {
                            "viewport": label,
                            "frozen_proposal": "teaching"
                            if width == 1366
                            else "weight",
                            "last_sync_age_s": age,
                        }
                    )
                except Exception:
                    await ui.shot("failure")
                    raise
                finally:
                    await context.close()
            assert (await verify_served(request, url))["dist_sha256"] == report[
                "dist_sha256"
            ]
            await request.dispose()
        finally:
            await browser.close()
    body = json.dumps(report, indent=2)
    (out / "review.json").write_text(body + "\n", encoding="utf-8")
    print(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--browser", help="Chromium executable, defaults to Playwright's browser"
    )
    parser.add_argument(
        "--output", type=Path, help="Parent directory for the new evidence folder"
    )
    asyncio.run(run(parser.parse_args()))
