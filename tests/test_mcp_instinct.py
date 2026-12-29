"""Test MCP registration and study decisions using only synthetic job handles."""

import asyncio
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pytest

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError

from flowrl_instinct.runtime import Budget, configure_local
from flowrl_mcp import instinct
from flowrl_mcp.__main__ import build
from flowrl_mcp.graphs import inspect_graph
from flowrl_mcp.workspace import Workspace

PROPOSE = "propose_instinct_graph"
PLAN = "plan_instinct_study"
RUN = "run_instinct_study"
LIMIT = Budget(1, 8, 36)
CHANGE = {"kind": "ILAlgorithm", "params": {"lr": "0.0005"}}


class Jobs:
    """Records calls and returns fixed values. Never opens a model or process."""

    def __init__(self):
        self.calls = []
        self.jobs = []
        self.protocol = "demo_v1"
        self.metric = "eval_reward"
        self.preview_callback = None
        self.extreme = False

    def __call__(self, job_id):
        self.jobs.append(job_id)
        return self

    def validate(self, config, *, cancelled):
        return not cancelled()

    def record(self, mode, config):
        r = config["runtime"]
        self.calls.append((mode, r["seed"], config["algorithm"]["lr"], r["steps"]))
        return {
            "policy_device": "synthetic:0",
            "physics_device": "synthetic:0",
            "steps": r["steps"],
            "pre_reset": {"next/position": {"values": [0.0]}},
        }

    def preview(self, config, *, cancelled):
        if self.preview_callback:
            self.preview_callback()
        return self.record("preview", config)

    def train(self, config, *, cancelled):
        result = self.record("train", config)
        candidate = config["algorithm"]["lr"] == 0.0005
        seed = config["runtime"]["seed"]
        score = seed + (seed - 5 if candidate else 0)
        if self.extreme:
            score = 1e308 if candidate else -1e308
        result["metrics"] = {(self.metric if candidate else "eval_reward"): score}
        if not candidate or self.protocol:
            result["evaluation_protocol"] = self.protocol if candidate else "demo_v1"
        return result

    def cancel(self):
        pass

    def close(self):
        pass


class StudyTests(TestCase):
    def setUp(self):
        configure_local()
        self.addCleanup(configure_local)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.ws = Workspace(root)
        templates = shutil.copytree(instinct.TEMPLATES, root / "templates")
        self.source = templates / "V0.yaml"
        self.enterContext(patch.object(instinct, "TEMPLATES", templates))
        self.worker = Jobs()

    def server(self, *, enabled=True, train=True):
        self.api = build(self.ws, allow_instinct=enabled, allow_instinct_train=train)
        return {t.name: t for t in asyncio.run(self.api.list_tools())}

    def allow(self, budget=LIMIT):
        configure_local(
            self.worker, allow_simulation=True, allow_train=True, budget=budget
        )
        return self.server()

    def call(self, name, **kwargs):
        return asyncio.run(self.api.call_tool(name, kwargs))[1]

    def pair(self, overrides=None):
        a = self.call(PROPOSE, preset="V0")
        b = self.call(PROPOSE, preset="V0", overrides=overrides or [CHANGE])
        self.pair_data = (a, b)
        return {
            "baseline_id": a["candidate_id"],
            "candidate_id": b["candidate_id"],
            "axis": "algorithm.lr",
            "seeds": [3, 11],
            "metric": "eval_reward",
            "direction": "max",
            "budget": 36,
        }

    def test_registration_needs_both_switches_and_current_host_authorization(self):
        for sim, train, budget in (
            (False, True, LIMIT),
            (True, False, LIMIT),
            (True, True, None),
        ):
            configure_local(
                self.worker, allow_simulation=sim, allow_train=train, budget=budget
            )
            self.assertNotIn(RUN, self.server())
        self.allow()
        self.assertFalse({PROPOSE, PLAN, RUN} & self.server(enabled=False).keys())
        self.assertFalse(self.call("discover_nodes")["instinct_nodes"])
        self.assertNotIn(RUN, self.server(train=False))
        tools = self.server()
        self.assertTrue(
            all(tools[name].annotations.readOnlyHint for name in (PROPOSE, PLAN))
        )
        self.assertFalse(tools[RUN].annotations.readOnlyHint)
        self.assertTrue(self.call("list_assets")["instinct_run_enabled"])
        args = self.pair()
        study = self.call(PLAN, **args)
        configure_local()
        with self.assertRaises(ToolError):
            self.call(RUN, plan_id=study["plan_id"])
        self.assertFalse(self.call("list_assets")["instinct_run_enabled"])
        self.assertFalse(self.call(PLAN, **args)["run_enabled"])
        self.assertFalse(self.worker.jobs)

    def test_source_comments_never_become_editor_parameters(self):
        self.server()
        self.source.write_text(
            self.source.read_text() + "# unrelated fixture comment\n"
        )
        proposal = self.call(PROPOSE, preset="V0")
        self.assertNotIn("unrelated fixture comment", str(proposal))

    def test_default_static_proposals_report_risk_and_budget(self):
        self.assertNotIn(RUN, self.server())
        self.assertFalse(self.call("list_assets")["instinct_run_enabled"])
        self.assertEqual(
            self.call("discover_nodes", query="ILAlgorithm")["instinct_nodes"][0][
                "kind"
            ],
            "ILAlgorithm",
        )
        args = self.pair()
        study = self.call(PLAN, **args)
        self.assertFalse(study["run_enabled"] or study["executed"])
        self.assertEqual(study["transitions"], 36)
        self.assertEqual(study["seeds"], [3, 11])
        self.assertEqual(
            study["revisions"], [entry["revision"] for entry in self.pair_data]
        )
        for proposal in self.pair_data:
            self.assertEqual(proposal["flags"], ["external_recipe"])
            self.assertTrue(proposal["synthetic"])
            self.assertFalse(proposal["written"] or proposal["executed"])
            nodes = [
                item for item in proposal["operations"] if item["op"] == "add_node"
            ]
            self.assertEqual(nodes[-1]["node_type"], "InstinctRun")
            self.assertEqual(nodes[-1]["params"], {"mode": "plan"})
        doc = {
            "nodes": [
                {
                    "id": "exec",
                    "type": "InstinctRun",
                    "data": {"params": {"mode": "train"}},
                }
            ],
            "edges": [],
        }
        self.assertEqual(
            set(inspect_graph(doc)["flags"]), {"external_recipe", "external_execution"}
        )
        self.assertFalse(self.worker.jobs)

    def test_invalid_axes_metric_seeds_and_budgets(self):
        self.allow()
        pair = self.pair()
        for invalid in (
            {"seeds": [3, 3]},
            {"seeds": [True]},
            {"seeds": []},
            {"axis": "model.pool"},
            {"direction": "minimize"},
            {"metric": "loss"},
            {"budget": 35},
            {"candidate_id": pair["baseline_id"]},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ToolError):
                self.call(PLAN, **{**pair, **invalid})
        for overrides, axis in (
            ([CHANGE, {"kind": "ILLinear", "params": {"width": "80"}}], "algorithm.lr"),
            ([{"kind": "ILRuntime", "params": {"steps": "7"}}], "runtime.steps"),
        ):
            with self.assertRaises(ToolError):
                self.call(PLAN, **{**self.pair(overrides), "axis": axis})
        with self.assertRaises(ToolError):
            self.call(
                PROPOSE,
                preset="V0",
                overrides=[{"kind": "ILTask", "params": {"name": "V4"}}],
            )
        self.assertFalse(self.worker.jobs)

    def test_job_or_study_over_budget_refused_before_preview(self):
        for budget in (Budget(1, 7, 36), Budget(1, 8, 35)):
            self.allow(budget)
            with self.assertRaises(ToolError):
                p = self.call(PLAN, **self.pair())
                self.call(RUN, plan_id=p["plan_id"])
        self.assertFalse(self.worker.jobs)

    def test_pairing_direction_ranking_and_single_use(self):
        for direction, key in (("max", "candidate_id"), ("min", "baseline_id")):
            self.worker = Jobs()
            self.allow()
            args = {**self.pair(), "direction": direction}
            plan = self.call(PLAN, **args)
            result = self.call(RUN, plan_id=plan["plan_id"])
            self.assertTrue(result["ranked"] and result["synthetic"])
            self.assertEqual(result["candidate_minus_baseline"], 2.0)
            self.assertEqual(result["preferred"], args[key])
            self.assertEqual(result["protocol"], "demo_v1")
            self.assertEqual([r["seed"] for r in result["results"]], [3, 3, 11, 11])
            self.assertEqual(
                [r["job_id"] for r in result["results"]], self.worker.jobs[1::2]
            )
            with self.assertRaises(ToolError):
                self.call(RUN, plan_id=plan["plan_id"])
            self.assertEqual(
                self.worker.calls,
                [
                    (mode, seed, lr, steps)
                    for seed in (3, 11)
                    for lr in (0.0003, 0.0005)
                    for mode, steps in (("preview", 1), ("train", 8))
                ],
            )

    def test_incomplete_or_incomparable_evaluation_never_gets_ranked(self):
        self.allow()
        args = self.pair()
        for metric, protocol in (
            ("eval_other", "demo_v1"),
            ("eval_reward", None),
            ("eval_reward", "demo_v2"),
        ):
            self.worker.metric, self.worker.protocol = metric, protocol
            plan = self.call(PLAN, **args)
            result = self.call(RUN, plan_id=plan["plan_id"])
            self.assertFalse(result["ranked"])
            self.assertNotIn("preferred", result)
            self.assertNotIn("candidate_minus_baseline", result)
            with self.assertRaises(ToolError):
                self.call(RUN, plan_id=plan["plan_id"])

    def test_tie_and_overflow_do_not_suggest_a_preference(self):
        self.allow()
        args = {**self.pair(), "seeds": [5]}
        for extreme in (False, True):
            self.worker.extreme = extreme
            plan = self.call(PLAN, **args)
            result = self.call(RUN, plan_id=plan["plan_id"])
            self.assertEqual(result["ranked"], not extreme)
            self.assertIsNone(result.get("preferred"))

    def test_template_change_invalidates_candidates_and_pending_or_running_study(self):
        def change():
            self.source.write_bytes(self.source.read_bytes() + b"\n")

        self.allow()
        args = self.pair()
        plan = self.call(PLAN, **args)
        change()
        with self.assertRaises(ToolError):
            self.call(PLAN, **args)
        with self.assertRaises(ToolError):
            self.call(RUN, plan_id=plan["plan_id"])
        self.assertFalse(self.worker.jobs)
        self.worker.preview_callback = change
        plan = self.call(PLAN, **self.pair())
        with self.assertRaises(ToolError):
            self.call(RUN, plan_id=plan["plan_id"])
        self.assertEqual([item[0] for item in self.worker.calls], ["preview"])
