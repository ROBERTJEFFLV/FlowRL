"""Independent, revision-bound synthetic candidates. Never enter ordinary Studies."""

import math
import secrets
from copy import deepcopy
from statistics import fmean
from threading import Lock
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from flowrl_instinct import runtime
from flowrl_instinct.recipe import (
    compile_recipe,
    dump_yaml,
    extend_recipe,
    load_yaml,
    seed_recipe,
)
from tools.graph_patch import digest
from .runtime import ROOT
from .workspace import _read

TEMPLATES = ROOT / "examples/instinct"
Token = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]


class Override(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: str
    params: dict[str, str]


def _source(preset):
    return _read(TEMPLATES / (preset + ".yaml"), 32768)


def _leaves(value, path=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, f"{path}.{key}" if path else key)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from _leaves(item, f"{path}.{i}")
    else:
        yield path, value


def _remember(cache, value):
    if len(cache) >= 32:
        del cache[next(iter(cache))]
    token = secrets.token_hex(16)
    cache[token] = deepcopy(value)
    return token


def _operations(preset, text, overrides):
    nodes = [
        ("Start", {}),
        ("ILRecipe", {"preset": preset, "yaml_text": text}),
        *((item.kind, item.params) for item in overrides),
        ("InstinctRun", {"mode": "plan"}),
    ]
    operations = []
    for index, (kind, params) in enumerate(nodes):
        ref = f"i{index}"
        operations.append(dict(op="add_node", ref=ref, node_type=kind, params=params))
        if index:
            operations.append(
                dict(
                    op="connect",
                    source=f"i{index - 1}",
                    source_handle="trigger" if index == 1 else "recipe",
                    target=ref,
                    target_handle="__trigger" if index == 1 else "recipe",
                )
            )
    return operations


def register(tool, permit):
    candidates, studies = {}, {}
    lock = Lock()

    def resolve(token):
        item = candidates.get(token)
        if not item or digest(_source(item["preset"])) != item["source_revision"]:
            raise ValueError("候选不存在或来源已变化，请重新生成。")
        if compile_recipe(item["recipe"]) != item["plan"]:
            raise ValueError("编译结果已变化，请重新生成。")
        return item

    @tool()
    def propose_instinct_graph(
        preset: Literal["V0", "V4", "V7"],
        overrides: Annotated[list[Override], Field(max_length=32)] | None = None,
    ) -> dict[str, Any]:
        """Compile a synthetic ILRecipe chain into plan-only operations. Supply ordered {kind,params} overrides.
        Values are editor strings. Use discover_nodes for instinct_nodes. No native validation, file write or training.
        """
        raw = _source(preset)
        text = raw.decode()
        recipe = seed_recipe(preset, text)
        for override in overrides or []:
            if override.kind == "ILTask" and override.params.get(
                "name", "inherit"
            ) not in ("inherit", preset):
                raise ValueError("切换任务时请直接选择对应预设。")
            recipe = extend_recipe(recipe, override.kind, override.params)
        plan = compile_recipe(recipe)
        item = dict(
            recipe=recipe, preset=preset, plan=plan, source_revision=digest(raw)
        )
        with lock:
            token = _remember(candidates, item)
        return dict(
            candidate_id=token,
            revision=plan["revision"],
            source_revision=item["source_revision"],
            config=plan["config"],
            contract=plan["contract"],
            synthetic=True,
            operations=_operations(preset, dump_yaml(load_yaml(text)), overrides or []),
            flags=["external_recipe"],
            executed=False,
            written=False,
        )

    @tool()
    def plan_instinct_study(
        baseline_id: Token,
        candidate_id: Token,
        axis: Annotated[str, Field(max_length=80)],
        seeds: Annotated[
            list[Annotated[StrictInt, Field(ge=0, le=2147483647)]],
            Field(min_length=1, max_length=16),
        ],
        metric: Annotated[str, Field(pattern="^eval_[A-Za-z][A-Za-z0-9_]{0,47}$")],
        direction: Literal["min", "max"],
        budget: Annotated[StrictInt, Field(ge=1, le=100000000)],
    ) -> dict[str, Any]:
        """Plan a paired study on one changed field, e.g. algorithm.lr or layers.0.width.
        Supply unique shared seeds, one eval_ metric, min/max direction and total transition budget
        including one preview per job. IDs and revisions are pinned in memory. Does not execute.
        """
        with lock:
            a, b = resolve(baseline_id), resolve(candidate_id)
            x, y = [dict(_leaves(i["plan"]["config"])) for i in (a, b)]
            if (
                x.keys() != y.keys()
                or {k for k in x if x[k] != y[k]} != {axis}
                or axis.startswith(("runtime.", "task."))
            ):
                raise ValueError("必须只有一个非任务、非运行预算的消融轴。")
            if len(seeds) != len(set(seeds)):
                raise ValueError("共同种子不能重复。")
            run = a["plan"]["config"]["runtime"]
            needed = 2 * len(seeds) * run["num_envs"] * (run["steps"] + 1)
            if needed > budget:
                raise ValueError("预算不足，须包括每次独立预览。")
            study = dict(
                baseline_id=baseline_id,
                candidate_id=candidate_id,
                axis=axis,
                before=x[axis],
                after=y[axis],
                revisions=[i["plan"]["revision"] for i in (a, b)],
                sources=[i["source_revision"] for i in (a, b)],
                seeds=seeds,
                metric=metric,
                direction=direction,
                budget=budget,
                transitions=needed,
                run_enabled=permit is not None and runtime.study_permit() is permit,
                synthetic=True,
                executed=False,
            )
            return dict(plan_id=_remember(studies, study), **study)

    if permit is not None:

        @tool(write=True)
        def run_instinct_study(plan_id: Token) -> dict[str, Any]:
            """Consume an explicitly authorized paired plan once. Recheck sources and host permissions.
            Preview each job before training. Missing metrics or different evaluation protocols disable ranking.
            """
            with lock:
                study = studies.pop(plan_id, None)
                if not study or runtime.study_permit() is not permit:
                    raise ValueError("方案或授权已失效。")
                ids = [study["baseline_id"], study["candidate_id"]]
                items = [resolve(key) for key in ids]
                if study["revisions"] != [i["plan"]["revision"] for i in items]:
                    raise ValueError("候选版本冲突。")
                if study["transitions"] > permit.budget.max_transitions:
                    raise ValueError("研究超过本机总采样预算。")
                results = []
                protocol = None
                for seed in study["seeds"]:
                    for key in ids:
                        config = deepcopy(resolve(key)["plan"]["config"])
                        config["runtime"]["seed"] = seed
                        plan = compile_recipe(seed_recipe(yaml_text=dump_yaml(config)))
                        if not permit.budget.permits(
                            config["runtime"]["num_envs"], config["runtime"]["steps"]
                        ):
                            raise ValueError("作业超过本机预算。")
                        # A failed or stale study must not authorize another job,
                        # even if an unrelated caller submits the same revision.
                        scope = object()
                        runtime.run_plan(plan, "preview", permit=permit, scope=scope)
                        resolve(key)
                        row = runtime.run_plan(
                            plan, "train", permit=permit, scope=scope
                        )
                        metric = row["metrics"].get(study["metric"])
                        observed = row.get("evaluation_protocol")
                        if (
                            metric is None
                            or not observed
                            or (protocol and observed != protocol)
                        ):
                            return dict(
                                ranked=False,
                                reason="缺少指标或评估协议不可比。",
                                synthetic=True,
                            )
                        protocol = observed
                        results.append(
                            dict(
                                seed=seed,
                                candidate_id=key,
                                value=metric,
                                job_id=row["job_id"],
                            )
                        )
                for key in ids:
                    resolve(key)
                try:
                    delta = fmean(
                        float(b["value"]) - float(a["value"])
                        for a, b in zip(results[::2], results[1::2])
                    )
                except (OverflowError, ValueError):
                    delta = math.nan
                if not math.isfinite(delta):
                    return dict(
                        ranked=False,
                        reason="指标差值非有限，无法排名。",
                        synthetic=True,
                    )
                score = delta if study["direction"] == "max" else -delta
                return dict(
                    ranked=True,
                    metric=study["metric"],
                    protocol=protocol,
                    results=results,
                    candidate_minus_baseline=delta,
                    preferred=None if score == 0 else ids[int(score > 0)],
                    synthetic=True,
                )
