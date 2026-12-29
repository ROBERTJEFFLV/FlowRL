"""Validate experiment semantics and rebuild inputs without touching a simulator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import random

import numpy as np
import torch
from tensordict import TensorDict


def window_fields(raw):
    from adapters.window import WindowOptions

    saved = WindowOptions.model_validate_json(raw)
    fields = {
        key: getattr(saved, key)
        for key in (
            "width",
            "height",
            "gray",
            "divisor",
            "crop",
            "measure",
            "end_region",
            "end_threshold",
            "frames_per_action",
            "timing",
            "hold_ms",
            "fps",
        )
    }
    fields["actions"] = list(saved.actions.items())
    if saved.end_region and saved.end_max_delta < 1.0:
        fields["end_max_delta"] = saved.end_max_delta
    return fields


def fingerprint(tensor):
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


def artifact_id(initial, batch):
    def digest(path):
        with Path(path).open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    return dict(initial=digest(initial), batch=digest(batch))


def describe(learner, sim):
    cfg = learner.cfg
    settings = {
        k: getattr(cfg, k)
        for k in (
            "backend",
            "env_id",
            "obs_key",
            "critic_key",
            "image_key",
            "source",
            "max_steps",
            "dt",
        )
    }
    if cfg.backend == "window":
        settings.update(window_fields(cfg.window))
    if cfg.arcade:
        settings.update(ale_frameskip=cfg.ale_frameskip, ale_sticky=cfg.ale_sticky)
    # SerialEnv may contain several wrapped cameras. The runner passes the
    # transform explicitly, including when replaying without an environment.
    signature = getattr(sim, "observation_signature", None)
    if signature is None:
        camera = getattr(getattr(sim, "env", None), "__dict__", {}).get("flowrl_camera")
        signature = observation_signature(getattr(camera, "fn", None))
    if signature is not None:
        settings["observation_fn"] = signature

    def layout(x):
        return [list(x.shape[1:]), str(x.dtype)] if x is not None else None

    spec = dict(
        settings=settings,
        vector=layout(sim.obs),
        critic=layout(sim.critic),
        pixels=layout(sim.image),
        control_seconds=sim.dt,
        axes="CHW",
        uint8_divisor=255,
        discrete=learner.discrete,
        n=learner.n,
        fields={k: sim.source.info.get(k) for k in ("field", "unit", "source")},
        state=[
            (n.id, key, part.start, part.stop)
            for (n, key), part in learner.graph.states.items()
        ],
    )
    if not learner.discrete:
        spec.update(
            low=learner.kwargs["low"].tolist(),
            high=learner.kwargs["high"].tolist(),
            transform="tanh_affine",
        )
    return spec


def _function_id(value):
    code = getattr(value, "__code__", None)
    if code is None:
        return type(value).__name__

    # Keep plain functions compatible. Nested code repr embeds addresses.
    def body(c):
        constants = tuple(body(k) if isinstance(k, type(c)) else k for k in c.co_consts)
        return c.co_code + repr((constants, c.co_names)).encode()

    digest = hashlib.sha256(body(code))
    values = [
        value.__defaults__,
        value.__kwdefaults__,
        tuple(c.cell_contents for c in value.__closure__ or ()),
    ]
    globals_used = {
        name: value.__globals__[name]
        for name in code.co_names
        if name in value.__globals__
        and isinstance(
            value.__globals__[name],
            (str, float, int, list, tuple, dict, bool, np.ndarray, np.generic, torch.Tensor),
        )
    }
    if any(values) or globals_used:

        def encode(x):
            if torch.is_tensor(x):
                return (list(x.shape), str(x.dtype), fingerprint(x))
            if isinstance(x, (np.ndarray, np.generic)):
                return (list(x.shape), str(x.dtype), hashlib.sha256(x.tobytes()).hexdigest())
            return type(x).__module__ + "." + type(x).__qualname__

        digest.update(
            json.dumps([values, globals_used], sort_keys=True, default=encode).encode()
        )
    return digest.hexdigest()


def observation_signature(fn):
    """Bind the feature transform, not just its output width, to the samples."""
    if fn is None:
        return None
    version = getattr(fn, "flowrl_version", None)
    if version is not None and not (isinstance(version, str) and version.strip()):
        raise ValueError("observation_fn.flowrl_version 必须是非空版本字符串")
    if not callable(fn):
        raise ValueError("observation_fn 应为可调用的双帧变换")
    if version is None and (
        getattr(fn, "__code__", None) is None or getattr(fn, "__self__", None) is not None
    ):
        raise ValueError("请使用无状态 Python 函数，或为 observation_fn 设置 flowrl_version")
    return dict(
        transform=_function_id(fn),
        version=version,
        inputs=["current_rgb_uint8_hwc", "previous_rgb_uint8_hwc"],
        reset_previous="current",
    )


def semantics(learner, reward):
    graph = learner.graph
    online = {n.id for n in graph.online}
    policy, training = {}, {}
    # IDs identify calls. Cosmetic node data and transient machine state do not.
    for item in graph.plan:
        node = graph.nodes[item["id"]]
        report = dict(item)
        for key in ("fn", "cell"):
            if key in node.inputs and callable(node.inputs[key]):
                report[key] = _function_id(node.inputs[key])
        if node.id in learner.nets:
            report["architecture"] = str(learner.nets[node.id])
        training[node.id] = report
        if node.id in online:
            params = {
                k: v
                for k, v in node.params.items()
                if k not in ("freeze", "steps", "updates", "sequence", "bptt")
            }
            policy[node.id] = {**report, "params": params}
            if node in graph.online_weights_only:
                # RLCall supplies the online input. The owner's x may still
                # participate in a loss and belongs in the training signature.
                policy[node.id]["inputs"] = {}
    from .rewards import WeightedReward

    rule = (
        {k: v for k, v in vars(reward).items() if k != "formula"}
        | {"formula": _function_id(reward.formula)}
        if isinstance(reward, WeightedReward)
        else _function_id(reward)
    )
    if getattr(learner.cfg, "reward_context", False) and not isinstance(reward, WeightedReward):
        rule = {"formula": rule, "reward_context": True}
    return {
        "input": learner.spec,
        "policy": policy,
        "training": training,
        "reward": rule,
        "tracking": [
            learner.cfg.weight,
            learner.cfg.scale,
            learner.cfg.index,
            learner.cfg.reward_mode,
        ],
    }


def differences(old, new, path=""):
    if isinstance(old, dict) and isinstance(new, dict):
        for k in sorted(old.keys() | new.keys()):
            # Older reward signatures predate these optional declarations.
            # Missing is the original default, not an explicit null or change.
            default = None
            if path == "reward":
                default = {"reward_terms": [], "reward_context": False}.get(k)
            a, b = old.get(k, default), new.get(k, default)
            if (
                k == "params"
                and path.startswith("training.")
                and old.get("op") == new.get("op") == "RLSample"
                and isinstance(a, dict)
                and isinstance(b, dict)
            ):
                # Only the number of *additional* batches is a per-run budget.
                # Keep the original plans intact, including old checkpoints.
                a = {key: v for key, v in a.items() if key != "updates"}
                b = {key: v for key, v in b.items() if key != "updates"}
            yield from differences(a, b, f"{path}.{k}" if path else k)
    elif old != new:
        yield f"{path} 记录 {str(old)[:140]}，当前 {str(new)[:140]}"


def rng_state():
    algo, keys, pos, gauss, cached = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(algo, torch.from_numpy(keys.astype("int64")), pos, gauss, cached),
    )


def _check_finite(name, t):
    if (t.is_floating_point() or t.is_complex()) and not torch.isfinite(t).all():
        raise ValueError(f"checkpoint {name} 包含非有限值")


def compatible_weights(name, net, saved):
    expected = net.state_dict()
    if not isinstance(saved, dict) or expected.keys() != saved.keys():
        return False
    for k, t in saved.items():
        if not torch.is_tensor(t) or t.shape != expected[k].shape or t.dtype != expected[k].dtype:
            return False
        _check_finite(f"{name}.{k}", t)
    return True


def check_torch_rng(cpu, cuda, device):
    """Validate encodings with private generators, leaving the live RNGs untouched."""
    try:
        torch.Generator().set_state(cpu)
        if device.startswith("cuda") and cuda is not None:
            torch.Generator(device=device).set_state(cuda)
    except (RuntimeError, TypeError) as exc:
        raise ValueError("checkpoint RNG 状态无效") from exc


def check_optimizer(name, opt, saved, *, override_lr=False):
    """Check saved IDs against live parameters before loading any network."""
    if not isinstance(saved, dict) or not isinstance(saved.get("state"), dict):
        raise ValueError(f"{name} 优化器状态缺失")
    groups = opt.state_dict()["param_groups"]
    sources = saved.get("param_groups")
    if not isinstance(sources, list) or len(groups) != len(sources):
        raise ValueError(f"{name} 优化器参数组数量不匹配")
    params = {}
    for live, expected, source in zip(opt.param_groups, groups, sources):
        if not isinstance(source, dict):
            raise ValueError(f"{name} 优化器参数组格式无效")
        for key, value in expected.items():
            if key == "lr" and override_lr:
                continue
            if value != source.get(key):
                label = "参数数量或顺序" if key == "params" else key
                raise ValueError(f"{name} 优化器 {label} 不匹配")
        params.update(zip(expected["params"], live["params"]))
    for idx, state in saved["state"].items():
        if idx not in params or not isinstance(state, dict):
            raise ValueError(f"{name} 优化器参数 {idx} 无效")
        # Adam initializes lazily. An untouched parameter has no entry, but a
        # populated one needs both moments and an integral update count.
        if isinstance(opt, torch.optim.Adam):
            step = state.get("step")
            if torch.is_tensor(step) and step.ndim == 0:
                step = step.item()
            if type(step) not in (int, float) or step < 0 or not float(step).is_integer():
                raise ValueError(f"{name} 优化器步数无效")
            if not {"exp_avg", "exp_avg_sq"} <= state.keys():
                raise ValueError(f"{name} 优化器缺少 Adam 动量")
        p = params[idx]
        for key, t in state.items():
            if key == "step":
                continue
            if not torch.is_tensor(t) or t.shape != p.shape or t.dtype != p.dtype:
                raise ValueError(f"{name} 优化器 {key} 张量形状或类型不匹配")
            _check_finite(f"{name} 优化器 {idx}.{key}", t)
            if key == "exp_avg_sq" and (t < 0).any():
                raise ValueError(f"{name} 优化器二阶矩不能为负")


def restore(learner, path, train, comparison):
    ck = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or ck.get("format") != "canvas1":
        raise ValueError("无效 checkpoint，请选择显式图权重")
    mode = learner.graph.restore_mode
    transferring = mode in ("transfer", "transfer_preview") and not comparison
    metadata = ck.get("semantics")
    warnings = []
    if metadata is None:
        warnings = [
            "旧文件缺动作、观测和状态语义，只能核对模块身份与形状。请重新采集或显式迁移"
        ]
        if not transferring and (
            train
            or comparison
            or learner.cfg.backend == "window"
            or "observation_fn" in learner.spec["settings"]
        ):
            raise ValueError(warnings[0])
    diff = []
    if metadata is not None:
        if not isinstance(metadata, dict):
            raise ValueError("checkpoint 语义格式无效")
        fields = ("input",) if comparison else ("input", "policy")
        for key in learner.semantics if train and not comparison else fields:
            diff.extend(differences(metadata.get(key), learner.semantics[key], key))
    compatible = []
    if not isinstance(ck.get("modules"), dict):
        raise ValueError("checkpoint 缺少模块权重")
    for key, net in learner.nets.items():
        if compatible_weights(key, net, ck["modules"].get(key)):
            compatible.append(key)
        else:
            diff.append(f"模块 {key} 缺失或形状、类型不匹配")
    if set(ck["modules"]) - set(learner.nets):
        diff.append("checkpoint 中存在未连接的模块")
    learner.restoration = dict(
        mode="fixed"
        if comparison
        else mode
        if transferring
        else "resume"
        if train
        else "eval",
        differences=warnings + diff,
        compatible=compatible,
        reset=["environment", "memory"]
        + (["optimizer", "version", "replay", "rng"] if transferring else []),
    )
    if transferring and mode == "transfer_preview":
        return 0
    if transferring and not compatible:
        raise ValueError("没有身份及形状兼容的权重，请核对原工程")
    if diff and not transferring:
        raise ValueError(
            "checkpoint 语义不匹配，请还原设置或预览迁移。" + "；".join(diff[:8])
        )
    if not transferring and any(
        type(ck.get(k)) is not int or ck[k] < 0 for k in ("version", "update")
    ):
        raise ValueError("checkpoint 更新版本无效")
    continuing = train and not transferring
    if continuing:
        same = learner.schedule() == ck["schedule"]
        if not same and (
            not comparison or any(v["state"] for v in ck["optim"].values())
        ):
            raise ValueError("checkpoint 优化器参数组或调度不匹配")
        if same:
            if learner.optimizers.keys() != ck["optim"].keys():
                raise ValueError("checkpoint 优化器集合不匹配")
            for k, o in learner.optimizers.items():
                check_optimizer(k, o, ck["optim"][k])
        replay = ck["replay"]
        if replay is not None:
            if learner.buffer is None:
                raise ValueError("checkpoint 回放容量不匹配")
            # Decode once, before committing any weights or optimizer state.
            restored = learner._new_replay()
            learner.load_replay(replay, into=restored)
        if learner.cfg.device.startswith("cuda") and ck["cuda"] is None and not comparison:
            raise ValueError("checkpoint 缺少 CUDA RNG，不能精确续训")
        check_torch_rng(ck["rng"], ck["cuda"], learner.cfg.device)
        if "python" in ck:
            random.Random().setstate(ck["python"])
            algo, keys, *rest = ck["numpy"]
            numpy_state = (algo, keys.numpy().astype("uint32"), *rest)
            np.random.RandomState(0).set_state(numpy_state)
    for k in compatible:
        learner.nets[k].load_state_dict(ck["modules"][k])
    if transferring:
        return 0
    learner.version = ck["version"]
    if continuing:
        if same:
            for k, o in learner.optimizers.items():
                o.load_state_dict(ck["optim"][k])
        if replay is not None:
            learner.buffer = restored
        torch.set_rng_state(ck["rng"])
        if ck["cuda"] is not None and learner.cfg.device.startswith("cuda"):
            torch.cuda.set_rng_state(ck["cuda"], learner.cfg.device)
        if "python" in ck:
            random.setstate(ck["python"])
            np.random.set_state(numpy_state)
    return ck["update"]


def prepare_padding(data, graph, reward_fn=None):
    """Accept only nonempty valid prefixes, before any reward or policy call."""
    from .rewards import WeightedReward

    valid = None
    for key in ("valid", "mask", ("collector", "mask")):
        if key not in data.keys(True):
            continue
        mask = data[key]
        if mask.shape == (*data.batch_size, 1):
            mask = mask.squeeze(-1)
        if mask.dtype != torch.bool or mask.shape != data.batch_size:
            raise ValueError("padding 掩码必须为 [B,T] 或 [B,T,1] 的 bool")
        if valid is not None and not torch.equal(valid, mask):
            raise ValueError("padding 存在相互矛盾的有效位掩码")
        valid = mask
    if valid is None or valid.all():
        return data
    if not graph.fixed or graph.sample.params.get("padding") != "right":
        raise ValueError("padding 仅支持固定批，请设置 RLSample.padding=right")
    if not valid[:, 0].all() or ((~valid[:, :-1]) & valid[:, 1:]).any():
        raise ValueError("padding 每行必须从首步开始连续有效，仅允许右侧补齐")
    if reward_fn is not None and not (
        type(reward_fn) is WeightedReward and reward_fn.formula is None
    ):
        raise ValueError("padding 暂不支持自定义奖励公式")
    allowed = {
        "RLInput", "RLLayer", "RLJoin", "RLCrop", "RLDetach", "RLCall", "RLState",
        "RLGRU", "RLLSTM", "RLDelay", "RLSample", "RLClip", "RLSum", "RLParameters",
        "RLOptimize",
    }
    for node in graph.nodes.values():
        if node.kind == "RLMath" and node in graph.online and node.params["op"] == "normalize":
            continue  # Online normalization uses the feature dimension only.
        if (node.kind not in allowed or "cell" in node.inputs
                or node.params.get("train_on_update")):
            raise ValueError(f"padding 仅支持内置 PPO，不能使用 {node.id} ({node.kind})")
        if node.kind in ("RLSum", "RLOptimize"):
            terms = node.inputs.values() if node.kind == "RLSum" else [node.inputs["loss"]]
            if any(ref.node.kind not in ("RLClip", "RLSum") for ref in terms):
                raise ValueError("padding 仅允许 RLClip 损失与 RLSum 加权")
    clean = data.masked_fill(~valid, 0)
    clean["_flowrl_valid"] = valid
    # Zero may be outside a bounded action space. Reuse an in-domain action.
    action = clean["action"]
    action[~valid] = action[:, :1].expand_as(action)[~valid]
    return clean


def _reward_paths(data, requested, context_fields, *, allow_context):
    """Resolve only authorized dynamic paths in the original [B,T,...] data.

    TensorDict permits both literal slash keys and hierarchical tuples. Refuse
    aliases rather than choosing whichever happens to be encountered first.
    """
    from .env_data import _NUMERIC
    from .reward_terms import DYNAMIC_PREFIXES, _source

    wanted = set(requested)
    if allow_context:
        if not isinstance(context_fields, list) or len(context_fields) > 256:
            raise ValueError("固定批缺少 reward_context_fields，请启用脚本上下文后重新采集")
        for name in context_fields:
            _source(name)
            if name.split("/", 1)[0] not in DYNAMIC_PREFIXES:
                raise ValueError("脚本上下文只能包含公开的动态字段，请重新采集")
        if len(set(context_fields)) != len(context_fields):
            raise ValueError("固定批脚本上下文字段重复，请重新采集")
        wanted.update(context_fields)
    if not wanted:
        return {}
    result = {}
    for key in data.keys(include_nested=True, leaves_only=True):
        path = "/".join(key) if isinstance(key, tuple) else key
        if not path.startswith("reward_sources/"):
            continue
        name = path.removeprefix("reward_sources/")
        if name not in wanted:
            continue
        if name in result:
            raise ValueError(f"固定批字段 {name} 存在重复路径，请重新采集")
        value = data[key]
        if (
            not torch.is_tensor(value)
            or value.layout != torch.strided
            or value.dtype not in _NUMERIC
            or value.ndim not in (2, 3)
            or value.shape[:2] != data.batch_size
            or not value.numel()
        ):
            raise ValueError(f"固定批字段 {name} 的类型或批量不匹配，请重新采集")
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"固定批字段 {name} 包含非有限值，请重新采集")
        result[name] = key
    missing = wanted - result.keys()
    if missing:
        raise ValueError(f"固定批缺少奖励字段 {min(missing)}，请启用相应来源并用 audit=full 重新采集")
    return {name: result[name] for name in sorted(result)}


@torch.no_grad()
def offline_inputs(cfg, graph, reward_fn, observation_id=None):
    """Reconstruct only the recorded tensor dimensions and action bounds."""
    from torchrl.data import Bounded, Categorical

    from .rewards import requested_sources, resolve_reward
    from .rollout import scores

    cfg, reward_fn = resolve_reward(cfg, reward_fn)
    path = Path(graph.fixed).expanduser()
    fixed = torch.load(path, map_location=cfg.device, weights_only=True)
    if "spec" not in fixed:
        raise ValueError(
            "旧批缺少动作边界、时间或原始输入规格，请用 audit=full 重新采集"
        )
    if fixed["shape"] != [cfg.num_envs, cfg.steps]:
        raise ValueError("固定批环境数或步数不匹配，请还原 RLSample.steps")
    try:
        data = TensorDict(fixed["data"], batch_size=fixed["shape"], device=cfg.device)
    except (TypeError, ValueError, RuntimeError):
        raise ValueError("固定批张量类型或批量与记录的环境数、步数不符，请重新采集") from None
    if "_flowrl_valid" in data:
        raise ValueError("固定批不得包含内部字段 _flowrl_valid")
    data = prepare_padding(data, graph, reward_fn)
    paths = _reward_paths(
        data,
        requested_sources(cfg),
        fixed.get("reward_context_fields"),
        allow_context=cfg.reward_context,
    )
    schema = fixed["spec"]
    if schema["settings"].get("observation_fn") != observation_id:
        raise ValueError("固定批 observation_fn 不匹配，请恢复采集时的预处理或重新采集")
    if not {"observation", "action", "env_reward", "goal", "next"} <= set(data.keys()):
        raise ValueError("缺少原始奖励信号，请重新采集")
    if not 0 <= cfg.index < data["observation"].size(-1):
        raise IndexError(f"固定批跟踪 index {cfg.index} 超出观测范围")
    if schema["discrete"]:
        spec = Categorical(schema["n"], device=cfg.device)
    else:
        spec = Bounded(
            torch.tensor(schema["low"]), torch.tensor(schema["high"]), device=cfg.device
        )
    first = data[:, 0]
    source = SimpleNamespace(info=schema["fields"])
    obs, critic = first["observation"], first["critic_features"]
    image = first.get("pixels", None)
    sim = SimpleNamespace(
        action_spec=spec,
        actor_dim=obs.size(-1),
        critic_dim=critic.size(-1),
        obs=obs,
        critic=critic,
        image=image,
        channels=image.size(1) if image is not None else 0,
        goal=first["goal"],
        source=source,
        dt=schema["control_seconds"],
        reward_fn=reward_fn,
        observation_signature=observation_id,
        realtime=False,
        transitions=[],
    )

    # A custom reward can reduce across environments. It must see exactly
    # [B,...] at each t, in the same order and no_grad context as collect().
    def rescore(row):
        terms = {}
        images = (
            dict(pixels=row["pixels"], next_pixels=row["next", "pixels"])
            if image is not None
            else {}
        )
        _, tracking, reward = scores(
            cfg,
            row["observation"],
            row["action"],
            row["next", "observation"],
            row["goal"],
            row["env_reward"],
            reward_fn,
            terms=terms,
            env_fields={name: row[key] for name, key in paths.items()},
            terminated=row["next", "terminated"],
            truncated=row["next", "truncated"],
            **images,
        )
        return tracking, reward, terms

    tracks, rewards, parts = zip(*(rescore(row) for row in data.unbind(1)), strict=True)
    tracking, reward = torch.stack(tracks, 1), torch.stack(rewards, 1)
    terms = {key: torch.stack([p[key] for p in parts], 1) for key in parts[0]}
    if not torch.isfinite(reward).all():
        raise ValueError("重算奖励非有限，请检查奖励分项")
    data["actual"] = data["next", "observation"][..., cfg.index : cfg.index + 1]
    data["next", "reward"] = reward.reshape(*data.batch_size, 1)
    data["tracking"] = tracking.reshape(*data.batch_size, 1)
    if "reward_terms" in data:
        del data["reward_terms"]
    if terms:
        data["reward_terms"] = TensorDict(
            {k: v.reshape(*data.batch_size, -1) for k, v in terms.items()}, data.batch_size
        )
    data["return_so_far"] = torch.stack(list(_returns(data)), 1)
    return sim, data


def _returns(data):
    total = torch.zeros_like(data["goal"][:, 0])
    for i in range(data.size(1)):
        total = total + data["next", "reward"][:, i]
        yield total
        total = total.masked_fill(data["next", "done"][:, i], 0.0)
