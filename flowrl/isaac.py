"""Optional Isaac Lab adapter. One native vector environment owns one simulator."""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata as metadata
import importlib.util
import json
import math
import os
import platform
import re
import sys
import tempfile
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch


def _lab_api():
    try:
        from isaaclab.app import launch_simulation
        import isaaclab_tasks  # noqa: F401  registers installed tasks
        from isaaclab_tasks.utils import resolve_task_config
    except ImportError as exc:
        raise RuntimeError(
            f"Cannot load the Isaac Lab 3.1 launch/task API from {sys.executable}: {exc}. "
            "Use ISAAC_PYTHON with your Lab environment. See ISAAC.md."
        ) from exc
    return launch_simulation, resolve_task_config


def _lab_wrapper():
    try:
        from isaaclab_rl.torchrl import IsaacLabTorchRLWrapper
    except ImportError as exc:
        raise RuntimeError(
            f"Isaac Lab's native IsaacLabTorchRLWrapper is required: {exc}. "
            "Use the Lab torchrl extra. Older auto-reset bridges may discard final_obs."
        ) from exc
    if not hasattr(IsaacLabTorchRLWrapper, "_terminal_observations"):
        raise RuntimeError("Unverified Isaac Lab terminal API. Check the installed wrapper against ISAAC.md.")
    return IsaacLabTorchRLWrapper


def _action_limit(task, space):
    if not isinstance(space, gym.spaces.Box) or len(space.shape) != 1 or space.dtype.kind != "f":
        raise ValueError("This PPO path requires a continuous vector Box action.")
    override = os.environ.get("FLOWRL_ISAAC_CLIP")
    if override is None:
        if np.isfinite(space.low).all() and np.isfinite(space.high).all():
            return None  # keep the task's own bounds
        if task not in ("Isaac-Cartpole", "Isaac-Cartpole-Direct"):
            raise ValueError("Unbounded actions. Set FLOWRL_ISAAC_CLIP in the task's own action units.")
        override = "1"
    limit = float(override)
    if (not math.isfinite(limit) or limit <= 0 or
            not np.all(space.low <= -limit) or not np.all(space.high >= limit)):
        raise ValueError("FLOWRL_ISAAC_CLIP must define a positive, finite symmetric interval inside the action space.")
    return limit


def _check_last(extras, done, keys):
    """Lab 3.1 stores full-batch final_obs only on steps with resets."""
    mask = done.flatten()
    if not bool(mask.any()):
        return
    final = extras.get("final_obs")
    if final is None:
        raise RuntimeError("Isaac Lab auto-reset lost final_obs. Enable compute_final_obs in the task.")
    for name in ("_final_obs", "final_obs_mask"):
        if name in extras:
            valid = torch.as_tensor(extras[name], device=mask.device).flatten()
            if valid.dtype != torch.bool or valid.shape != mask.shape or not bool(valid[mask].all()):
                raise RuntimeError(f"Invalid Isaac Lab {name} for completed environments.")
    for key in keys:
        value = final
        for part in key.split("/"):
            value = value.get(part) if hasattr(value, "get") else None
        if not torch.is_tensor(value) or value.shape[:1] != mask.shape:
            raise RuntimeError(f"Expected full-batch tensor final_obs[{key!r}].")
        if not bool(torch.isfinite(value[mask.to(value.device)]).all()):
            raise RuntimeError(f"Non-finite Isaac Lab final_obs[{key!r}].")


def _offline_variant(task, stack):
    # Newton 1.9.0's local USD declares "cartPole" but defines "cartpole".
    # Reference that prim explicitly without editing or bundling upstream assets.
    asset = Path(importlib.util.find_spec("newton").origin).parent / "examples/assets/cartpole_single_pendulum.usda"
    if not asset.is_file():
        raise FileNotFoundError(f"Missing local Newton example asset: {asset}")
    if any(ch in str(asset) for ch in "@\r\n"):
        raise ValueError("The USD reference path cannot contain @ or line breaks.")
    layer = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "cartpole.usda"
    layer.write_text(
        '#usda 1.0\n(defaultPrim = "cartpole")\n'
        f'def Xform "cartpole" (prepend references = @{asset}@</cartpole>) {{}}\n',
        encoding="utf-8",
    )
    task.scene.robot.spawn.usd_path = str(layer)
    task.scene.ground = None
    print(f"Using local Newton Cartpole variant without a ground plane: {asset}", file=sys.stderr)
    return str(asset)


def _cuda_preflight(device):
    """Check both runtimes in the worker. GPU visibility in the UI is unrelated."""
    dev = torch.device(device)
    if dev.type == "cpu":
        return {}
    if dev.type != "cuda":
        raise ValueError("Isaac Lab requires cpu or cuda:N")
    if not torch.cuda.is_available():
        raise RuntimeError(f"Requested {device}, torch={torch.__version__}, CUDA unavailable in {sys.executable}. "
                           "Check the driver, CUDA_VISIBLE_DEVICES and tools/isaac_install_cuda.sh.")
    index = dev.index if dev.index is not None else 0
    if index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {index} is not visible in this Isaac Lab process.")
    torch.cuda.set_device(index)
    dev = torch.device(f"cuda:{index}")
    x = torch.ones(8, device=dev)
    if x.square().sum().item() != 8:
        raise RuntimeError("CUDA tensor computation failed.")
    import warp as wp
    try:
        wp.init()
        warp_device = wp.device_from_torch(dev)
        if not warp_device.is_cuda or warp_device.ordinal != index:
            raise RuntimeError("Wrong Warp device")
        scratch = wp.zeros(8, dtype=wp.float32, device=warp_device)
        wp.synchronize_device(warp_device)
        if not scratch.device.is_cuda:
            raise RuntimeError("Warp allocation was not on CUDA")
    except Exception as exc:
        raise RuntimeError(f"Warp cannot use {dev}. Check driver and Warp build. "
                           "The default PyPI Warp 1.20.1 wheel uses CUDA 13.4. See ISAAC.md.") from exc
    return {"torch_device": str(dev), "warp_device": str(warp_device),
            "gpu": torch.cuda.get_device_name(index)}


def _physics_devices(sim, wrapper, device):
    """A TorchRL wrapper can copy observations. Check the simulator separately."""
    manager = getattr(getattr(sim, "sim", None), "backend_manager", None)
    backend = getattr(manager, "backend", None)
    physics = sim.cfg.sim.physics
    solver = getattr(physics, "solver_cfg", None)
    native = getattr(backend, "solver", None)
    warp_dev = getattr(backend, "device", None)
    force_cpu = getattr(solver, "use_mujoco_cpu", None)
    requested = torch.device(device)
    if requested.type == "cuda" and requested.index is None:
        requested = torch.device("cuda:0")
    info = {"simulation_device": str(sim.device), "wrapper_device": str(wrapper.device),
            "newton_device": str(warp_dev) if warp_dev is not None else None,
            "use_mujoco_cpu": force_cpu, "physics": type(physics).__name__,
            "solver": type(solver).__name__, "backend_class": type(backend).__name__,
            "solver_class": type(native).__name__}
    for field in ("simulation_device", "wrapper_device"):
        observed = torch.device(info[field])
        if observed.type == "cuda" and observed.index is None:
            observed = torch.device(f"cuda:{torch.cuda.current_device()}")
        if observed != requested:
            raise RuntimeError(f"Isaac {field} mismatch: expected {requested}, observed {observed}")
    preset = os.environ.get("FLOWRL_ISAAC_PHYSICS", "")
    mjwarp = info["solver"] == "MJWarpSolverCfg"
    if preset.startswith("newton") and not any(c.__name__ == "NewtonBackend" for c in type(backend).__mro__):
        raise RuntimeError(f"Requested {preset}, expected Newton backend, observed {info['backend_class']}")
    if preset == "newton_mjwarp" and not mjwarp:
        raise RuntimeError(f"Requested MJWarp, observed {info['solver']}")
    if requested.type == "cuda":
        if force_cpu or (mjwarp and force_cpu is not False):
            raise RuntimeError(f"Requested CUDA physics, expected use_mujoco_cpu=False, observed {force_cpu!r}")
        if mjwarp or preset.startswith("newton") or "Newton" in info["physics"] or "Newton" in type(manager).__name__:
            if not getattr(warp_dev, "is_cuda", False) or warp_dev.ordinal != requested.index:
                raise RuntimeError(f"Newton device mismatch: expected {requested}, observed {warp_dev}")
        if mjwarp:
            # Config and wrapper device do not prove where the solver stores state.
            info["solver_use_mujoco_cpu"] = getattr(native, "use_mujoco_cpu", None)
            if info["solver_use_mujoco_cpu"] is not False:
                raise RuntimeError("MJWarp requires native solver.use_mujoco_cpu=False")
            data = getattr(native, "mjw_data", None)
            for key, owner, name in (("state_0", getattr(backend, "state_0", None), "joint_q"),
                                     ("mjw_data", data, "qpos")):
                actual = getattr(getattr(owner, name, None), "device", None)
                if actual != warp_dev:
                    raise RuntimeError(f"Newton {key}.{name} device mismatch: expected {warp_dev}, observed {actual}")
                info[key + "_device"] = str(actual)
    return info


def make_isaac(cfg):
    """Create a TorchRL EnvBase. The caller must close it, even after failures."""
    gpu = _cuda_preflight(cfg.device)
    launch, resolve = _lab_api()
    if cfg.env_id not in gym.registry:
        tasks = sorted(task for task in gym.registry if "Cartpole" in task)
        raise ValueError(f"Unknown registered task {cfg.env_id!r}. Installed Cartpole tasks: {tasks}")
    physics = os.environ.get("FLOWRL_ISAAC_PHYSICS", "")
    if physics and not re.fullmatch(r"[a-zA-Z0-9_]+", physics):
        raise ValueError("FLOWRL_ISAAC_PHYSICS must be a single task preset name.")
    # Never pass the editor's or FlowRL's command-line arguments to Hydra.
    task, _ = resolve(cfg.env_id, None, overrides=[f"physics={physics}"] if physics else [])
    if not hasattr(task, "compute_final_obs"):
        raise RuntimeError("This task has no compute_final_obs. A reset frame cannot replace a terminal observation.")
    task.compute_final_obs = True
    task.scene.num_envs = cfg.num_envs
    task.seed = cfg.seed
    keys = tuple(dict.fromkeys(k for k in (cfg.obs_key, cfg.critic_key, cfg.image_key) if k))

    with contextlib.ExitStack() as runtime:
        local_asset = None
        if os.environ.get("FLOWRL_ISAAC_LOCAL_CARTPOLE") == "1":
            if cfg.env_id != "Isaac-Cartpole":
                raise ValueError("The offline variant is specific to the manager-based Isaac-Cartpole.")
            local_asset = _offline_variant(task, runtime)
        runtime.enter_context(launch(task, {"device": str(cfg.device)}))
        base = _lab_wrapper()

        class FlowIsaacEnv(base):
            # Keep conversion and partial resets in the official wrapper.
            def _terminal_observations(self, obs, extras, done):
                _check_last(extras, done, keys)
                return super()._terminal_observations(obs, extras, done)

            def close(self, *, raise_if_closed=True):
                try:
                    super().close(raise_if_closed=raise_if_closed)
                finally:
                    if hasattr(self, "_flowrl_runtime"):
                        self._flowrl_runtime.close()

        raw = gym.make(cfg.env_id, cfg=task)
        env = None
        try:
            sim = raw.unwrapped
            if sim.num_envs != cfg.num_envs:
                raise RuntimeError(f"Requested {cfg.num_envs} environments, got {sim.num_envs}.")
            dt = float(sim.step_dt)
            if not math.isfinite(dt) or dt <= 0:
                raise RuntimeError(f"Invalid simulation control period {dt}.")
            clip = _action_limit(cfg.env_id, sim.single_action_space)
            env = FlowIsaacEnv(raw, device=str(cfg.device), clip_actions=clip)
            env.flowrl_physics = {**gpu, **_physics_devices(sim, env, cfg.device)}
            env.step_dt = dt
            env.local_asset = local_asset
            if cfg.capture_env_data:
                from .isaac_fields import scene_fields
                from .providers import register_provider

                runtime.callback(register_provider(
                    FlowIsaacEnv, lambda _, prefix, selected: scene_fields(sim.scene, prefix, selected)
                ))
            env._flowrl_runtime = runtime.pop_all()
            return env
        except BaseException:
            (env if env is not None else raw).close()
            raise


def _versions():
    info = dict(python=sys.version.split()[0], executable=sys.executable,
                libc=" ".join(platform.libc_ver()), cuda=torch.cuda.is_available(), torch_cuda=torch.version.cuda)
    for package in ("torch", "torchrl", "tensordict", "gymnasium", "isaaclab", "newton", "warp-lang"):
        try:
            info[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            info[package] = None
    return info


def check_cartpole(device="cpu", num_envs=2):
    """Force one timeout, then a whole batch, on a fresh disposable task only."""
    from .config import Config

    if num_envs < 2:
        raise ValueError("The partial reset check needs at least two environments.")
    cfg = Config(backend="isaac", env_id="Isaac-Cartpole", obs_key="policy", device=device, num_envs=num_envs)
    with contextlib.closing(make_isaac(cfg)) as env, torch.no_grad():
        state = env.reset()
        raw = env.unwrapped
        for count in (1, num_envs):
            raw.episode_length_buf[:count] = raw.max_episode_length - 1
            state["action"] = env.action_spec.zero()
            transition, state = env.step_and_maybe_reset(state)
            nxt = transition["next"]
            mask = torch.arange(num_envs, device=env.device) < count
            if not torch.equal(nxt["truncated"].flatten(), mask) or bool(nxt["terminated"].any()):
                raise RuntimeError("Unexpected Cartpole timeout/termination semantics.")
            if not torch.equal(nxt["done"].flatten(), mask) or not torch.isfinite(nxt["reward"]).all():
                raise RuntimeError("Invalid Cartpole done or reward.")
            torch.testing.assert_close(nxt["policy"][mask], raw.extras["final_obs"]["policy"][mask])
            torch.testing.assert_close(state["policy"], raw.obs_buf["policy"])
            torch.testing.assert_close(state["policy"][~mask], nxt["policy"][~mask])
            if torch.equal(state["policy"][mask], nxt["policy"][mask]):
                raise RuntimeError("The reset and terminal frames are indistinguishable.")
        physics = raw.cfg.sim.physics
        return {
            **_versions(), **env.flowrl_physics, "task": cfg.env_id, "device": str(env.device), "batch": list(env.batch_size),
            "asset": env.local_asset or str(raw.cfg.scene.robot.spawn.usd_path),
            "physics": type(physics).__name__, "solver": type(getattr(physics, "solver_cfg", None)).__name__,
            "wrapper": type(env).__bases__[0].__name__, "dt": env.step_dt, "obs": list(state["policy"].shape),
            "action": list(env.action_spec.shape), "low": env.action_spec.low[0].tolist(),
            "high": env.action_spec.high[0].tolist(), "partial_and_full_reset": "passed",
            "terminal": "extras.final_obs", "physics_gradients": False,
        }


def baseline(device, num_envs, output):
    """Use the Isaac Lab agent, loss, collector and optimizer for one iteration."""
    from .config import Config

    cfg = Config(backend="isaac", env_id="Isaac-Cartpole", obs_key="policy", device=device, num_envs=num_envs)
    cfg.validate()
    _, resolve = _lab_api()
    _, agent = resolve(cfg.env_id, "torchrl_cfg_entry_point", overrides=[])
    agent.device, agent.seed, agent.max_iterations = cfg.device, cfg.seed, 1
    root = Path(output).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(make_isaac(cfg)) as env:
        from isaaclab_rl.torchrl import train_ppo

        directory = tempfile.mkdtemp(prefix="isaac-native-", dir=root)
        actor = train_ppo(env, agent, directory)
        checkpoint = Path(directory) / "model_1.pt"
        if not checkpoint.is_file() or any(not torch.isfinite(p).all() for p in actor.parameters()):
            raise RuntimeError("Isaac Lab did not produce a valid one-iteration actor.")
        return {"official_ppo_checkpoint": str(checkpoint), "frames": num_envs * agent.num_steps_per_env}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("doctor", "probe", "baseline"))
    parser.add_argument("--device", default=os.environ.get("FLOWRL_ISAAC_DEVICE") or "cpu")
    parser.add_argument("--num-envs", type=int, default=2)
    parser.add_argument("--output", default="runs")
    args = parser.parse_args()
    if args.command == "doctor":
        print(json.dumps(_versions(), indent=2), flush=True)
        device_info = _cuda_preflight(args.device)
        if device_info:
            print(json.dumps(device_info, indent=2), flush=True)
        _lab_api()
        _lab_wrapper()
        print("Isaac Lab API imports passed. Run probe to test the simulator.")
    elif args.command == "baseline":
        print(json.dumps(baseline(args.device, args.num_envs, args.output), indent=2))
    else:
        print(json.dumps(check_cartpole(args.device, args.num_envs), indent=2))
