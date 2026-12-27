"""Always-run guard tests and an explicitly requested real Isaac Lab simulation."""

import contextlib
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gymnasium as gym
import torch

from flowrl import Config, isaac


class IsaacGuards(unittest.TestCase):
    def setUp(self):
        for name in ("FLOWRL_ISAAC_CLIP", "FLOWRL_ISAAC_PHYSICS", "FLOWRL_ISAAC_LOCAL_CARTPOLE"):
            if name in os.environ:
                self.addCleanup(os.environ.__setitem__, name, os.environ.pop(name))

    def test_gpu_required_when_requested(self):
        self.assertEqual(isaac._cuda_preflight("cpu"), {})
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
                isaac._cuda_preflight("cuda:0")
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(torch.cuda, "device_count", return_value=1):
            with self.assertRaisesRegex(RuntimeError, "not visible"):
                isaac._cuda_preflight("cuda:1")

    def test_device_mismatch_is_not_hidden_by_wrapper(self):
        physics = type("NewtonCfg", (), {})()
        physics.solver_cfg = SimpleNamespace(use_mujoco_cpu=False)
        backend = SimpleNamespace(device=SimpleNamespace(is_cuda=False, ordinal=-1))
        manager = SimpleNamespace(backend=backend)
        sim = SimpleNamespace(device="cpu", sim=SimpleNamespace(backend_manager=manager),
                              cfg=SimpleNamespace(sim=SimpleNamespace(physics=physics)))
        wrapper = SimpleNamespace(device="cuda:0")
        with self.assertRaisesRegex(RuntimeError, "simulation_device"):
            isaac._physics_devices(sim, wrapper, "cuda:0")
        sim.device = "cuda:0"
        with self.assertRaisesRegex(RuntimeError, "Newton device"):
            isaac._physics_devices(sim, wrapper, "cuda:0")
        physics.solver_cfg.use_mujoco_cpu = True
        with self.assertRaisesRegex(RuntimeError, "use_mujoco_cpu"):
            isaac._physics_devices(sim, wrapper, "cuda:0")

    def test_mjwarp_requires_explicit_gpu_solver_and_live_arrays(self):
        device = SimpleNamespace(is_cuda=True, ordinal=0)
        array = SimpleNamespace(device=device)
        solver = type("MJWarpSolverCfg", (), {})()
        physics = type("NewtonCfg", (), {})()
        physics.solver_cfg = solver
        backend = type("NewtonBackend", (), {})()
        backend.device = device
        backend.state_0 = SimpleNamespace(joint_q=array)
        backend.solver = SimpleNamespace(mjw_data=SimpleNamespace(qpos=array), use_mujoco_cpu=False)
        manager = SimpleNamespace(backend=backend)
        sim = SimpleNamespace(device="cuda:0", sim=SimpleNamespace(backend_manager=manager),
                              cfg=SimpleNamespace(sim=SimpleNamespace(physics=physics)))

        def check():
            return isaac._physics_devices(sim, SimpleNamespace(device="cuda:0"), "cuda:0")

        with patch.dict(os.environ, FLOWRL_ISAAC_PHYSICS="newton_mjwarp"):
            with self.assertRaisesRegex(RuntimeError, "use_mujoco_cpu"):
                check()
            for flag in (None, True, 0):
                solver.use_mujoco_cpu = flag
                with self.subTest(flag=flag), self.assertRaisesRegex(RuntimeError, "use_mujoco_cpu"):
                    check()
            solver.use_mujoco_cpu = False
            self.assertIs(check()["use_mujoco_cpu"], False)
            for flag in (True, None):
                backend.solver.use_mujoco_cpu = flag
                with self.subTest(native=flag), self.assertRaisesRegex(RuntimeError, "use_mujoco_cpu"):
                    check()
            backend.solver.use_mujoco_cpu = False
            backend.device = SimpleNamespace(is_cuda=True, ordinal=1)
            with self.assertRaisesRegex(RuntimeError, "Newton device"):
                check()
            backend.device = device
            backend.solver.mjw_data.qpos = SimpleNamespace(device=SimpleNamespace(is_cuda=True, ordinal=1))
            with self.assertRaisesRegex(RuntimeError, "mjw_data"):
                check()
            backend.solver.mjw_data.qpos = array
            manager.backend = SimpleNamespace(device=device)
            with self.assertRaisesRegex(RuntimeError, "Newton backend"):
                check()
            manager.backend = backend
            physics.solver_cfg = SimpleNamespace()
            with self.assertRaisesRegex(RuntimeError, "MJWarp"):
                check()
        # A different, unrequested Newton solver has no use_mujoco_cpu field.
        self.assertIsNone(check()["use_mujoco_cpu"])

    def test_action_contract(self):
        unbounded = gym.spaces.Box(-float("inf"), float("inf"), shape=(1,))
        bounded = gym.spaces.Box(-1., 2., shape=(1,))
        self.assertIsNone(isaac._action_limit("Other", bounded))
        with self.assertRaises(ValueError):
            isaac._action_limit("Other", unbounded)
        self.assertEqual(isaac._action_limit("Isaac-Cartpole", unbounded), 1.)
        for val in ("nan", "inf", "0", "-1", "1.5"):
            with self.subTest(val=val), patch.dict(os.environ, FLOWRL_ISAAC_CLIP=val):
                with self.assertRaises(ValueError):
                    isaac._action_limit("Other", bounded)

    def test_only_completed_rows_require_a_valid_terminal(self):
        done = torch.tensor([[True], [False]])
        keys = ("policy/vector", "critic")
        data = torch.tensor([[0.5], [float("nan")]])
        final = {"policy": {"vector": data}, "critic": data}
        isaac._check_last({}, torch.zeros_like(done), keys)
        isaac._check_last({"final_obs": final, "_final_obs": done}, done, keys)
        for bad in ({}, {"final_obs": {}}, {"final_obs": final, "_final_obs": ~done},
                    {"final_obs": final, "final_obs_mask": torch.ones(3, dtype=torch.bool)},
                    {"final_obs": {**final, "critic": data[:1]}}):
            with self.assertRaisesRegex(RuntimeError, "final_obs"):
                isaac._check_last(bad, done, keys)
        with self.assertRaisesRegex(RuntimeError, "Non-finite"):
            isaac._check_last({"final_obs": final}, ~done, keys)

    def test_one_native_batch_and_cleanup_on_creation_error(self):
        cfg = Config(backend="isaac", env_id="Isaac-Cartpole", obs_key="policy", num_envs=3)
        task = SimpleNamespace(scene=SimpleNamespace(), compute_final_obs=False)
        log = []

        @contextlib.contextmanager
        def launch(config, args):
            self.assertEqual(args, {"device": "cpu"})
            self.assertEqual(config.scene.num_envs, 3)
            self.assertTrue(config.compute_final_obs)
            self.assertEqual(config.seed, cfg.seed)
            log.append("launch")
            try:
                yield
            finally:
                log.append("shutdown")

        raw = SimpleNamespace(
            unwrapped=SimpleNamespace(num_envs=3, step_dt=1 / 60, single_action_space=gym.spaces.Box(-1., 1., shape=(1,))),
            close=lambda: log.append("close"),
        )
        resolver = Mock(return_value=(task, None))
        with contextlib.ExitStack() as patchers:
            patchers.enter_context(patch.dict(gym.registry, {cfg.env_id: object()}))
            patchers.enter_context(patch.object(isaac, "_lab_api", return_value=(launch, resolver)))
            patchers.enter_context(patch.object(isaac, "_lab_wrapper", return_value=object))
            maker = patchers.enter_context(patch.object(gym, "make", return_value=raw))
            with self.assertRaises(TypeError):  # object() rejects wrapper arguments
                isaac.make_isaac(cfg)
            maker.assert_called_once_with(cfg.env_id, cfg=task)
            resolver.assert_called_once_with(cfg.env_id, None, overrides=[])
            self.assertEqual(log, ["launch", "close", "shutdown"])
            del task.compute_final_obs
            with self.assertRaisesRegex(RuntimeError, "compute_final_obs"):
                isaac.make_isaac(cfg)
            self.assertEqual(log, ["launch", "close", "shutdown"])


@unittest.skipUnless(os.getenv("FLOWRL_TEST_ISAAC") == "1", "opt in with FLOWRL_TEST_ISAAC=1 inside Isaac Lab")
class IsaacIntegration(unittest.TestCase):
    def test_cartpole_partial_and_full_reset(self):
        device = os.getenv("FLOWRL_TEST_DEVICE") or os.getenv("FLOWRL_ISAAC_DEVICE") or "cpu"
        result = isaac.check_cartpole(device=device)
        self.assertEqual(result["simulation_device"], result["wrapper_device"])
        if device.startswith("cuda"):
            self.assertTrue(result["newton_device"].startswith("cuda"))
            if result["solver"] == "MJWarpSolverCfg":
                self.assertIs(result["use_mujoco_cpu"], False)
                self.assertIs(result["solver_use_mujoco_cpu"], False)
        self.assertEqual(result["batch"], [2])
        self.assertEqual(result["partial_and_full_reset"], "passed")
        self.assertGreater(result["dt"], 0)
