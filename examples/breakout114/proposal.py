"""Print a proposal for a shared blank canvas. Never execute either script or contact a server."""

import json
from pathlib import Path


def operations():
    def add(kind, ref, x, y, **params):
        return {
            "op": "add_node",
            "node_type": kind,
            "ref": ref,
            "position": {"x": x, "y": y},
            "params": params,
        }

    def function(ref, x, y):
        source = Path(__file__).with_name(ref + ".py").read_text(encoding="utf8")
        return add(
            "PythonScript",
            ref,
            x,
            y,
            code=source,
            input_ports=1,
            output_ports=1,
            input_types="TENSOR",
            output_types="ANY",
        )

    def link(src, out, dst, port):
        return {
            "op": "connect",
            "source": src,
            "source_handle": out,
            "target": dst,
            "target_handle": port,
        }

    return [
        add("Start", "start", 0, 0),
        add("FlowRLEnv", "env", 380, 0, env_id="ALE/Breakout-v5", num_envs=1),
        function("observation", 0, 400),
        function("reward", 0, 850),
        add(
            "FlowRLReward",
            "terms",
            380,
            850,
            base_weight=0,
            feature_weight=0,
            end_weight=0,
            custom_weight=1,
            reward_terms="[]",
        ),
        add("FlowRLRun", "run", 820, 260, mode="preview"),
        link("start", "trigger", "env", "__trigger"),
        link("env", "env", "run", "env"),
        link("observation", "out1", "run", "observation_fn"),
        link("reward", "out1", "terms", "formula"),
        link("terms", "reward_fn", "run", "reward_fn"),
    ]


if __name__ == "__main__":
    print(json.dumps(operations(), ensure_ascii=False, indent=2))
