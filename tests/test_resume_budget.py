"""The editor writes the run budget into RLSample as well as Config."""

import pytest

from flowrl import run
from flowrl.canvas import Graph
from test_canvas import simple
from test_tensor_training import settings


def test_resume_for_one_more_batch_preserves_schedule_and_rollout_contract(tmp_path):
    graph, *_ = simple()
    graph.sample.params.update(steps=6, updates=3)
    graph.end.node.params.update(every=2, start_at=2)
    first = run(settings(tmp_path, updates=3), graph=Graph(graph.root, graph.end))
    assert [row["optimizer_steps"] for row in first["history"]] == [0, 1, 0]

    graph.sample.params["updates"] = 1
    cfg = settings(tmp_path, updates=1, checkpoint=first["checkpoint"])
    fourth = run(cfg, graph=Graph(graph.root, graph.end))
    assert fourth["restored_update"] == 3
    assert [row["optimizer_steps"] for row in fourth["history"]] == [1]
    assert fourth["canvas"]["version"] == 2
    (sample,) = (item for item in fourth["canvas"]["plan"] if item["op"] == "RLSample")
    assert sample["params"]["updates"] == 1

    graph.sample.params["steps"] = 5
    with pytest.raises(ValueError, match=r"training\.rollout\.params\.steps"):
        run(cfg, graph=Graph(graph.root, graph.end))
    graph.sample.params["steps"] = 6
    graph.end.node.params["every"] = 3
    with pytest.raises(ValueError, match=r"training\.opt\.params\.every"):
        run(cfg, graph=Graph(graph.root, graph.end))
