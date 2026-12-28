import importlib.util
import unittest

from flowrl_mcp.studies import _analyze
from tools.offline_rliable import _matrix, analyze


def task(index, candidate):
    variants = []
    for i, (label, values) in enumerate((("base", [0, 0, 0]), ("new", candidate))):
        reps = [
            {
                "seed": seed,
                "current": {
                    "status": "succeeded",
                    "objective_value": v,
                    "run_id": f"{index}-{label}-{seed}",
                },
            }
            for seed, v in enumerate(values)
        ]
        variants.append(
            {
                "index": i,
                "label": label,
                "repetitions": reps[::-1] if i else reps,
                "eligible": True,
                "rank": 1,
            }
        )
    return _analyze(
        {
            "status": "succeeded",
            "seed": 0,
            "repetitions": 3,
            "study_id": str(index) * 32,
            "objective": {"metric": "eval_reward", "direction": "maximize"},
            "variants": variants,
        }
    )


class RliableTests(unittest.TestCase):
    def setUp(self):
        self.studies = [task(1, [1, 0, -1]), task(2, [2000, 1000, -1000])]

    def test_direction_and_matching(self):
        self.assertEqual(_matrix(self.studies, "new")[2], [[1, 0.5, 0], [1, 1, 0]])
        for study in self.studies:
            study["objective"]["direction"] = "minimize"
        self.assertEqual(_matrix(self.studies, "new")[2], [[0, 0.5, 1], [0, 0, 1]])

    def test_inconsistent_studies(self):
        for mutate in (
            lambda s: s["objective"].update(direction="minimize"),
            lambda s: s.update(seed=1),
            lambda s: s.update(study_id="1" * 32),
            lambda s: s["variants"][0].update(label="different"),
            lambda s: s["variants"][1].update(eligible=False),
            lambda s: s["variants"][1]["observations"][0].update(seed=1),
            lambda s: s["variants"][1]["observations"][0].update(run_id="1-new-2"),
            lambda s: s["variants"][1]["observations"][0].update(value=float("nan")),
        ):
            import copy

            rows = copy.deepcopy(self.studies)
            mutate(rows[1])
            with self.assertRaises(ValueError):
                _matrix(rows, "new")

    @unittest.skipUnless(
        importlib.util.find_spec("rliable"), "Optional rliable unavailable"
    )
    def test_real_stratified_bootstrap_and_reproducibility(self):
        import numpy as np

        state = np.random.get_state()
        result = analyze(self.studies, "new")
        self.assertEqual(result, analyze(self.studies, "new"))
        np.testing.assert_array_equal(np.random.get_state()[1], state[1])
        self.assertAlmostEqual(result["paired_win_score"], 3.5 / 6)
        lo, hi = result["ci95"]
        self.assertLess(lo, result["paired_win_score"])
        self.assertGreater(hi, result["paired_win_score"])
