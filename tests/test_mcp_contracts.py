"""Contract discovery shares the native validators without requiring the training runtime."""

import subprocess
import sys
import unittest
from pathlib import Path

from flowrl_mcp import designer


class ContractCatalogTests(unittest.TestCase):
    def test_independent_static_install_and_both_catalogs(self):
        subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                "import sys; import flowrl.contracts; assert 'torch' not in sys.modules",
            ],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )
        tools = {}
        designer.register(None, None, lambda: lambda fn: tools.setdefault(fn.__name__, fn))
        result = tools["discover_nodes"](query="RLContract")
        for group in ("nodes", "canvas_nodes"):
            self.assertEqual([n["type"] for n in result[group]], ["RLContract"])
            self.assertEqual(result[group][0]["inputs"], ["x"])
        self.assertIn("required", result["canvas_nodes"][0]["constraints"]["gradient"]["choices"])

    def test_shared_field_validation(self):
        args = {
            "quantity": "angular_velocity",
            "shape": "[B,3]",
            "unit": "rad/s",
            "frame": "body",
            "gradient": "required",
            "provides": "imu",
            "requires": "tracking",
        }
        self.assertEqual(designer._params("RLContract", args, defaults=False), args)
        self.assertEqual(designer._params("RLContract", {}, defaults=True)["gradient"], "unknown")
        for invalid in [{"gradient": "fake"}, {"shape": "B,-1"}, {"unit": True}, {"x": "code"}]:
            with self.assertRaises(ValueError):
                designer._params("RLContract", invalid, defaults=False)
