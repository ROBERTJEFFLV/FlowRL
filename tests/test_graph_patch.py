"""Exercise graph edits on a real FlowRL graph in a throwaway directory."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from tools.graph_patch import backup, digest, main


class GraphPatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name, "实验.json")
        template = Path(__file__).resolve().parents[1] / "codefy/graphs/01_preview.json"
        self.raw = template.read_bytes()
        self.path.write_bytes(self.raw)
        self.old = digest(self.raw)
        self.edits = ["--set", "ppo", "steps", "256", "--set", "ppo", "model", '"gru"']
        self.edited = self.raw.replace(b'"steps": 128', b'"steps": 256', 1).replace(
            b'"model": "mlp"', b'"model": "gru"', 1)
        self.new = digest(self.edited)
        self.commit = [*self.edits, "--apply", "--expect", self.old]

    def call(self, *args, reject=False):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            if reject:
                with self.assertRaises(SystemExit) as exc:
                    main([str(self.path), *args])
                self.assertEqual(exc.exception.code, 2)
            else:
                main([str(self.path), *args])
        return output.getvalue()

    def test_preview_commit_undo(self):
        output = self.call(*self.edits)
        self.assertIn("ppo.steps: 128 -> 256", output)
        self.assertIn(f"current {self.old}", output)
        self.assertIn(f"proposed {self.new}", output)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assertEqual(self.path.read_bytes(), self.raw)
        self.call(*self.commit)
        self.assertEqual(self.path.read_bytes(), self.edited)
        saved = backup(self.path, self.old, self.new)
        self.assertEqual(saved.read_bytes(), self.raw)
        self.assertEqual(saved.stat().st_mode & 0o777, 0o600)
        self.call("--undo", self.old, "--expect", self.new)
        self.assertEqual(self.path.read_bytes(), self.edited)
        self.call("--undo", self.old, "--expect", self.new, "--apply")
        self.assertEqual(self.path.read_bytes(), self.raw)

    def test_stale_missing_revision_and_backup_conflict(self):
        self.call(*self.edits, "--apply", reject=True)
        self.call(*self.edits, "--apply", "--expect", self.new, reject=True)
        existing = backup(self.path, self.old, self.new)
        existing.write_bytes(b"different")
        self.call(*self.commit, reject=True)
        self.assertEqual(existing.read_bytes(), b"different")
        self.assertEqual(self.path.read_bytes(), self.raw)

    def test_tampered_backup(self):
        self.call(*self.commit)
        backup(self.path, self.old, self.new).write_bytes(b"tampered")
        self.call("--undo", self.old, "--expect", self.new, "--apply", reject=True)
        self.assertEqual(self.path.read_bytes(), self.edited)

    def test_bad_edits(self):
        for edit in (["--set", "ppo", key, value] for key, value in [
            ("steps", "true"), ("steps", "NaN"), ("steps", "1e500"),
            ("steps", "null"), ("steps", "{}"), ("steps", "[2]"),
            ("model", "gru"), ("missing", "0"), ("code", '"exit()"')]):
            with self.subTest(edit=edit):
                self.call(*edit, "--apply", "--expect", self.old, reject=True)
        self.call(*self.commit, *self.edits, reject=True)
        self.assertEqual(self.path.read_bytes(), self.raw)

    def test_native_nested_layers_and_undo(self):
        source = Path(__file__).resolve().parents[1] / "codefy/graphs/02_mujoco.json"
        raw = source.read_bytes()
        self.path.write_bytes(raw)
        edit = ["--set", "networks/actor/h1", "out_features", "32",
                "--set", "networks/actor/h2", "in_features", "32"]
        self.assertIn("networks/actor/h2.in_features: 64 -> 32", self.call(*edit))
        self.assertEqual(self.path.read_bytes(), raw)
        self.call(*edit, "--expect", digest(raw), "--apply")
        result = self.path.read_bytes()
        graph = json.loads(raw)
        actor = graph["subgraphs"][0]["nodes"][0]["data"]["params"]
        layers = json.loads(actor["layers"])
        layers["nodes"][1]["params"]["out_features"] = 32
        layers["nodes"][3]["params"]["in_features"] = 32
        actor["layers"] = json.dumps(layers, separators=(",", ":"))
        self.assertEqual(json.loads(result), graph)
        self.call("--undo", digest(raw), "--expect", digest(result), "--apply")
        self.assertEqual(self.path.read_bytes(), raw)

    def test_reject_shared_model_or_unsupported_layer_edits(self):
        source = Path(__file__).resolve().parents[1] / "codefy/graphs/02_mujoco.json"
        graph = json.loads(source.read_bytes())
        self.path.write_bytes(source.read_bytes())
        for layer, key, arg in (("h1", "in_features", "true"), ("h2", "out_features", "-1"),
                                ("a1", "in_features", "32"), ("h1", "code", '"text"'),
                                ("h1", "api_key", '"text"'), ("h2", "bias", "true")):
            self.call("--set", "networks/actor/" + layer, key, arg, reject=True)
        graph["nodes"].append({"id": "copy", "type": "subgraph:networks"})
        raw = json.dumps(graph).encode()
        self.path.write_bytes(raw)
        error = self.call("--set", "networks/actor/h1", "out_features", "32",
                          "--apply", "--expect", digest(raw), reject=True)
        self.assertIn("Shared", error)
        self.assertEqual(self.path.read_bytes(), raw)

    def test_validation_rejection_and_parallel_edit(self):
        validator = self.path.with_name("run_graph.py")
        validator.write_text("raise SystemExit(1)\n")
        args = [*self.commit, "--validate-with", str(validator)]
        self.call(*args, reject=True)
        self.assertEqual(self.path.read_bytes(), self.raw)
        validator.write_text(
            "import sys, hashlib, pathlib\n"
            "assert sys.argv[2] == '--validate-only'\n"
            f"assert hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest() == {self.new!r}\n"
            f"pathlib.Path({str(self.path)!r}).write_bytes(b'parallel edit')\n")
        self.assertIn("Stale revision", self.call(*args, reject=True))
        self.assertEqual(self.path.read_bytes(), b"parallel edit")
        self.assertFalse(backup(self.path, self.old, self.new).exists())


if __name__ == "__main__":
    unittest.main()
