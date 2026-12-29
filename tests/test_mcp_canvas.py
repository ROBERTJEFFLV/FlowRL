"""Verify the optional MCP reader without starting a server or touching a real session."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from flowrl_mcp.canvas import CanvasClient
from flowrl_mcp.graphs import MODULE_ROLES


class CanvasTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.token = Path(tmp.name) / "session.token"
        self.token.write_text("a" * 40)
        self.token.chmod(0o600)
        with patch.dict(os.environ, FLOWRL_CODEFY_DATA=tmp.name):
            self.client = CanvasClient(8000)
        self.connection = self.enterContext(patch("flowrl_mcp.canvas.http.client.HTTPConnection"))
        self.conn = self.connection.return_value
        self.response = self.conn.getresponse.return_value
        self.response.status = 200
        self.snapshot = {
            "canvas_id": "c" * 32,
            "revision": 1,
            "saved_revision": None,
            "unsaved": True,
            "nodes": [],
            "edges": [],
            "module_roles": list(MODULE_ROLES),
            "modules": [],
        }
        self.response.read.return_value = json.dumps(self.snapshot).encode()

    def test_fixed_local_target_and_session_rotation(self):
        for letter in ("a", "b"):
            self.token.write_text(letter * 40)
            self.assertEqual(self.client.inspect(), self.snapshot)
            self.connection.assert_called_with("127.0.0.1", 8000, timeout=4)
            self.conn.request.assert_called_with(
                "POST",
                "/api/flowrl/canvas/inspect",
                b"{}",
                {"Content-Type": "application/json", "X-CodefyUI-Token": letter * 40},
            )
        self.assertEqual(self.conn.close.call_count, 2)

    def test_port_and_private_session_required(self):
        for port in (False, -1, 0, 65536, "8000"):
            with self.assertRaises(ValueError):
                CanvasClient(port)
        self.token.chmod(0o644)
        with self.assertRaisesRegex(ValueError, "本机编辑器会话"):
            self.client.inspect()
        self.connection.assert_not_called()

    def test_errors_do_not_follow_redirects_or_leak_bodies(self):
        for code, body, message in (
            (302, b"PRIVATE", "拒绝"),
            (403, b"PRIVATE", "已失效"),
            (404, b'{"detail":"canvas_not_shared"}', "没有正在分享"),
            (404, b"PRIVATE", "缺少实时画布接口"),
            (200, b"x" * 1048577, "大小限制"),
            (
                200,
                json.dumps(dict(self.snapshot, lease="PRIVATE")).encode(),
                "格式不兼容",
            ),
            (200, b"PRIVATE", "格式不兼容"),
        ):
            with self.subTest(code=code):
                self.response.status = code
                self.response.read.return_value = body
                self.conn.reset_mock()
                with self.assertRaisesRegex(ValueError, message) as cm:
                    self.client.inspect()
                self.assertNotIn("PRIVATE", str(cm.exception))
                self.conn.request.assert_called_once()
                self.conn.close.assert_called_once()

    def test_offline_does_not_report_an_empty_graph(self):
        self.conn.request.side_effect = ConnectionRefusedError("PRIVATE")
        with self.assertRaisesRegex(ValueError, "连接失败") as cm:
            self.client.inspect()
        self.assertNotIn("PRIVATE", str(cm.exception))
        self.conn.close.assert_called_once()
