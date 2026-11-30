import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import backend.chat_database as db_mod
from backend.inference import THINKING_SENTINEL
from backend.main import app


class TestChatAndProgressWebSockets(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._orig_db = db_mod.DB_PATH
        db_mod.DB_PATH = os.path.join(self._tmpdir.name, "ws_test.db")

    def tearDown(self):
        db_mod.DB_PATH = self._orig_db
        self._tmpdir.cleanup()

    def test_ws_chat_streaming_persistence_and_fk_validation(self):
        from backend import model_manager as mm_mod

        async def fake_stream(**kwargs):
            yield THINKING_SENTINEL
            yield "Hello "
            yield "from Hive!"

        with TestClient(app) as client:
            with patch.object(mm_mod.ChatModelManager, "is_loaded", new=True), \
                 patch.object(mm_mod.model_manager, "get_status", return_value={"loaded": True, "path": "test.gguf", "n_ctx": 4096}), \
                 patch.object(mm_mod.model_manager, "agenerate_stream", side_effect=fake_stream), \
                 patch.object(mm_mod.model_manager, "last_generation_stats", return_value={"ttft_ms": 12, "generation_tps": 42.0}):
                with client.websocket_connect("/ws/chat") as ws:
                    # Missing conversation ID validation should return error instead of FK crash
                    ws.send_json({"conversation_id": "non-existent-uuid", "message": "hi"})
                    err_frame = ws.receive_json()
                    self.assertEqual(err_frame["type"], "error")

                    # Valid new chat
                    ws.send_json({"conversation_id": None, "message": "Test prompt", "temperature": 0.6})
                    frames = []
                    while True:
                        frame = ws.receive_json()
                        frames.append(frame)
                        if frame["type"] in ("done", "error", "cancelled"):
                            break

                    types = [f["type"] for f in frames]
                    self.assertIn("conversation_created", types)
                    self.assertIn("status", types)
                    self.assertIn("token", types)
                    self.assertIn("done", types)
                    done_frame = next(f for f in frames if f["type"] == "done")
                    self.assertEqual(done_frame["full_content"], "Hello from Hive!")
                    self.assertEqual(done_frame["metrics"]["generation_tps"], 42.0)

                    conv_id = done_frame["conversation_id"]
                    conv_resp = client.get(f"/api/chat/conversations/{conv_id}")
                    self.assertEqual(conv_resp.status_code, 200)
                    msgs = conv_resp.json()["messages"]
                    self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])
                    self.assertEqual(msgs[1]["content"], "Hello from Hive!")

    def test_ws_progress_initial_push(self):
        with TestClient(app) as client:
            with client.websocket_connect("/ws/progress") as ws:
                data = ws.receive_json()
                self.assertIsInstance(data, dict)

    def test_static_frontend_es_modules_served(self):
        assets = [
            "/",
            "/styles.css",
            "/app.js",
            "/markdown.js",
            "/modules/state.js",
            "/modules/ui.js",
            "/modules/discover.js",
            "/modules/downloads.js",
            "/modules/chat/conversations.js",
            "/modules/chat/streaming.js",
            "/modules/chat/settings.js",
            "/modules/chat/hardware-panel.js",
        ]
        with TestClient(app) as client:
            for path in assets:
                resp = client.get(path)
                self.assertEqual(resp.status_code, 200, f"Failed serving {path}")
                if path.endswith(".js"):
                    ct = resp.headers.get("content-type", "")
                    self.assertIn("javascript", ct, f"Invalid JS MIME for {path}: {ct}")


if __name__ == "__main__":
    unittest.main()
