"""Tests for async SQLite persistence, chat/progress WebSockets, and static ES module serving."""

import asyncio
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import backend.chat_database as db_mod
from backend.inference import THINKING_SENTINEL
from backend.main import app
from tests.helpers import IsolatedAsyncDBTestCase, IsolatedDBTestCase


class TestChatDatabase(IsolatedAsyncDBTestCase):
    async def test_crud_and_search(self):
        c1 = await db_mod.create_conversation("Alpha")
        await db_mod.add_message(c1["id"], "user", "hello quantum world")
        await db_mod.add_message(c1["id"], "assistant", "hi there")

        msgs = await db_mod.get_messages(c1["id"])
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])

        found = await db_mod.search_conversations("quantum")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["id"], c1["id"])

        self.assertFalse(await db_mod.update_conversation_title("missing-id", "Nope"))
        self.assertTrue(await db_mod.delete_conversation(c1["id"]))
        self.assertFalse(await db_mod.delete_conversation(c1["id"]))

    async def test_concurrent_db_add_message_is_atomic(self):
        conv = await db_mod.create_conversation("Concurrent")
        await asyncio.gather(
            *(db_mod.add_message(conv["id"], "user", f"msg {i}") for i in range(15))
        )
        msgs = await db_mod.get_messages(conv["id"])
        self.assertEqual(len(msgs), 15)


class TestWebSocketsAndStatic(IsolatedDBTestCase):
    def test_ws_chat_streaming_persistence_and_fk_validation(self):
        from backend import model_manager as mm_mod

        async def fake_stream(**kwargs):
            del kwargs
            yield THINKING_SENTINEL
            yield "Hello "
            yield "from Hive!"

        with TestClient(app) as client:
            with patch.object(mm_mod.ChatModelManager, "is_loaded", new=True), \
                 patch.object(mm_mod.model_manager, "get_status", return_value={"loaded": True, "path": "test.gguf", "n_ctx": 4096}), \
                 patch.object(mm_mod.model_manager, "agenerate_stream", side_effect=fake_stream), \
                 patch.object(mm_mod.model_manager, "last_generation_stats", return_value={"ttft_ms": 12, "generation_tps": 42.0}):
                with client.websocket_connect("/ws/chat") as ws:
                    ws.send_json({"conversation_id": "non-existent-uuid", "message": "hi"})
                    err_frame = ws.receive_json()
                    self.assertEqual(err_frame["type"], "error")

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

    def test_ws_cancel_emits_single_terminal_frame_and_preserves_custom_title(self):
        from backend import model_manager as mm_mod

        async def slow_tokens(**kwargs):
            del kwargs
            yield THINKING_SENTINEL
            yield "Part1 "
            await asyncio.sleep(2.0)
            yield "Part2"

        with TestClient(app) as client:
            c_resp = client.post("/api/chat/conversations", json={"title": "Custom Research"})
            self.assertEqual(c_resp.status_code, 200)
            conv_id = c_resp.json()["id"]

            with patch.object(mm_mod.ChatModelManager, "is_loaded", new=True), \
                 patch.object(mm_mod.model_manager, "get_status", return_value={"loaded": True, "path": "t.gguf", "n_ctx": 4096}), \
                 patch.object(mm_mod.model_manager, "agenerate_stream", side_effect=slow_tokens):
                with client.websocket_connect("/ws/chat") as ws:
                    ws.send_json({"conversation_id": conv_id, "message": "First question in custom chat"})
                    while ws.receive_json()["type"] != "token":
                        pass

                    ws.send_json({"type": "cancel"})
                    end_frame = ws.receive_json()
                    while end_frame["type"] == "token":
                        end_frame = ws.receive_json()
                    self.assertEqual(end_frame["type"], "cancelled")
                    self.assertEqual(end_frame["conversation_id"], conv_id)

                    conv_data = client.get(f"/api/chat/conversations/{conv_id}").json()
                    self.assertEqual(conv_data["conversation"]["title"], "Custom Research")
                    self.assertEqual(len(conv_data["messages"]), 2)
                    self.assertEqual(conv_data["messages"][1]["content"], "Part1 ")

                    ws.send_json({"conversation_id": None, "message": "A" * 75})
                    created = ws.receive_json()
                    self.assertEqual(created["type"], "conversation_created")
                    self.assertEqual(created["conversation"]["title"], ("A" * 60) + "...")
                    ws.send_json({"type": "cancel"})
                    while ws.receive_json()["type"] not in ("cancelled", "done", "error"):
                        pass

    def test_ws_malformed_json_non_dict_and_unloaded_keep_connection_alive(self):
        with TestClient(app) as client:
            with client.websocket_connect("/ws/chat") as ws:
                ws.send_text("{not valid json")
                r1 = ws.receive_json()
                self.assertEqual(r1["type"], "error")
                self.assertIn("Invalid JSON", r1["message"])

                ws.send_json([1, 2, 3])
                r2 = ws.receive_json()
                self.assertEqual(r2["type"], "error")
                self.assertIn("Invalid request payload", r2["message"])

                ws.send_json({"message": 123, "temperature": "nan"})
                r3 = ws.receive_json()
                self.assertEqual(r3["type"], "error")
                self.assertIn("Empty message", r3["message"])

                ws.send_json({"message": "hello", "temperature": 99.0})
                r4 = ws.receive_json()
                self.assertEqual(r4["type"], "error")
                self.assertIn("No model loaded", r4["message"])

    def test_ws_bad_json_during_stream_does_not_abort_generation(self):
        from backend import model_manager as mm_mod

        seen_temps = []

        async def slow_stream(**kwargs):
            seen_temps.append(kwargs.get("temperature"))
            await asyncio.sleep(0.02)
            yield "OK"

        with TestClient(app) as client:
            with patch.object(mm_mod.ChatModelManager, "is_loaded", new=True), \
                 patch.object(mm_mod.model_manager, "get_status", return_value={"loaded": True, "path": "test.gguf", "n_ctx": 4096}), \
                 patch.object(mm_mod.model_manager, "agenerate_stream", side_effect=slow_stream), \
                 patch.object(mm_mod.model_manager, "last_generation_stats", return_value={"ttft_ms": 1, "generation_tps": 50.0}):
                with client.websocket_connect("/ws/chat") as ws:
                    ws.send_json({"message": "hi", "temperature": float("nan")})
                    f1 = ws.receive_json()
                    self.assertEqual(f1["type"], "conversation_created")

                    ws.send_text("corrupt frame")
                    frames = []
                    while True:
                        f = ws.receive_json()
                        frames.append(f)
                        if f["type"] in ("done", "error", "cancelled"):
                            break
                    self.assertEqual(frames[-1]["type"], "done")
                    self.assertEqual(frames[-1]["full_content"], "OK")
                    self.assertEqual(seen_temps, [0.7])

    def test_ws_progress_initial_push(self):
        with TestClient(app) as client:
            with client.websocket_connect("/ws/progress") as ws:
                self.assertIsInstance(ws.receive_json(), dict)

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
