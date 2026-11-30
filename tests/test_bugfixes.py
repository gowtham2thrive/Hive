import asyncio
import os
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import backend.chat_database as db_mod
from backend import config as cfg
from backend import downloader
from backend.inference import THINKING_SENTINEL, InferenceEngine
from backend.main import app
from backend.routes import discovery, gpu_setup


class _FakeChunkResp:
    def __init__(self, status_code, headers, chunks=None):
        self.status_code = status_code
        self.headers = headers
        self._chunks = chunks or []

    def iter_content(self, chunk_size=8192):
        for c in self._chunks:
            if isinstance(c, Exception):
                raise c
            yield c

    def close(self):
        pass


class TestConfigAndDiscoveryFixes(unittest.TestCase):
    def test_validate_repo_id_blocks_traversal_and_newlines(self):
        self.assertEqual(cfg.validate_repo_id("owner/model-name"), "owner/model-name")
        self.assertEqual(cfg.validate_repo_id("user.1/Qwen2.5-7B.GGUF"), "user.1/Qwen2.5-7B.GGUF")
        self.assertEqual(cfg.validate_repo_id("local"), "local")

        for bad in ("../evil", "owner/..", "./owner", "owner/.", ".hidden/repo", "owner/.hidden", "owner/repo\n", "single", ""):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                cfg.validate_repo_id(bad)

    def test_validate_models_dir_rejects_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            fpath = os.path.join(tmp, "not_a_dir.txt")
            with open(fpath, "w", encoding="utf-8") as f:
                f.write("x")
            with self.assertRaises(ValueError):
                cfg.validate_models_dir(fpath)

    def test_one_subfolder_local_model_maps_to_local_repo_and_deletes_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            sub = os.path.join(tmp, "CustomPack")
            os.makedirs(sub, exist_ok=True)
            model_file = os.path.join(sub, "tiny.gguf")
            with open(model_file, "wb") as f:
                f.write(b"GGUF1234")

            scanned = cfg.scan_local_models(tmp)
            self.assertEqual(len(scanned), 1)
            self.assertEqual(scanned[0]["repo_id"], "local")
            self.assertEqual(scanned[0]["rel_filename"], "CustomPack/tiny.gguf")
            self.assertEqual(scanned[0]["composite_key"], "local/CustomPack/tiny.gguf")

            downloader.active_downloads.clear()
            downloader.sync_local_files(tmp)
            self.assertIn("local/CustomPack/tiny.gguf", downloader.get_active_downloads())

            orig_db = db_mod.DB_PATH
            db_mod.DB_PATH = os.path.join(tmp, "test.db")
            try:
                with patch("backend.routes.downloads.get_models_dir", return_value=tmp):
                    with TestClient(app) as client:
                        resp = client.post(
                            "/api/delete",
                            json={"repo_id": "local", "filename": "CustomPack/tiny.gguf"},
                        )
                        self.assertEqual(resp.status_code, 200)
                        self.assertFalse(os.path.exists(model_file))
            finally:
                db_mod.DB_PATH = orig_db

    def test_discovery_rejects_invalid_repo_id_and_serializes_card_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            orig_db = db_mod.DB_PATH
            db_mod.DB_PATH = os.path.join(tmp, "disc.db")
            try:
                with TestClient(app) as client:
                    self.assertEqual(client.get("/api/model/local").status_code, 400)
                    self.assertEqual(client.get("/api/model/invalid_single").status_code, 400)
                    self.assertEqual(client.get("/api/model/.hidden/repo").status_code, 400)

                    class _FakeCard:
                        def to_dict(self):
                            return {"license": "apache-2.0"}

                    fake_info = SimpleNamespace(
                        id="owner/card-model-gguf",
                        cardData=_FakeCard(),
                        siblings=[SimpleNamespace(rfilename="m-Q4_K_M.gguf", size=1_000_000)],
                    )
                    with patch.object(discovery.hf_api, "model_info", return_value=fake_info):
                        r = client.get("/api/model/owner/card-model-gguf")
                        self.assertEqual(r.status_code, 200)
                        self.assertEqual(r.json()["description"], {"license": "apache-2.0"})
            finally:
                db_mod.DB_PATH = orig_db


class TestDownloaderFixes(unittest.TestCase):
    def setUp(self):
        downloader.active_downloads.clear()
        downloader.cancel_requests.clear()
        downloader.pause_requests.clear()

    def test_truncated_stream_triggers_retry_instead_of_false_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def fake_get(url, headers=None, **kwargs):
                calls.append(headers or {})
                if len(calls) == 1:
                    # Server closes stream cleanly at 5/10 bytes without raising
                    return _FakeChunkResp(200, {"content-length": "10"}, [b"hello"])
                self.assertEqual(headers.get("Range"), "bytes=5-")
                # Also verify wildcard total in Content-Range doesn't crash int("*")
                return _FakeChunkResp(
                    206,
                    {"content-range": "bytes 5-9/*", "content-length": "5"},
                    [b"world"],
                )

            sess = MagicMock()
            sess.get.side_effect = fake_get
            with patch("backend.downloader.hf_hub_url", return_value="https://example.test/m.gguf"):
                with patch("backend.downloader.time.sleep", return_value=None):
                    path = downloader.download_model_file("owner/repo", "m.gguf", tmp, session=sess)

            self.assertEqual(len(calls), 2)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"helloworld")

    def test_reserve_download_prevents_double_start_and_active_delete_returns_409(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(downloader.reserve_download("owner/repo", "m.gguf", tmp))
            self.assertFalse(downloader.reserve_download("owner/repo", "m.gguf", tmp))

            orig_db = db_mod.DB_PATH
            db_mod.DB_PATH = os.path.join(tmp, "dl.db")
            try:
                with patch("backend.routes.downloads.get_models_dir", return_value=tmp):
                    with TestClient(app) as client:
                        r_local = client.post("/api/download", json={"repo_id": "local", "filename": "a.gguf"})
                        self.assertEqual(r_local.status_code, 400)

                        r_del = client.post("/api/delete", json={"repo_id": "owner/repo", "filename": "m.gguf"})
                        self.assertEqual(r_del.status_code, 409)
            finally:
                db_mod.DB_PATH = orig_db


class TestInferenceAndChatFixes(unittest.IsolatedAsyncioTestCase):
    async def test_per_generation_cancel_isolation_and_immediate_wakeup(self):
        engine = InferenceEngine()

        class _SlowFirstChunkModel:
            def __init__(self, release_ev: threading.Event):
                self.release_ev = release_ev

            def create_chat_completion(self, **kwargs):
                self.release_ev.wait(timeout=3.0)
                yield {"choices": [{"delta": {"content": "late"}}]}

        release_ev = threading.Event()
        slow_model = _SlowFirstChunkModel(release_ev)

        async def _consume_and_cancel():
            got = []
            async for chunk in engine.agenerate_stream(slow_model, [{"role": "user", "content": "hi"}]):
                got.append(chunk)
                if chunk == THINKING_SENTINEL:
                    # Cancel while blocked waiting for first token from C++
                    engine.cancel_generation()
            return got

        t0 = time.perf_counter()
        got = await _consume_and_cancel()
        elapsed = time.perf_counter() - t0
        release_ev.set()
        self.assertEqual(got, [THINKING_SENTINEL])
        self.assertLess(elapsed, 0.5, "Cancel should wake agenerate_stream immediately")

        # Subsequent generation must NOT inherit previous cancel state
        class _FastModel:
            def create_chat_completion(self, **kwargs):
                yield {"choices": [{"delta": {"content": "fresh"}}]}

        self.assertTrue(engine.wait_until_idle(timeout=2.0))
        got2 = [c async for c in engine.agenerate_stream(_FastModel(), [{"role": "user", "content": "hi"}])]
        self.assertEqual(got2, [THINKING_SENTINEL, "fresh"])

    async def test_concurrent_db_add_message_is_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            orig_db = db_mod.DB_PATH
            db_mod.DB_PATH = os.path.join(tmp, "concurrent.db")
            try:
                await db_mod.close_db()
                await db_mod.init_db()
                conv = await db_mod.create_conversation("Concurrent")
                await asyncio.gather(
                    *(db_mod.add_message(conv["id"], "user", f"msg {i}") for i in range(15))
                )
                msgs = await db_mod.get_messages(conv["id"])
                self.assertEqual(len(msgs), 15)
            finally:
                await db_mod.close_db()
                db_mod.DB_PATH = orig_db


class TestWebSocketCancelAndTitlePreservation(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._orig_db = db_mod.DB_PATH
        db_mod.DB_PATH = os.path.join(self._tmpdir.name, "ws_cancel.db")

    def tearDown(self):
        db_mod.DB_PATH = self._orig_db
        self._tmpdir.cleanup()

    def test_ws_cancel_emits_single_terminal_frame_and_preserves_custom_title(self):
        from backend import model_manager as mm_mod

        async def slow_tokens(**kwargs):
            yield THINKING_SENTINEL
            yield "Part1 "
            await asyncio.sleep(2.0)
            yield "Part2"

        with TestClient(app) as client:
            # Blank title rename should return 400
            c_resp = client.post("/api/chat/conversations", json={"title": "Custom Research"})
            self.assertEqual(c_resp.status_code, 200)
            conv_id = c_resp.json()["id"]

            r_blank = client.put(f"/api/chat/conversations/{conv_id}", json={"title": "   "})
            self.assertEqual(r_blank.status_code, 400)

            with patch.object(mm_mod.ChatModelManager, "is_loaded", new=True), \
                 patch.object(mm_mod.model_manager, "get_status", return_value={"loaded": True, "path": "t.gguf", "n_ctx": 4096}), \
                 patch.object(mm_mod.model_manager, "agenerate_stream", side_effect=slow_tokens):
                with client.websocket_connect("/ws/chat") as ws:
                    ws.send_json({"conversation_id": conv_id, "message": "First question in custom chat"})
                    # Wait for Part1 token (flush interval is 30ms)
                    seen_token = False
                    while not seen_token:
                        frame = ws.receive_json()
                        if frame["type"] == "token":
                            seen_token = True

                    ws.send_json({"type": "cancel"})
                    end_frame = ws.receive_json()
                    while end_frame["type"] == "token":
                        end_frame = ws.receive_json()
                    self.assertEqual(end_frame["type"], "cancelled")
                    self.assertEqual(end_frame["conversation_id"], conv_id)

                    # Verify partial assistant response is persisted and custom title wasn't clobbered
                    conv_data = client.get(f"/api/chat/conversations/{conv_id}").json()
                    self.assertEqual(conv_data["conversation"]["title"], "Custom Research")
                    self.assertEqual(len(conv_data["messages"]), 2)
                    self.assertEqual(conv_data["messages"][1]["content"], "Part1 ")

                    # Verify long auto-created chat gets consistent 60-char + "..." title immediately
                    long_msg = "A" * 75
                    ws.send_json({"conversation_id": None, "message": long_msg})
                    created = ws.receive_json()
                    self.assertEqual(created["type"], "conversation_created")
                    self.assertEqual(created["conversation"]["title"], ("A" * 60) + "...")
                    ws.send_json({"type": "cancel"})
                    while True:
                        f = ws.receive_json()
                        if f["type"] in ("cancelled", "done", "error"):
                            break


class TestGpuSetupStateRecovery(unittest.TestCase):
    def test_gpu_rebuild_state_guard_and_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            orig_db = db_mod.DB_PATH
            db_mod.DB_PATH = os.path.join(tmp, "gpu_state.db")
            orig_state = gpu_setup.get_gpu_setup_state()
            try:
                gpu_setup._gpu_setup_state["running"] = True
                with TestClient(app) as client:
                    self.assertEqual(client.post("/api/chat/gpu/rebuild/stream").status_code, 409)
                    self.assertEqual(client.post("/api/chat/gpu/rebuild").status_code, 409)
            finally:
                gpu_setup._gpu_setup_state.update(orig_state)
                db_mod.DB_PATH = orig_db


class TestFrontendMarkdownNode(unittest.TestCase):
    def test_markdown_no_hang_on_hashtags_and_protects_entities(self):
        if not shutil.which("node"):
            self.skipTest("Node.js not installed")

        script = r"""
        import assert from 'node:assert/strict';
        import MarkdownRenderer from './frontend/markdown.js';

        // 1. Regression: #hashtag / ####### / bare # must NOT infinite-loop
        const htmlHash = MarkdownRenderer.render('#hashtag\n####### seven\n# \nDone');
        assert.match(htmlHash, /#hashtag/);
        assert.match(htmlHash, /Done/);

        // 2. Regression: unpaired apostrophe in code block must NOT turn into broken &#039; comment
        const htmlApostrophe = MarkdownRenderer.render("```\nit's fine\n```");
        assert.ok(!htmlApostrophe.includes('hl-comment'), 'apostrophe entity turned into comment: ' + htmlApostrophe);
        assert.ok(htmlApostrophe.includes("it&#039;s fine"), htmlApostrophe);

        // 3. Regression: CSS hex color #f59e0b must NOT be highlighted as a comment
        const htmlCss = MarkdownRenderer.render("```css\ncolor: #f59e0b;\n```");
        assert.ok(!htmlCss.includes('hl-comment'), 'CSS hex highlighted as comment: ' + htmlCss);

        // 4. Dangerous URL protocol sanitized
        const htmlXss = MarkdownRenderer.render('[click](javascript:alert(1))');
        assert.ok(htmlXss.includes('href="#"'), htmlXss);
        """
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(proc.returncode, 0, f"Node markdown check failed:\n{proc.stderr}\n{proc.stdout}")


if __name__ == "__main__":
    unittest.main()
