import os
import tempfile
import unittest

from fastapi.testclient import TestClient

import backend.chat_database as db_mod
from backend import config as cfg
from backend.context import (
    calculate_max_tokens,
    estimate_tokens,
    prepare_chat_context,
    truncate_messages_to_fit,
)


class TestConfigValidation(unittest.TestCase):
    def test_validate_relative_filename_allows_subpath_blocks_traversal(self):
        self.assertEqual(cfg.validate_relative_filename("model.gguf"), "model.gguf")
        self.assertEqual(
            cfg.validate_relative_filename("Q4_K_M/model.gguf"),
            "Q4_K_M/model.gguf",
        )
        for bad in ("../evil.gguf", "sub/../evil.gguf", ".hidden.gguf", "/abs.gguf", "C:/evil.gguf", ""):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                cfg.validate_relative_filename(bad)

    def test_validate_models_dir_rejects_system_paths(self):
        with self.assertRaises(ValueError):
            cfg.validate_models_dir(r"C:\Windows\System32")
        with self.assertRaises(ValueError):
            cfg.validate_models_dir(r"C:\\")

    def test_resolve_repo_file_path_jail(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = cfg.resolve_repo_file_path(tmp, "owner/repo", "Q4_K_M/m.gguf")
            self.assertTrue(p.startswith(os.path.abspath(tmp)))
            with self.assertRaises(ValueError):
                cfg.resolve_repo_file_path(tmp, "owner/repo", "../../outside.gguf")


class TestContextEngine(unittest.TestCase):
    def test_prepare_chat_context_avoids_128_token_starvation(self):
        msgs = [{"role": "system", "content": "System prompt"}]
        for i in range(40):
            msgs.append({"role": "user", "content": f"Question {i}: " + ("word " * 80)})
            msgs.append({"role": "assistant", "content": f"Answer {i}: " + ("reply " * 80)})
        msgs.append({"role": "user", "content": "Final question?"})

        truncated, max_tokens = prepare_chat_context(msgs, context_window=4096)
        self.assertGreater(max_tokens, 512, "Long history must not starve max_tokens to 128")
        self.assertEqual(truncated[0]["role"], "system")
        self.assertEqual(truncated[-1]["content"], "Final question?")

    def test_block_eviction_keeps_prefix_stable_on_subsequent_turn(self):
        msgs = [{"role": "system", "content": "sys"}]
        for i in range(12):
            msgs.append({"role": "user", "content": f"u{i} " + ("x" * 600)})
            msgs.append({"role": "assistant", "content": f"a{i} " + ("y" * 600)})
        msgs.append({"role": "user", "content": "latest question"})

        truncated, _ = prepare_chat_context(msgs, context_window=4096)
        # Adding one small turn should fit in the freed ~25% headroom without re-evicting
        next_turn = truncated + [
            {"role": "assistant", "content": "short answer"},
            {"role": "user", "content": "follow up"},
        ]
        next_truncated, _ = prepare_chat_context(next_turn, context_window=4096)
        self.assertEqual(len(next_truncated), len(next_turn))

    def test_exact_tokenize_fn_used_when_available(self):
        calls = []

        def fake_tok(text: str) -> int:
            calls.append(text)
            return 42

        self.assertEqual(estimate_tokens("hello", tokenize_fn=fake_tok), 42)
        self.assertEqual(len(calls), 1)
        self.assertGreaterEqual(calculate_max_tokens([{"role": "user", "content": "hi"}], 4096, fake_tok), 128)
        self.assertEqual(truncate_messages_to_fit([], 4096, 512), [])


class TestDatabaseAndRoutes(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._orig_db = db_mod.DB_PATH
        db_mod.DB_PATH = os.path.join(self._tmpdir.name, "test_chat.db")
        await db_mod.close_db()
        await db_mod.init_db()

    async def asyncTearDown(self):
        await db_mod.close_db()
        db_mod.DB_PATH = self._orig_db
        self._tmpdir.cleanup()

    async def test_crud_and_search(self):
        c1 = await db_mod.create_conversation("Alpha", model_path="m.gguf", temperature=0.5)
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


class TestRouteParity(unittest.TestCase):
    def test_all_expected_routes_registered(self):
        from backend.main import app

        def collect_paths(routes, prefix=""):
            out = set()
            for r in routes:
                if hasattr(r, "path"):
                    out.add(prefix + r.path)
                elif hasattr(r, "original_router"):
                    sub_prefix = getattr(getattr(r, "include_context", None), "prefix", "")
                    out.update(collect_paths(r.original_router.routes, prefix + sub_prefix))
            return out

        paths = collect_paths(app.routes)
        expected = {
            "/api/search",
            "/api/model/{repo_id:path}",
            "/api/download",
            "/api/cancel",
            "/api/pause",
            "/api/open_folder",
            "/api/delete",
            "/api/dismiss",
            "/api/config",
            "/api/choose_directory",
            "/ws/progress",
            "/api/chat/conversations",
            "/api/chat/conversations/{conv_id}",
            "/api/chat/model/load",
            "/api/chat/model/unload",
            "/api/chat/model/status",
            "/api/chat/model/list",
            "/api/chat/model/pick",
            "/api/chat/hardware",
            "/api/chat/gpu/rebuild",
            "/api/chat/gpu/verify",
            "/ws/chat",
        }
        missing = expected - paths
        self.assertFalse(missing, f"Missing expected routes: {missing}")

        with tempfile.TemporaryDirectory() as tmp:
            orig_db = db_mod.DB_PATH
            db_mod.DB_PATH = os.path.join(tmp, "route_parity.db")
            try:
                with TestClient(app) as client:
                    resp = client.get("/api/config")
                    self.assertEqual(resp.status_code, 200)
                    self.assertIn("models_dir", resp.json())
                    resp_status = client.get("/api/chat/model/status")
                    self.assertEqual(resp_status.status_code, 200)
                    self.assertFalse(resp_status.json()["loaded"])
            finally:
                db_mod.DB_PATH = orig_db


if __name__ == "__main__":
    unittest.main()
