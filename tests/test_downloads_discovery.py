"""Tests for chunked range downloader, local model sync, and HF discovery."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import requests
from fastapi.testclient import TestClient

from backend import config as cfg
from backend import downloader
from backend.main import app
from backend.routes import discovery
from tests.helpers import FakeChunkResponse, IsolatedDBTestCase


class TestDownloader(IsolatedDBTestCase):
    def setUp(self):
        super().setUp()
        downloader.active_downloads.clear()
        downloader.cancel_requests.clear()
        downloader.pause_requests.clear()

    def test_range_resume_and_transient_retry_subfolder(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def fake_get(url, headers=None, **kwargs):
                del url, kwargs
                calls.append(headers or {})
                if len(calls) == 1:
                    return FakeChunkResponse(
                        200,
                        {"content-length": "10"},
                        [b"hello", requests.exceptions.ConnectionError("drop")],
                    )
                self.assertEqual(headers.get("Range"), "bytes=5-")
                return FakeChunkResponse(
                    206,
                    {"content-range": "bytes 5-9/10", "content-length": "5"},
                    [b"world"],
                )

            sess = MagicMock()
            sess.get.side_effect = fake_get

            with patch("backend.downloader.hf_hub_url", return_value="https://example.test/m.gguf"):
                with patch("backend.downloader.time.sleep", return_value=None):
                    path = downloader.download_model_file(
                        "owner/model", "Q4_K_M/test.gguf", tmp, session=sess
                    )

            self.assertTrue(os.path.isfile(path))
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"helloworld")
            state = downloader.get_active_downloads()["owner/model/Q4_K_M/test.gguf"]
            self.assertEqual(state["status"], "completed")
            self.assertEqual(state["total"], 10)

    def test_truncated_stream_triggers_retry_instead_of_false_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def fake_get(url, headers=None, **kwargs):
                del url, kwargs
                calls.append(headers or {})
                if len(calls) == 1:
                    return FakeChunkResponse(200, {"content-length": "10"}, [b"hello"])
                self.assertEqual(headers.get("Range"), "bytes=5-")
                return FakeChunkResponse(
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

    def test_416_already_complete_finalizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            partial_dir = os.path.join(tmp, "owner", "repo")
            os.makedirs(partial_dir, exist_ok=True)
            partial = os.path.join(partial_dir, "m.gguf.downloading")
            with open(partial, "wb") as f:
                f.write(b"12345")

            sess = MagicMock()
            sess.get.return_value = FakeChunkResponse(416, {"content-range": "bytes */5"})

            with patch("backend.downloader.hf_hub_url", return_value="https://example.test/m.gguf"):
                out = downloader.download_model_file("owner/repo", "m.gguf", tmp, session=sess)

            self.assertTrue(os.path.isfile(out))
            self.assertFalse(os.path.exists(partial))

    def test_orphaned_partial_recovery_on_sync(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdir = os.path.join(tmp, "owner", "repo")
            os.makedirs(pdir, exist_ok=True)
            with open(os.path.join(pdir, "partial.gguf.downloading"), "wb") as f:
                f.write(b"abcde")

            downloader.sync_local_files(tmp)
            active = downloader.get_active_downloads()
            key = "owner/repo/partial.gguf"
            self.assertIn(key, active)
            self.assertEqual(active[key]["status"], "paused")
            self.assertEqual(active[key]["completed"], 5)

    def test_reserve_download_prevents_double_start_and_active_delete_returns_409(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(downloader.reserve_download("owner/repo", "m.gguf", tmp))
            self.assertFalse(downloader.reserve_download("owner/repo", "m.gguf", tmp))

            with patch("backend.routes.downloads.get_models_dir", return_value=tmp):
                with TestClient(app) as client:
                    r_local = client.post("/api/download", json={"repo_id": "local", "filename": "a.gguf"})
                    self.assertEqual(r_local.status_code, 400)

                    r_del = client.post("/api/delete", json={"repo_id": "owner/repo", "filename": "m.gguf"})
                    self.assertEqual(r_del.status_code, 409)

    def test_cancel_after_reserve_not_discarded_by_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(downloader.reserve_download("owner/repo", "m.gguf", tmp))
            downloader.cancel_download("owner/repo", "m.gguf", tmp)
            sess = MagicMock()
            out = downloader.download_model_file("owner/repo", "m.gguf", tmp, session=sess)
            self.assertIsNone(out)
            sess.get.assert_not_called()
            self.assertEqual(downloader.get_active_downloads()["owner/repo/m.gguf"]["status"], "canceled")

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

            downloader.sync_local_files(tmp)
            self.assertIn("local/CustomPack/tiny.gguf", downloader.get_active_downloads())

            with patch("backend.routes.downloads.get_models_dir", return_value=tmp):
                with TestClient(app) as client:
                    resp = client.post(
                        "/api/delete",
                        json={"repo_id": "local", "filename": "CustomPack/tiny.gguf"},
                    )
                    self.assertEqual(resp.status_code, 200)
                    self.assertFalse(os.path.exists(model_file))


class TestDiscovery(IsolatedDBTestCase):
    def test_fit_rating_and_file_details(self):
        hw = {"gpu_backend": "vulkan", "vram_free_mb": 4000, "ram_available_mb": 16000, "backend_mismatch": False}
        self.assertEqual(discovery._compute_fit(2000 * 1024 * 1024, hw), "fits_gpu")
        self.assertEqual(discovery._compute_fit(6000 * 1024 * 1024, hw), "partial_gpu")
        self.assertEqual(discovery._compute_fit(20000 * 1024 * 1024, hw), "exceeds_ram")
        self.assertEqual(discovery._extract_quant("Model-Q4_K_M.gguf"), "Q4_K_M")

        fake_info = SimpleNamespace(
            id="owner/test-gguf",
            cardData={"license": "mit"},
            siblings=[
                SimpleNamespace(rfilename="model-Q4_K_M.gguf", size=2_000_000_000),
                SimpleNamespace(rfilename="README.md", size=1000),
            ],
        )
        with patch.object(discovery.hf_api, "model_info", return_value=fake_info):
            res = discovery._get_model_info_sync("owner/test-gguf")
            self.assertEqual(res["files"], ["model-Q4_K_M.gguf"])
            self.assertEqual(res["file_details"][0]["quant"], "Q4_K_M")
            self.assertEqual(res["file_details"][0]["size_bytes"], 2_000_000_000)

    def test_discovery_rejects_invalid_repo_id_and_serializes_card_data(self):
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

    def test_discovery_upstream_errors(self):
        with TestClient(app) as client:
            with patch("backend.routes.discovery.hf_api.list_models", side_effect=ConnectionError("dns fail")):
                r_search = client.get("/api/search?q=uncached_network_probe")
                self.assertEqual(r_search.status_code, 502)

            err_404 = RuntimeError("Repository Not Found")
            err_404.response = SimpleNamespace(status_code=404)
            with patch("backend.routes.discovery.hf_api.model_info", side_effect=err_404):
                r_missing = client.get("/api/model/nobody/does-not-exist-xyz")
                self.assertEqual(r_missing.status_code, 404)


if __name__ == "__main__":
    unittest.main()
