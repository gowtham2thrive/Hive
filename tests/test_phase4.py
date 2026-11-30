import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from backend import downloader
from backend.routes import discovery


class _FakeResponse:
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


class TestDownloader(unittest.TestCase):
    def setUp(self):
        downloader.active_downloads.clear()
        downloader.cancel_requests.clear()
        downloader.pause_requests.clear()

    def test_range_resume_and_transient_retry_subfolder(self):
        with tempfile.TemporaryDirectory() as tmp:
            import requests

            calls = []

            def fake_get(url, headers=None, **kwargs):
                calls.append(headers or {})
                if len(calls) == 1:
                    return _FakeResponse(
                        200,
                        {"content-length": "10"},
                        [b"hello", requests.exceptions.ConnectionError("drop")],
                    )
                self.assertEqual(headers.get("Range"), "bytes=5-")
                return _FakeResponse(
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

    def test_416_already_complete_finalizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            partial_dir = os.path.join(tmp, "owner", "repo")
            os.makedirs(partial_dir, exist_ok=True)
            partial = os.path.join(partial_dir, "m.gguf.downloading")
            with open(partial, "wb") as f:
                f.write(b"12345")

            sess = MagicMock()
            sess.get.return_value = _FakeResponse(416, {"content-range": "bytes */5"})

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


class TestDiscoveryMetadataAndFit(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
