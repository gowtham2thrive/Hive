import json
import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import backend.chat_database as db_mod
from backend.gpu_detect import check_installed_gpu_support
from backend.main import app
from backend.routes import gpu_setup


class TestPhase5GpuSetup(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._orig_db = db_mod.DB_PATH
        db_mod.DB_PATH = os.path.join(self._tmpdir.name, "phase5_test.db")

    def tearDown(self):
        db_mod.DB_PATH = self._orig_db
        self._tmpdir.cleanup()
    def test_longpaths_env_applied(self):
        env = gpu_setup._apply_longpaths_env({})
        self.assertEqual(env["GIT_CONFIG_COUNT"], "1")
        self.assertEqual(env["GIT_CONFIG_KEY_0"], "core.longpaths")
        self.assertEqual(env["GIT_CONFIG_VALUE_0"], "true")

    def test_fresh_subprocess_gpu_verify_when_loaded(self):
        import llama_cpp  # noqa: F401

        res = check_installed_gpu_support(fresh_subprocess=True)
        self.assertTrue(res["installed"])
        self.assertTrue(res["gpu_offload_supported"])

    def test_gpu_setup_endpoints_and_sse_stream(self):
        with TestClient(app) as client:
            st = client.get("/api/chat/gpu/rebuild/status")
            self.assertEqual(st.status_code, 200)
            self.assertFalse(st.json()["running"])

            lg = client.get("/api/chat/gpu/rebuild/log")
            self.assertEqual(lg.status_code, 200)
            self.assertIn("log", lg.json())

            vr = client.get("/api/chat/gpu/verify")
            self.assertEqual(vr.status_code, 200)
            self.assertIn("gpu_offload_supported", vr.json())

            fake_proc = subprocess.CompletedProcess(args=[], returncode=0, stdout="ok", stderr="")
            with patch("backend.routes.gpu_setup._find_setvars_bat", return_value=None), \
                 patch("backend.gpu_detect.find_vcvars", return_value="vcvars.bat"), \
                 patch("backend.gpu_detect.get_vulkan_sdk_dir", return_value="C:\\vk"), \
                 patch("backend.gpu_detect.write_build_log"), \
                 patch("backend.gpu_detect.check_installed_gpu_support", return_value={"installed": True, "gpu_offload_supported": True}), \
                 patch("backend.routes.gpu_setup._update_gpu_marker"), \
                 patch("subprocess.run", return_value=fake_proc):
                with client.stream("POST", "/api/chat/gpu/rebuild/stream") as resp:
                    self.assertEqual(resp.status_code, 200)
                    events = [
                        json.loads(line[6:])
                        for line in resp.iter_lines()
                        if line.startswith("data: ")
                    ]
                self.assertTrue(any(e["status"] == "done" and e["progress"] == 100 for e in events))


if __name__ == "__main__":
    unittest.main()
