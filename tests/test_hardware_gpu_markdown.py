"""Tests for GGML hardware reconciliation, GPU setup SSE pipeline, and frontend markdown."""

import json
import os
import shutil
import subprocess
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.benchmark import GPUBenchmarkResult, decide_gpu_allocation
from backend.gpu_detect import apply_longpaths_env, check_installed_gpu_support
from backend.hardware import GPUDevice, detect_hardware, reconcile_ggml_devices
from backend.main import app
from backend.model_manager import model_manager
from backend.routes import gpu_setup
from tests.helpers import IsolatedDBTestCase


class TestHardwareReconciliation(unittest.TestCase):
    def test_uma_igpu_filtered_when_discrete_present(self):
        detected = [
            GPUDevice(index=0, name="Intel(R) Arc(TM) A530M Graphics", vendor="intel", gpu_type="discrete", vram_total_mb=4018, vram_free_mb=4018, backend="vulkan"),
            GPUDevice(index=1, name="Intel(R) UHD Graphics 770", vendor="intel", gpu_type="integrated", vram_total_mb=1024, vram_free_mb=1024, backend="vulkan"),
        ]
        ggml_devs = [
            {"ggml_index": 0, "backend_name": "Vulkan0", "description": "Intel(R) UHD Graphics 770", "dev_type": 2, "free_mb": 11373, "total_mb": 12141},
            {"ggml_index": 1, "backend_name": "Vulkan1", "description": "Intel(R) Arc(TM) A530M Graphics", "dev_type": 1, "free_mb": 3414, "total_mb": 4018},
        ]
        res = reconcile_ggml_devices(detected, ggml_devs)
        arc = next(g for g in res if "Arc" in g.name)
        uhd = next(g for g in res if "UHD" in g.name)

        self.assertEqual(arc.ggml_index, 1)
        self.assertEqual(arc.llama_index, 0)
        self.assertTrue(arc.usable_for_llama)
        self.assertEqual(arc.vram_free_mb, 3414)

        self.assertEqual(uhd.ggml_index, 0)
        self.assertIsNone(uhd.llama_index)
        self.assertFalse(uhd.usable_for_llama)

    def test_igpu_only_system_gets_llama_index_zero(self):
        detected = [
            GPUDevice(index=0, name="Intel(R) Iris(R) Xe Graphics", vendor="intel", gpu_type="integrated", vram_total_mb=2048, vram_free_mb=2048, backend="vulkan"),
        ]
        ggml_devs = [
            {"ggml_index": 0, "backend_name": "Vulkan0", "description": "Intel(R) Iris(R) Xe Graphics", "dev_type": 2, "free_mb": 6000, "total_mb": 8000},
        ]
        res = reconcile_ggml_devices(detected, ggml_devs)
        self.assertTrue(res[0].usable_for_llama)
        self.assertEqual(res[0].llama_index, 0)

    def test_benchmark_allocation_excludes_slow_secondary_gpu(self):
        gpus = [
            GPUDevice(index=0, llama_index=0, name="RTX 4070", gpu_type="discrete", vram_free_mb=10000, backend="cuda", usable_for_llama=True),
            GPUDevice(index=1, llama_index=1, name="Slow GT 1030", gpu_type="discrete", vram_free_mb=2000, backend="cuda", usable_for_llama=True),
        ]
        bench = [
            GPUBenchmarkResult("RTX 4070", 0, "cuda", 90.0, 1.0, True),
            GPUBenchmarkResult("Slow GT 1030", 1, "cuda", 8.0, 1.5, True),
        ]
        alloc = decide_gpu_allocation(bench, gpus)
        self.assertEqual(alloc["main_gpu"], 0)
        self.assertEqual(len(alloc["usable_gpus"]), 1)
        self.assertEqual(alloc["tensor_split"], [1.0, 0.0])
        self.assertIn("Slow GT 1030", alloc["excluded_gpus"])

    def test_live_hardware_detection(self):
        p = detect_hardware()
        self.assertGreaterEqual(p.cpu_physical_cores, 1)
        self.assertGreaterEqual(p.recommended_threads, 1)
        self.assertGreaterEqual(p.recommended_threads_batch, p.recommended_threads)
        if p.usable_gpus:
            self.assertEqual(p.gpu_index, 0)
            self.assertTrue(p.gpu_name)
            self.assertNotEqual(p.gpu_backend, "none")


class TestGpuSetupAndHeaders(IsolatedDBTestCase):
    def test_longpaths_env_applied(self):
        env = apply_longpaths_env({})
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
            lg = client.get("/api/chat/gpu/rebuild/log")
            self.assertEqual(lg.status_code, 200)
            self.assertIn("log", lg.json())

            fake_proc = subprocess.CompletedProcess(args=[], returncode=0, stdout="ok", stderr="")
            with patch("backend.gpu_detect.find_setvars_bat", return_value=None), \
                 patch("backend.gpu_detect.find_vcvars", return_value="vcvars.bat"), \
                 patch("backend.gpu_detect.get_vulkan_sdk_dir", return_value="C:\\vk"), \
                 patch("backend.gpu_detect.write_build_log"), \
                 patch("backend.gpu_detect.check_installed_gpu_support", return_value={"installed": True, "gpu_offload_supported": True}), \
                 patch("backend.gpu_detect.write_gpu_marker"), \
                 patch("subprocess.run", return_value=fake_proc):
                with client.stream("POST", "/api/chat/gpu/rebuild/stream") as resp:
                    self.assertEqual(resp.status_code, 200)
                    events = [
                        json.loads(line[6:])
                        for line in resp.iter_lines()
                        if line.startswith("data: ")
                    ]
                self.assertTrue(any(e["status"] == "done" and e["progress"] == 100 for e in events))

    def test_gpu_rebuild_state_guard_and_reset(self):
        orig_running = gpu_setup._rebuild_in_progress
        try:
            gpu_setup._rebuild_in_progress = True
            with TestClient(app) as client:
                self.assertEqual(client.post("/api/chat/gpu/rebuild/stream").status_code, 409)
        finally:
            gpu_setup._rebuild_in_progress = orig_running

    def test_hardware_force_refresh_and_static_cache_headers(self):
        with TestClient(app) as client:
            with patch.object(model_manager, "get_hardware_info", return_value={"cpu_physical_cores": 4}) as mock_hw:
                r_hw = client.get("/api/chat/hardware?force=true")
                self.assertEqual(r_hw.status_code, 200)
                mock_hw.assert_called_once_with(force=True)

            r_root = client.get("/")
            self.assertEqual(r_root.status_code, 200)
            self.assertIn("no-cache", r_root.headers.get("cache-control", ""))
            r_js = client.get("/modules/chat/settings.js")
            self.assertEqual(r_js.status_code, 200)
            self.assertIn("no-cache", r_js.headers.get("cache-control", ""))


class TestFrontendMarkdownNode(unittest.TestCase):
    def test_markdown_no_hang_on_hashtags_and_protects_entities(self):
        if not shutil.which("node"):
            self.skipTest("Node.js not installed")

        script = r"""
        import assert from 'node:assert/strict';
        import MarkdownRenderer from './frontend/markdown.js';

        const htmlHash = MarkdownRenderer.render('#hashtag\n####### seven\n# \nDone');
        assert.match(htmlHash, /#hashtag/);
        assert.match(htmlHash, /Done/);

        const htmlApostrophe = MarkdownRenderer.render("```\nit's fine\n```");
        assert.ok(!htmlApostrophe.includes('hl-comment'), 'apostrophe entity turned into comment: ' + htmlApostrophe);
        assert.ok(htmlApostrophe.includes("it&#039;s fine"), htmlApostrophe);

        const htmlCss = MarkdownRenderer.render("```css\ncolor: #f59e0b;\n```");
        assert.ok(!htmlCss.includes('hl-comment'), 'CSS hex highlighted as comment: ' + htmlCss);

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
