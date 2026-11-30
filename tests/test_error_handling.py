import asyncio
import dataclasses
import os
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import backend.chat_database as db_mod
from backend.hardware import GPUDevice, HardwareProfile
from backend.main import app
from backend.model_manager import ChatModelManager, model_manager


class _DummyLlama:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self._ctx = kwargs.get("n_ctx", 2048)

    def n_ctx(self):
        return self._ctx

    def close(self):
        pass


class TestModelManagerHardening(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._orig_db = db_mod.DB_PATH
        db_mod.DB_PATH = os.path.join(self._tmpdir.name, "mm_test.db")
        model_manager.unload_model()
        model_manager._hardware = HardwareProfile()
        model_manager._hardware_timestamp = 0.0

    def tearDown(self):
        model_manager.unload_model()
        model_manager._hardware = HardwareProfile()
        model_manager._hardware_timestamp = 0.0
        db_mod.DB_PATH = self._orig_db
        self._tmpdir.cleanup()

    def test_failed_load_after_loaded_model_resets_state_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            valid_a = os.path.join(tmp, "a.gguf")
            valid_b = os.path.join(tmp, "b.gguf")
            with open(valid_a, "wb") as f:
                f.write(b"GGUF")
            with open(valid_b, "wb") as f:
                f.write(b"GGUF")

            hw = HardwareProfile(
                cpu_physical_cores=4,
                cpu_total_cores=8,
                recommended_threads=4,
                recommended_threads_batch=6,
                ram_total_mb=16384,
                ram_available_mb=12000,
                gpu_backend="none",
            )
            fake_arch = {"arch": "qwen2", "block_count": 24, "context_length": 8192}

            with patch.object(ChatModelManager, "detect_hardware", return_value=hw), \
                 patch("backend.model_manager.get_model_architecture", return_value=fake_arch), \
                 patch("llama_cpp.Llama", side_effect=lambda **kw: _DummyLlama(**kw)):
                info = model_manager.load_model(valid_a)
                self.assertTrue(info.loaded)
                self.assertTrue(model_manager.is_loaded)

            # Now attempt loading valid_b where Llama succeeds initially but n_ctx raises
            class _BrokenNCtxLlama(_DummyLlama):
                def n_ctx(self):
                    raise RuntimeError("corrupt model state")

            with patch.object(ChatModelManager, "detect_hardware", return_value=hw), \
                 patch("backend.model_manager.get_model_architecture", return_value=fake_arch), \
                 patch("llama_cpp.Llama", side_effect=lambda **kw: _BrokenNCtxLlama(**kw)):
                with self.assertRaises(RuntimeError):
                    model_manager.load_model(valid_b)

            # Previously loaded model A was unloaded; state MUST faithfully report unloaded
            self.assertFalse(model_manager.is_loaded)
            self.assertFalse(model_manager.get_status()["loaded"])

            with TestClient(app) as client:
                r_blank = client.post("/api/chat/model/load", json={"path": "   "})
                self.assertEqual(r_blank.status_code, 400)
                self.assertFalse(client.get("/api/chat/model/status").json()["loaded"])

    def test_concurrent_loads_do_not_corrupt_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            m1 = os.path.join(tmp, "m1.gguf")
            m2 = os.path.join(tmp, "m2.gguf")
            for p in (m1, m2):
                with open(p, "wb") as f:
                    f.write(b"GGUF")

            hw = HardwareProfile(
                cpu_physical_cores=4,
                cpu_total_cores=8,
                recommended_threads=4,
                recommended_threads_batch=6,
                ram_total_mb=16384,
                ram_available_mb=12000,
                gpu_backend="none",
            )
            fake_arch = {"arch": "llama", "block_count": 16, "context_length": 4096}

            def slow_llama(**kw):
                time.sleep(0.03)
                return _DummyLlama(**kw)

            errors = []
            with patch.object(ChatModelManager, "detect_hardware", return_value=hw), \
                 patch("backend.model_manager.get_model_architecture", return_value=fake_arch), \
                 patch("llama_cpp.Llama", side_effect=slow_llama):
                def worker(path):
                    try:
                        model_manager.load_model(path)
                    except Exception as exc:
                        errors.append(exc)

                t1 = threading.Thread(target=worker, args=(m1,))
                t2 = threading.Thread(target=worker, args=(m2,))
                t1.start()
                t2.start()
                t1.join()
                t2.join()

            self.assertEqual(errors, [])
            st = model_manager.get_status()
            self.assertEqual(model_manager.is_loaded, st["loaded"])
            self.assertTrue(st["loaded"])
            self.assertIn(st["path"], (m1, m2))

    def test_load_model_does_not_mutate_cached_hardware_and_uses_2048_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = os.path.join(tmp, "big.gguf")
            with open(m, "wb") as f:
                f.write(b"GGUF")

            gpu0 = GPUDevice(
                index=0, llama_index=0, name="GPU0", gpu_type="discrete",
                vram_total_mb=4000, vram_free_mb=3500, backend="vulkan", usable_for_llama=True,
            )
            gpu1 = GPUDevice(
                index=1, llama_index=1, name="GPU1", gpu_type="discrete",
                vram_total_mb=2000, vram_free_mb=1800, backend="vulkan", usable_for_llama=True,
            )
            hw = HardwareProfile(
                cpu_physical_cores=4,
                cpu_total_cores=8,
                recommended_threads=4,
                recommended_threads_batch=6,
                ram_total_mb=16384,
                ram_available_mb=10000,
                gpu_backend="vulkan",
                gpu_name="GPU0",
                gpu_index=0,
                vram_total_mb=4000,
                vram_free_mb=3500,
                multi_gpu=True,
                usable_gpus=[gpu0, gpu1],
                all_gpus=[dataclasses.asdict(gpu0), dataclasses.asdict(gpu1)],
                tensor_split=[0.6, 0.4],
            )
            model_manager._hardware = hw
            model_manager._hardware_timestamp = time.time()

            fake_arch = {"arch": "llama", "block_count": 32, "context_length": 8192}
            fake_alloc = {
                "usable_gpus": [gpu1],
                "main_gpu": 1,
                "tensor_split": [0.0, 1.0],
                "split_mode": "none",
                "total_vram_mb": 1800,
                "decision_reasoning": "mocked exclusion",
                "excluded_gpus": ["GPU0"],
                "benchmarks": [],
            }

            def only_2048_cpu(**kw):
                if kw.get("n_gpu_layers", 0) != 0 or kw.get("n_ctx", 0) > 2048:
                    raise MemoryError("OOM above 2048 CPU")
                return _DummyLlama(**kw)

            with patch("backend.model_manager.get_model_architecture", return_value=fake_arch), \
                 patch("backend.benchmark.benchmark_all_gpus", return_value=[]), \
                 patch("backend.benchmark.decide_gpu_allocation", return_value=fake_alloc), \
                 patch("llama_cpp.Llama", side_effect=only_2048_cpu):
                info = model_manager.load_model(m)

            self.assertEqual(info.n_ctx, 2048)
            self.assertEqual(info.n_gpu_layers, 0)
            cached = model_manager.get_hardware_info()
            self.assertEqual(cached["usable_gpu_count"], 2)
            self.assertEqual(cached["gpu_index"], 0)

    def test_clip_mmproj_rejected_before_unloading_active_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            llm_path = os.path.join(tmp, "main.gguf")
            mmproj_path = os.path.join(tmp, "mmproj-model.gguf")
            for p in (llm_path, mmproj_path):
                with open(p, "wb") as f:
                    f.write(b"GGUF")

            hw = HardwareProfile(cpu_physical_cores=4, cpu_total_cores=8, ram_total_mb=16384, ram_available_mb=12000, gpu_backend="none")
            with patch.object(ChatModelManager, "detect_hardware", return_value=hw), \
                 patch("backend.model_manager.get_model_architecture", return_value={"arch": "qwen2", "block_count": 16, "context_length": 4096}), \
                 patch("llama_cpp.Llama", side_effect=lambda **kw: _DummyLlama(**kw)):
                model_manager.load_model(llm_path)
                self.assertTrue(model_manager.is_loaded)

            with patch("backend.model_manager.get_model_architecture", return_value={"arch": "clip", "block_count": 0, "embedding_length": 0}):
                with self.assertRaises(ValueError) as ctx:
                    model_manager.load_model(mmproj_path)
            self.assertIn("vision projector", str(ctx.exception))
            self.assertTrue(model_manager.is_loaded)


class TestRouteAndWebsocketResilience(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._orig_db = db_mod.DB_PATH
        db_mod.DB_PATH = os.path.join(self._tmpdir.name, "err_test.db")

    def tearDown(self):
        db_mod.DB_PATH = self._orig_db
        self._tmpdir.cleanup()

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

        async def slow_stream(**kwargs):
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
                    self.assertEqual(f1["conversation"]["temperature"], 0.7)

                    ws.send_text("corrupt frame")
                    frames = []
                    while True:
                        f = ws.receive_json()
                        frames.append(f)
                        if f["type"] in ("done", "error", "cancelled"):
                            break
                    self.assertEqual(frames[-1]["type"], "done")
                    self.assertEqual(frames[-1]["full_content"], "OK")

    def test_discovery_upstream_errors_and_hardware_force_refresh(self):
        with TestClient(app) as client:
            with patch("backend.routes.discovery.hf_api.list_models", side_effect=ConnectionError("dns fail")):
                r_search = client.get("/api/search?q=uncached_network_probe")
                self.assertEqual(r_search.status_code, 502)

            err_404 = RuntimeError("Repository Not Found")
            err_404.response = SimpleNamespace(status_code=404)
            with patch("backend.routes.discovery.hf_api.model_info", side_effect=err_404):
                r_missing = client.get("/api/model/nobody/does-not-exist-xyz")
                self.assertEqual(r_missing.status_code, 404)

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


if __name__ == "__main__":
    unittest.main()
