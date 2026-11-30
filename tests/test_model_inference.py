"""Tests for GGUF metadata/KV math, zero-poll InferenceEngine, and ChatModelManager hardening."""

import dataclasses
import os
import tempfile
import threading
import time
import unittest
from contextlib import aclosing
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.gguf_meta import (
    estimate_fit_layers,
    estimate_kv_cache_mb,
    get_model_architecture,
    read_gguf_metadata,
)
from backend.hardware import GPUDevice, HardwareProfile
from backend.inference import THINKING_SENTINEL, InferenceEngine
from backend.main import app
from backend.model_manager import ChatModelManager, model_manager
from tests.helpers import IsolatedDBTestCase

RUN_LIVE_TESTS = os.environ.get("HIVE_LIVE_TESTS") == "1"


class _FakeStreamModel:
    def __init__(self, delay: float = 0.0, count: int = 5):
        self.delay = delay
        self.count = count

    def create_chat_completion(self, **kwargs):
        del kwargs
        for i in range(self.count):
            if self.delay:
                time.sleep(self.delay)
            yield {"choices": [{"delta": {"content": f"tok{i} "}}]}


class _DummyLlama:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self._ctx = kwargs.get("n_ctx", 2048)

    def n_ctx(self):
        return self._ctx

    def close(self):
        pass


class TestGGUFMeta(unittest.TestCase):
    MODEL_PATH = os.path.join("models", "Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf")

    def test_kv_cache_and_layer_fit_math(self):
        arch = {
            "block_count": 32,
            "head_count_kv": 4,
            "key_length": 256,
            "value_length": 256,
            "shared_kv_layers": 12,
            "sliding_window": 512,
            "sliding_window_pattern": [True, False] * 16,
        }
        kv_f16 = estimate_kv_cache_mb(arch, 4096, kv_dtype="f16", swa_full=False)
        kv_q8 = estimate_kv_cache_mb(arch, 4096, kv_dtype="q8_0", swa_full=False)
        self.assertGreater(kv_f16, kv_q8)

        self.assertEqual(estimate_fit_layers(1500.0, 4096, arch, n_ctx=4096, compute_mb=350), -1)
        partial = estimate_fit_layers(5000.0, 3000, arch, n_ctx=4096, compute_mb=350)
        self.assertGreater(partial, 0)
        self.assertLess(partial, 32)
        self.assertEqual(estimate_fit_layers(5000.0, 300, arch, n_ctx=4096, compute_mb=350, min_layers=2), 2)

    @unittest.skipUnless(RUN_LIVE_TESTS, "Set HIVE_LIVE_TESTS=1 to benchmark local 5GB GGUF header read")
    def test_fast_header_parse_and_gemma4_kv_math(self):
        if not os.path.isfile(self.MODEL_PATH):
            self.skipTest("Local Gemma-4 GGUF not present")

        t0 = time.perf_counter()
        meta = read_gguf_metadata(self.MODEL_PATH, skip_large_arrays=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        arch = get_model_architecture(self.MODEL_PATH)

        self.assertLess(elapsed_ms, 250.0, f"Metadata read too slow: {elapsed_ms:.1f}ms")
        self.assertEqual(arch["arch"], "gemma4")
        self.assertEqual(arch["key_length"], 512)
        self.assertEqual(arch["shared_kv_layers"], 18)
        self.assertEqual(arch["sliding_window"], 512)
        self.assertTrue(arch["has_chat_template"])
        self.assertEqual(arch["sampling_top_k"], 64)
        self.assertIn("general.architecture", meta)


class TestInferenceEngine(unittest.IsolatedAsyncioTestCase):
    async def test_rapid_streaming_low_latency(self):
        engine = InferenceEngine()
        model = _FakeStreamModel(delay=0.0, count=20)
        tokens = []
        t0 = time.perf_counter()
        async for chunk in engine.agenerate_stream(model, [{"role": "user", "content": "hi"}]):
            tokens.append(chunk)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        self.assertEqual(tokens[0], THINKING_SENTINEL)
        self.assertEqual(len(tokens), 21)
        self.assertLess(elapsed_ms, 200.0, f"Bridge added unexpected latency: {elapsed_ms:.1f}ms")
        self.assertTrue(engine.wait_until_idle(timeout=1.0))

    async def test_early_consumer_exit_cancels_cleanly(self):
        engine = InferenceEngine()
        model = _FakeStreamModel(delay=0.02, count=50)
        got = []
        t0 = time.perf_counter()
        async with aclosing(engine.agenerate_stream(model, [{"role": "user", "content": "hi"}])) as stream:
            async for chunk in stream:
                got.append(chunk)
                if len(got) >= 3:
                    break
        self.assertTrue(engine.wait_until_idle(timeout=1.0))
        self.assertLess(time.perf_counter() - t0, 0.4)

    async def test_per_generation_cancel_isolation_and_immediate_wakeup(self):
        engine = InferenceEngine()

        class _SlowFirstChunkModel:
            def __init__(self, release_ev: threading.Event):
                self.release_ev = release_ev

            def create_chat_completion(self, **kwargs):
                del kwargs
                self.release_ev.wait(timeout=3.0)
                yield {"choices": [{"delta": {"content": "late"}}]}

        release_ev = threading.Event()
        slow_model = _SlowFirstChunkModel(release_ev)

        async def _consume_and_cancel():
            got = []
            async for chunk in engine.agenerate_stream(slow_model, [{"role": "user", "content": "hi"}]):
                got.append(chunk)
                if chunk == THINKING_SENTINEL:
                    engine.cancel_generation()
            return got

        t0 = time.perf_counter()
        got = await _consume_and_cancel()
        elapsed = time.perf_counter() - t0
        release_ev.set()
        self.assertEqual(got, [THINKING_SENTINEL])
        self.assertLess(elapsed, 0.5, "Cancel should wake agenerate_stream immediately")

        class _FastModel:
            def create_chat_completion(self, **kwargs):
                del kwargs
                yield {"choices": [{"delta": {"content": "fresh"}}]}

        self.assertTrue(engine.wait_until_idle(timeout=2.0))
        got2 = [c async for c in engine.agenerate_stream(_FastModel(), [{"role": "user", "content": "hi"}])]
        self.assertEqual(got2, [THINKING_SENTINEL, "fresh"])


class TestModelManagerHardening(IsolatedDBTestCase):
    def setUp(self):
        super().setUp()
        model_manager.unload_model()
        model_manager._hardware = HardwareProfile()
        model_manager._hardware_timestamp = 0.0

    def tearDown(self):
        model_manager.unload_model()
        model_manager._hardware = HardwareProfile()
        model_manager._hardware_timestamp = 0.0
        super().tearDown()

    def test_failed_load_after_loaded_model_resets_state_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            valid_a = os.path.join(tmp, "a.gguf")
            valid_b = os.path.join(tmp, "b.gguf")
            for p in (valid_a, valid_b):
                with open(p, "wb") as f:
                    f.write(b"GGUF")

            hw = HardwareProfile(
                cpu_physical_cores=4, cpu_total_cores=8,
                recommended_threads=4, recommended_threads_batch=6,
                ram_total_mb=16384, ram_available_mb=12000, gpu_backend="none",
            )
            fake_arch = {"arch": "qwen2", "block_count": 24, "context_length": 8192}

            with patch.object(ChatModelManager, "detect_hardware", return_value=hw), \
                 patch("backend.model_manager.get_model_architecture", return_value=fake_arch), \
                 patch("llama_cpp.Llama", side_effect=lambda **kw: _DummyLlama(**kw)):
                info = model_manager.load_model(valid_a)
                self.assertTrue(info.loaded)
                self.assertTrue(model_manager.is_loaded)

            class _BrokenNCtxLlama(_DummyLlama):
                def n_ctx(self):
                    raise RuntimeError("corrupt model state")

            with patch.object(ChatModelManager, "detect_hardware", return_value=hw), \
                 patch("backend.model_manager.get_model_architecture", return_value=fake_arch), \
                 patch("llama_cpp.Llama", side_effect=lambda **kw: _BrokenNCtxLlama(**kw)):
                with self.assertRaises(RuntimeError):
                    model_manager.load_model(valid_b)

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
                cpu_physical_cores=4, cpu_total_cores=8,
                recommended_threads=4, recommended_threads_batch=6,
                ram_total_mb=16384, ram_available_mb=12000, gpu_backend="none",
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
                cpu_physical_cores=4, cpu_total_cores=8,
                recommended_threads=4, recommended_threads_batch=6,
                ram_total_mb=16384, ram_available_mb=10000,
                gpu_backend="vulkan", gpu_name="GPU0", gpu_index=0,
                vram_total_mb=4000, vram_free_mb=3500,
                multi_gpu=True, usable_gpus=[gpu0, gpu1],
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
                "total_vram_mb": 1800,
                "decision_reasoning": "mocked exclusion",
                "excluded_gpus": ["GPU0"],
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

    @unittest.skipUnless(RUN_LIVE_TESTS, "Set HIVE_LIVE_TESTS=1 to load local 5GB GGUF on GPU")
    def test_auto_tuned_gpu_load_stream_and_unload(self):
        model_path = TestGGUFMeta.MODEL_PATH
        if not os.path.isfile(model_path):
            self.skipTest("Local Gemma-4 GGUF not present")

        info = model_manager.load_model(model_path)
        try:
            self.assertTrue(info.loaded)
            self.assertNotEqual(info.n_gpu_layers, 0)
            self.assertEqual(info.main_gpu, 0)
            self.assertGreaterEqual(info.n_ctx, 2048)
            self.assertGreater(model_manager.count_tokens("Hello world, testing exact tokenizer!"), 1)

            chunks = list(
                model_manager.generate_stream(
                    [{"role": "user", "content": "Reply with OK."}],
                    max_tokens=12,
                    temperature=0.1,
                )
            )
            self.assertEqual(chunks[0], THINKING_SENTINEL)
            self.assertGreater(len(chunks), 1)
        finally:
            model_manager.unload_model()
            self.assertFalse(model_manager.is_loaded)


if __name__ == "__main__":
    unittest.main()
