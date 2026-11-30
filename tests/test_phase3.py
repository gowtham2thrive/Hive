import asyncio
import os
import time
import unittest
from contextlib import aclosing

from backend.gguf_meta import (
    estimate_kv_cache_mb,
    get_model_architecture,
    read_gguf_metadata,
)
from backend.inference import THINKING_SENTINEL, InferenceEngine
from backend.model_manager import model_manager


class FakeModel:
    def __init__(self, delay: float = 0.0, count: int = 5):
        self.delay = delay
        self.count = count

    def create_chat_completion(self, **kwargs):
        for i in range(self.count):
            if self.delay:
                time.sleep(self.delay)
            yield {"choices": [{"delta": {"content": f"tok{i} "}}]}


class TestGGUFMetaOptimized(unittest.TestCase):
    MODEL_PATH = os.path.join("models", "Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf")

    def test_fast_header_parse_and_gemma4_kv_math(self):
        if not os.path.isfile(self.MODEL_PATH):
            self.skipTest("Local Gemma-4 GGUF not present")

        t0 = time.perf_counter()
        meta = read_gguf_metadata(self.MODEL_PATH, skip_large_arrays=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        arch = get_model_architecture(self.MODEL_PATH)

        print(f"[GGUF Bench] skip_large_arrays=True took {elapsed_ms:.2f} ms (was ~392 ms)")
        self.assertLess(elapsed_ms, 150.0, f"Metadata read too slow: {elapsed_ms:.1f}ms")
        self.assertEqual(arch["arch"], "gemma4")
        self.assertEqual(arch["key_length"], 512)
        self.assertEqual(arch["shared_kv_layers"], 18)
        self.assertEqual(arch["sliding_window"], 512)
        self.assertTrue(arch["has_chat_template"])
        self.assertEqual(arch["sampling_top_k"], 64)

        kv_f16 = estimate_kv_cache_mb(arch, 2048, kv_dtype="f16", swa_full=False)
        kv_q8 = estimate_kv_cache_mb(arch, 2048, kv_dtype="q8_0", swa_full=False)
        self.assertLess(kv_q8, kv_f16)
        self.assertLess(kv_q8, 40.0)
        self.assertIn("general.architecture", meta)


class TestInferenceZeroPoll(unittest.IsolatedAsyncioTestCase):
    async def test_rapid_streaming_low_latency(self):
        engine = InferenceEngine()
        model = FakeModel(delay=0.0, count=20)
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
        model = FakeModel(delay=0.02, count=50)
        got = []
        t0 = time.perf_counter()
        async with aclosing(engine.agenerate_stream(model, [{"role": "user", "content": "hi"}])) as stream:
            async for chunk in stream:
                got.append(chunk)
                if len(got) >= 3:
                    break
        self.assertTrue(engine.wait_until_idle(timeout=1.0))
        self.assertLess(time.perf_counter() - t0, 0.4)


class TestModelManagerLive(unittest.TestCase):
    MODEL_PATH = os.path.join("models", "Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf")

    def test_auto_tuned_gpu_load_stream_and_unload(self):
        if not os.path.isfile(self.MODEL_PATH):
            self.skipTest("Local Gemma-4 GGUF not present")

        info = model_manager.load_model(self.MODEL_PATH)
        try:
            self.assertTrue(info.loaded)
            self.assertNotEqual(info.n_gpu_layers, 0, "Expected GPU offload on Arc A530M")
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
            print(f"[Live Load] layers={info.n_gpu_layers}, n_ctx={info.n_ctx}, kv={info.kv_dtype}, fa={info.flash_attn}, stats={model_manager.last_generation_stats()}")
        finally:
            model_manager.unload_model()
            self.assertFalse(model_manager.is_loaded)


if __name__ == "__main__":
    unittest.main()
