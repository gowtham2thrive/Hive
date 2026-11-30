"""
benchmark.py — GGML-aligned multi-GPU performance benchmarking and tensor_split allocation.
"""

import gc
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass

from backend.config import BACKEND_DIR, logger
from backend.gguf_meta import estimate_kv_cache_per_token, get_model_architecture
from backend.hardware import GPUDevice

CACHE_FILE = os.path.join(BACKEND_DIR, ".gpu_benchmarks.json")
BENCHMARK_VERSION = 3

BENCHMARK_PROMPT = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Explain what a neural network is in one short paragraph."},
]
BENCHMARK_MAX_TOKENS = 16
TRANSFER_OVERHEAD_MS_PER_TOKEN = 3.0


@dataclass
class GPUBenchmarkResult:
    gpu_name: str
    llama_index: int
    backend: str
    prompt_eval_tps: float
    generation_tps: float
    load_time_sec: float
    success: bool = True
    error: str = ""


def _cache_key(model_path: str, gpu_name: str, llama_index: int) -> str:
    try:
        file_size = os.path.getsize(model_path)
    except OSError:
        file_size = 0
    file_name = os.path.basename(model_path)
    raw = f"v{BENCHMARK_VERSION}:{file_name}:{file_size}:{gpu_name}:idx{llama_index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def load_cache() -> dict:
    if os.path.isfile(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def save_cache(cache: dict) -> None:
    try:
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2)
    except OSError:
        pass


def _estimate_benchmark_layers(model_path: str, gpu_vram_mb: int) -> int:
    """Estimate safe layer count for benchmarking using real GGUF block_count."""
    if gpu_vram_mb <= 0:
        return -1

    try:
        file_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    except OSError:
        return 8

    arch = get_model_architecture(model_path)
    block_count = arch.get("block_count", 0) or 32
    kv_per_tok = estimate_kv_cache_per_token(arch, kv_dtype="f16")
    kv_mb = (kv_per_tok * 512) / (1024 * 1024) if kv_per_tok > 0 else 64
    compute_margin_mb = 350

    budget_mb = gpu_vram_mb - kv_mb - compute_margin_mb
    if budget_mb <= 0:
        return 2
    if budget_mb >= file_size_mb * 1.05:
        return -1

    per_layer_mb = file_size_mb / (block_count + 2)
    if per_layer_mb <= 0:
        return 8
    return max(2, min(block_count, int(budget_mb / per_layer_mb)))


def benchmark_single_gpu(
    model_path: str,
    gpu: GPUDevice,
    n_threads: int = 4,
) -> GPUBenchmarkResult:
    """Benchmark a single GPU isolated via LLAMA_SPLIT_MODE_NONE."""
    from llama_cpp import Llama, llama_cpp as lc

    llama_idx = gpu.llama_index if gpu.llama_index is not None else 0
    result = GPUBenchmarkResult(
        gpu_name=gpu.name,
        llama_index=llama_idx,
        backend=gpu.backend,
        prompt_eval_tps=0.0,
        generation_tps=0.0,
        load_time_sec=0.0,
    )

    model = None
    try:
        bench_layers = _estimate_benchmark_layers(model_path, gpu.vram_free_mb)
        load_start = time.perf_counter()
        model = Llama(
            model_path=model_path,
            n_ctx=512,
            n_gpu_layers=bench_layers,
            n_threads=n_threads,
            n_threads_batch=n_threads,
            n_batch=256,
            n_ubatch=256,
            split_mode=lc.LLAMA_SPLIT_MODE_NONE,
            main_gpu=llama_idx,
            verbose=False,
        )
        result.load_time_sec = time.perf_counter() - load_start

        gen_start = time.perf_counter()
        output = model.create_chat_completion(
            messages=BENCHMARK_PROMPT,
            max_tokens=BENCHMARK_MAX_TOKENS,
            temperature=0.1,
        )
        gen_duration = time.perf_counter() - gen_start

        usage = output.get("usage", {})
        tokens_generated = usage.get("completion_tokens") or max(
            1, len(output.get("choices", [{}])[0].get("message", {}).get("content", "")) // 4
        )
        if gen_duration > 0 and tokens_generated > 0:
            result.generation_tps = tokens_generated / gen_duration

    except Exception as exc:
        result.success = False
        result.error = str(exc)
    finally:
        if model is not None:
            del model
            gc.collect()

    return result


def benchmark_all_gpus(
    model_path: str,
    gpus: list[GPUDevice],
    n_threads: int = 4,
) -> list[GPUBenchmarkResult]:
    """Benchmark all llama-usable GPUs, reading cached measurements when available."""
    usable = [g for g in gpus if g.usable_for_llama and g.llama_index is not None]
    if not usable:
        return []

    cache = load_cache()
    results = []
    cache_updated = False

    for gpu in usable:
        assert gpu.llama_index is not None
        key = _cache_key(model_path, gpu.name, gpu.llama_index)
        if key in cache and isinstance(cache[key], dict):
            try:
                cached = GPUBenchmarkResult(**cache[key])
                gpu.benchmark_cached = True
                gpu.benchmark_tps = cached.generation_tps
                results.append(cached)
                continue
            except TypeError:
                pass

        logger.info("Benchmarking GPU llama_index=%d (%s)...", gpu.llama_index, gpu.name)
        res = benchmark_single_gpu(model_path, gpu, n_threads=n_threads)
        results.append(res)

        if res.success:
            cache[key] = asdict(res)
            cache_updated = True
            gpu.benchmark_tps = res.generation_tps
            logger.info("  -> %s: %.1f tok/s (load %.2fs)", gpu.name, res.generation_tps, res.load_time_sec)
        else:
            logger.warning("  -> %s: benchmark failed (%s)", gpu.name, res.error)

    if cache_updated:
        save_cache(cache)

    return results


def decide_gpu_allocation(
    benchmark_results: list[GPUBenchmarkResult],
    gpus: list[GPUDevice],
) -> dict:
    """Compute optimal GPU set, main_gpu, and llama-aligned tensor_split."""
    successful = [r for r in benchmark_results if r.success and r.generation_tps > 0]
    if not successful:
        return {
            "usable_gpus": [],
            "tensor_split": [],
            "main_gpu": 0,
            "excluded_gpus": [r.gpu_name for r in benchmark_results],
            "total_vram_mb": 0,
            "decision_reasoning": "No GPUs passed benchmarking; falling back to CPU.",
        }

    successful.sort(key=lambda r: r.generation_tps, reverse=True)
    fastest = successful[0]
    chosen = [fastest]
    excluded = []
    reasoning = [f"Fastest GPU: {fastest.gpu_name} ({fastest.generation_tps:.1f} tok/s)"]

    for cand in successful[1:]:
        current_speed = sum(r.generation_tps for r in chosen)
        new_speed = current_speed + cand.generation_tps
        time_saved_ms = ((1.0 / current_speed) - (1.0 / new_speed)) * 1000.0
        ratio = cand.generation_tps / fastest.generation_tps if fastest.generation_tps > 0 else 0.0

        if time_saved_ms > TRANSFER_OVERHEAD_MS_PER_TOKEN:
            chosen.append(cand)
            reasoning.append(
                f"[+] {cand.gpu_name}: {cand.generation_tps:.1f} tok/s ({ratio:.0%}) "
                f"saves {time_saved_ms:.1f}ms/tok"
            )
        else:
            excluded.append(cand)
            reasoning.append(
                f"[-] {cand.gpu_name}: {cand.generation_tps:.1f} tok/s ({ratio:.0%}) "
                f"excluded (saves {time_saved_ms:.1f}ms/tok <= {TRANSFER_OVERHEAD_MS_PER_TOKEN}ms overhead)"
            )

    usable_llama_gpus = [g for g in gpus if g.usable_for_llama and g.llama_index is not None]
    max_idx = max((g.llama_index for g in usable_llama_gpus if g.llama_index is not None), default=0)
    tensor_split = [0.0] * (max_idx + 1)

    total_speed = sum(r.generation_tps for r in chosen)
    for r in chosen:
        if 0 <= r.llama_index <= max_idx:
            tensor_split[r.llama_index] = r.generation_tps / total_speed if total_speed > 0 else 1.0 / len(chosen)

    usable_devices = []
    for r in chosen:
        dev = next((g for g in usable_llama_gpus if g.llama_index == r.llama_index), None)
        if dev is not None:
            dev.benchmark_tps = r.generation_tps
            usable_devices.append(dev)

    return {
        "usable_gpus": usable_devices,
        "tensor_split": tensor_split,
        "main_gpu": fastest.llama_index,
        "excluded_gpus": [r.gpu_name for r in excluded],
        "total_vram_mb": sum(g.vram_free_mb for g in usable_devices),
        "decision_reasoning": "\n".join(reasoning),
    }
