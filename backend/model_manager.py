"""
model_manager.py — Slim, VRAM/KV-aware GGUF model lifecycle manager.

Delegates hardware probing to hardware.py, multi-GPU selection to benchmark.py,
GGUF metadata & KV math to gguf_meta.py, and token streaming to inference.py.
"""

import gc
import os
import time
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING, Optional

from backend.config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    HARDWARE_CACHE_TTL,
    MAX_PRACTICAL_CTX,
    REPEAT_PENALTY,
    logger,
)
from backend.gguf_meta import (
    estimate_kv_cache_mb,
    get_model_architecture,
)
from backend.hardware import (
    HardwareProfile,
    detect_hardware,
    verify_gpu_support,
)
from backend.inference import THINKING_SENTINEL, InferenceEngine

if TYPE_CHECKING:
    from llama_cpp import Llama


@dataclass
class ModelInfo:
    """Metadata and active performance parameters for the loaded model."""

    path: str = ""
    filename: str = ""
    size_mb: float = 0.0
    arch: str = ""
    n_ctx: int = 0
    n_gpu_layers: int = 0
    gpu_backend: str = "none"
    loaded: bool = False
    load_time_sec: float = 0.0
    n_threads: int = 1
    n_threads_batch: int = 1
    n_batch: int = 512
    n_ubatch: int = 256
    flash_attn: bool = False
    kv_dtype: str = "f16"
    swa_full: bool = False
    use_mmap: bool = True
    use_mlock: bool = False
    main_gpu: int = 0
    split_mode: str = "none"


class ChatModelManager:
    """Singleton manager for loading/unloading GGUF models and delegating inference."""

    _instance = None
    _lock = Lock()
    _HARDWARE_TTL_SEC = HARDWARE_CACHE_TTL
    THINKING_SENTINEL = THINKING_SENTINEL

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        import threading

        self._model: Optional["Llama"] = None
        self._info = ModelInfo()
        self._hardware = HardwareProfile()
        self._hardware_timestamp: float = 0.0
        self._load_lock = threading.RLock()
        self._hardware_lock = threading.RLock()
        self._engine = InferenceEngine()
        self._arch_info: dict = {}
        self._initialized = True

    @staticmethod
    def detect_hardware() -> HardwareProfile:
        return detect_hardware()

    @staticmethod
    def verify_gpu_support() -> dict:
        return verify_gpu_support()

    @staticmethod
    def _compute_buffer_reserve_mb(n_ubatch: int) -> int:
        # Vulkan/CUDA compute scratch scales with physical batch size (verified ~261 MiB @ 256, ~538 MiB @ 512)
        return max(260, min(650, int(180 + n_ubatch * 0.55)))

    def _effective_vram_mb(self, profile: HardwareProfile) -> int:
        if profile.usable_gpus:
            return profile.total_vram_free_mb or profile.vram_free_mb
        return profile.vram_free_mb

    def _calculate_gpu_layers(
        self,
        file_size_mb: float,
        profile: HardwareProfile,
        arch_info: dict,
        n_ctx: int,
        kv_dtype: str,
        swa_full: bool,
        n_ubatch: int,
    ) -> int:
        if profile.gpu_backend in ("none", "intel_no_oneapi") or not profile.usable_gpus:
            return 0

        vram_free = self._effective_vram_mb(profile)
        if vram_free == 0:
            return -1

        block_count = arch_info.get("block_count", 0)
        if block_count == 0:
            needed = file_size_mb * 1.2 + self._compute_buffer_reserve_mb(n_ubatch)
            if vram_free >= needed:
                return -1
            return max(1, int(32 * (vram_free / needed)))

        kv_mb = estimate_kv_cache_mb(arch_info, n_ctx=n_ctx, kv_dtype=kv_dtype, swa_full=swa_full)
        compute_mb = self._compute_buffer_reserve_mb(n_ubatch)
        per_layer_mb = file_size_mb / (block_count + 2) if file_size_mb > 0 else 0.0
        if per_layer_mb <= 0:
            return -1

        available_for_weights = vram_free - kv_mb - compute_mb
        if available_for_weights <= per_layer_mb:
            return 0

        layers_that_fit = int(available_for_weights / per_layer_mb)
        if layers_that_fit >= block_count:
            return -1

        min_useful = max(1, block_count // 20)
        return 0 if layers_that_fit < min_useful else layers_that_fit

    def _calculate_optimal_context(
        self,
        file_size_mb: float,
        profile: HardwareProfile,
        arch_info: dict,
        n_gpu_layers: int,
        kv_dtype: str,
        swa_full: bool,
        n_ubatch: int,
    ) -> int:
        native_ctx = arch_info.get("context_length", 0)
        if native_ctx <= 0:
            return 4096

        native_ctx = min(native_ctx, MAX_PRACTICAL_CTX)
        block_count = arch_info.get("block_count", 0) or 1
        vram_free = self._effective_vram_mb(profile)
        compute_mb = self._compute_buffer_reserve_mb(n_ubatch)

        # Evaluate candidate standard context sizes from largest down to 512
        candidates = [c for c in (32768, 16384, 8192, 4096, 2048, 1024, 512) if c <= native_ctx]
        if native_ctx not in candidates:
            candidates.insert(0, native_ctx)
        candidates = sorted(set(candidates), reverse=True)

        for ctx in candidates:
            kv_mb = estimate_kv_cache_mb(arch_info, n_ctx=ctx, kv_dtype=kv_dtype, swa_full=swa_full)
            if kv_mb <= 0:
                return min(native_ctx, 4096)

            if n_gpu_layers == 0:
                ram_avail = max(0, profile.ram_available_mb - 3072 - file_size_mb)
                if kv_mb <= ram_avail:
                    return ctx
            elif n_gpu_layers == -1 or n_gpu_layers >= block_count:
                if vram_free == 0:
                    return min(native_ctx, 4096)
                vram_avail = max(0, vram_free - compute_mb - file_size_mb)
                if kv_mb <= vram_avail:
                    return ctx
            else:
                denom = block_count + 2
                gpu_frac = min(1.0, n_gpu_layers / denom)
                cpu_frac = 1.0 - gpu_frac
                vram_avail = max(0, vram_free - compute_mb - file_size_mb * gpu_frac) if vram_free > 0 else 0
                ram_avail = max(0, profile.ram_available_mb - 3072 - file_size_mb * cpu_frac)
                if (kv_mb * gpu_frac) <= vram_avail and (kv_mb * cpu_frac) <= ram_avail:
                    return ctx

        return 512

    def _choose_kv_dtype(
        self,
        file_size_mb: float,
        profile: HardwareProfile,
        arch_info: dict,
        flash_attn: bool,
        swa_full: bool,
        n_ubatch: int,
    ) -> str:
        """Use q8_0 KV cache when flash_attn is available and VRAM is tight or model is large."""
        if not flash_attn:
            return "f16"
        vram_free = self._effective_vram_mb(profile)
        if vram_free <= 0:
            return "f16"

        # If model + f16 8K KV leaves tight VRAM (<25% margin), enable q8_0 KV cache
        f16_kv_8k = estimate_kv_cache_mb(arch_info, 8192, kv_dtype="f16", swa_full=swa_full)
        compute_mb = self._compute_buffer_reserve_mb(n_ubatch)
        if file_size_mb + f16_kv_8k + compute_mb > vram_free * 0.85:
            return "q8_0"
        return "f16"

    def load_model(self, model_path: str) -> ModelInfo:
        """Load a GGUF model with GGML-accurate device mapping and KV-quantized auto-tuning."""
        with self._load_lock:
            return self._load_model_unlocked(model_path)

    def _load_model_unlocked(self, model_path: str) -> ModelInfo:
        import copy
        from llama_cpp import Llama, llama_cpp as lc

        model_path = (model_path or "").strip()
        if not model_path:
            raise ValueError("Model path is required.")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not model_path.lower().endswith(".gguf"):
            raise ValueError("Only .gguf model files are supported.")

        arch_info = get_model_architecture(model_path)
        arch_name = (arch_info.get("arch") or "").lower()
        if arch_name in ("clip", "mllama_vision") or (
            "mmproj" in os.path.basename(model_path).lower()
            and arch_info.get("block_count", 0) == 0
        ):
            raise ValueError(
                f"'{os.path.basename(model_path)}' is a vision projector (mmproj/clip), not a standalone chat model. "
                "Select the main LLM .gguf file instead."
            )

        self.unload_model()
        self._arch_info = arch_info

        with self._hardware_lock:
            if (
                time.time() - self._hardware_timestamp >= self._HARDWARE_TTL_SEC
                or self._hardware.cpu_physical_cores <= 0
            ):
                self._hardware = self.detect_hardware()
                self._hardware_timestamp = time.time()
            # Copy so per-model GPU exclusions/split tuning never mutate cached hardware state
            profile = copy.deepcopy(self._hardware)

        file_size_mb = os.path.getsize(model_path) / (1024 * 1024)

        # Multi-GPU benchmarking when >1 llama-usable GPU is active
        usable_llama = [g for g in profile.usable_gpus if g.llama_index is not None]
        if len(usable_llama) > 1:
            from backend.benchmark import benchmark_all_gpus, decide_gpu_allocation

            logger.info("%d llama-usable GPUs detected; benchmarking...", len(usable_llama))
            bench_results = benchmark_all_gpus(
                model_path=model_path,
                gpus=usable_llama,
                n_threads=profile.recommended_threads,
            )
            alloc = decide_gpu_allocation(bench_results, usable_llama)
            profile.usable_gpus = alloc["usable_gpus"]
            profile.tensor_split = alloc["tensor_split"]
            profile.total_vram_free_mb = alloc["total_vram_mb"]
            profile.gpu_index = alloc["main_gpu"]
            logger.info("GPU allocation:\n%s", alloc["decision_reasoning"])
        else:
            profile.tensor_split = []
            if usable_llama:
                profile.gpu_index = usable_llama[0].llama_index or 0
                profile.total_vram_free_mb = usable_llama[0].vram_free_mb

        opt_threads = profile.recommended_threads
        opt_threads_batch = profile.recommended_threads_batch
        opt_batch = profile.recommended_batch
        opt_ubatch = min(256, opt_batch)
        opt_flash = profile.flash_attn_supported
        opt_mmap = True
        opt_mlock = profile.ram_available_mb > (file_size_mb * 1.5 + 2048)
        has_swa = (arch_info.get("sliding_window", 0) or 0) > 0
        swa_full = False  # Always prefer memory-efficient bounded SWA when supported

        kv_dtype = self._choose_kv_dtype(
            file_size_mb, profile, arch_info, opt_flash, swa_full, opt_ubatch
        )

        # Iterative GPU layers <-> context convergence with a usable chat context floor
        min_chat_ctx = min(arch_info.get("context_length", 4096) or 4096, 4096)
        preliminary_ctx = min(arch_info.get("context_length", 4096) or 4096, MAX_PRACTICAL_CTX)
        n_ctx = max(min_chat_ctx, min(preliminary_ctx, 8192))
        n_gpu_layers = self._calculate_gpu_layers(
            file_size_mb, profile, arch_info, n_ctx, kv_dtype, swa_full, opt_ubatch
        )

        for _ in range(3):
            new_ctx = self._calculate_optimal_context(
                file_size_mb, profile, arch_info, n_gpu_layers, kv_dtype, swa_full, opt_ubatch
            )
            # Never squeeze context below min_chat_ctx just to pack 1-2 extra layers onto GPU
            new_ctx = max(new_ctx, min_chat_ctx)
            new_layers = self._calculate_gpu_layers(
                file_size_mb, profile, arch_info, new_ctx, kv_dtype, swa_full, opt_ubatch
            )
            if new_ctx == n_ctx and new_layers == n_gpu_layers:
                break
            n_ctx, n_gpu_layers = new_ctx, new_layers

        # Final context clamp if even 0-layer CPU mode cannot afford min_chat_ctx
        n_ctx = min(
            n_ctx,
            max(
                min_chat_ctx,
                self._calculate_optimal_context(
                    file_size_mb, profile, arch_info, n_gpu_layers, kv_dtype, swa_full, opt_ubatch
                ),
            ),
        )

        # If huge context forced 0 GPU layers, step context down to recover GPU offload
        if n_gpu_layers == 0 and profile.usable_gpus:
            for trial_ctx in (8192, 4096, 2048):
                trial_layers = self._calculate_gpu_layers(
                    file_size_mb, profile, arch_info, trial_ctx, kv_dtype, swa_full, opt_ubatch
                )
                if trial_layers != 0:
                    n_gpu_layers = trial_layers
                    n_ctx = trial_ctx
                    break

        if n_gpu_layers != 0 and not profile.gpu_offload_supported:
            live_check = self.verify_gpu_support()
            if not live_check.get("gpu_offload_supported", False):
                logger.warning("Installed llama_cpp lacks GPU offload; forcing CPU mode.")
                n_gpu_layers = 0
            else:
                profile.gpu_offload_supported = True
                profile.backend_mismatch = False

        # Build gradual VRAM-aware fallback sequence (avoids abrupt 50% cliff)
        reduced_ctx = max(512, min(n_ctx, max(2048, n_ctx // 2)))
        if n_gpu_layers == -1 or n_gpu_layers > 0:
            total_blocks = arch_info.get("block_count", 0) or 32
            base_layers = total_blocks if n_gpu_layers == -1 else n_gpu_layers
            attempts = [
                {"n_gpu_layers": n_gpu_layers, "n_ctx": n_ctx, "flash_attn": opt_flash, "kv_dtype": kv_dtype, "use_mlock": opt_mlock, "label": f"GPU({n_gpu_layers}), ctx={n_ctx}, kv={kv_dtype}"},
                {"n_gpu_layers": n_gpu_layers, "n_ctx": reduced_ctx, "flash_attn": opt_flash, "kv_dtype": kv_dtype, "use_mlock": False, "label": f"GPU({n_gpu_layers}), reduced ctx={reduced_ctx}"},
                {"n_gpu_layers": max(1, int(base_layers * 0.85)), "n_ctx": reduced_ctx, "flash_attn": opt_flash, "kv_dtype": kv_dtype, "use_mlock": False, "label": f"85% GPU, ctx={reduced_ctx}"},
                {"n_gpu_layers": max(1, int(base_layers * 0.60)), "n_ctx": reduced_ctx, "flash_attn": opt_flash, "kv_dtype": kv_dtype, "use_mlock": False, "label": f"60% GPU, ctx={reduced_ctx}"},
                {"n_gpu_layers": max(1, int(base_layers * 0.40)), "n_ctx": min(reduced_ctx, 4096), "flash_attn": False, "kv_dtype": "f16", "use_mlock": False, "label": "40% GPU safe f16"},
                {"n_gpu_layers": 0, "n_ctx": n_ctx, "flash_attn": False, "kv_dtype": "f16", "use_mlock": False, "label": f"CPU only, ctx={n_ctx}"},
                {"n_gpu_layers": 0, "n_ctx": 4096, "flash_attn": False, "kv_dtype": "f16", "use_mlock": False, "label": "CPU safe ctx=4096"},
                {"n_gpu_layers": 0, "n_ctx": 2048, "flash_attn": False, "kv_dtype": "f16", "use_mlock": False, "label": "CPU safe ctx=2048"},
            ]
        else:
            attempts = [
                {"n_gpu_layers": 0, "n_ctx": n_ctx, "flash_attn": False, "kv_dtype": "f16", "use_mlock": opt_mlock, "label": f"CPU, ctx={n_ctx}"},
                {"n_gpu_layers": 0, "n_ctx": 4096, "flash_attn": False, "kv_dtype": "f16", "use_mlock": False, "label": "CPU safe ctx=4096"},
                {"n_gpu_layers": 0, "n_ctx": 2048, "flash_attn": False, "kv_dtype": "f16", "use_mlock": False, "label": "CPU safe ctx=2048"},
            ]

        use_multi_split = len(profile.usable_gpus) > 1 and bool(profile.tensor_split)
        split_mode_name = "layer" if use_multi_split else "none"

        start_time = time.time()
        chosen_attempt = attempts[-1]
        for i, attempt in enumerate(attempts):
            try:
                logger.info("Attempting model load: %s", attempt["label"])
                kwargs: dict = dict(
                    model_path=model_path,
                    n_ctx=attempt["n_ctx"],
                    n_gpu_layers=attempt["n_gpu_layers"],
                    n_threads=opt_threads,
                    n_threads_batch=opt_threads_batch,
                    n_batch=opt_batch,
                    n_ubatch=opt_ubatch,
                    use_mmap=opt_mmap,
                    use_mlock=attempt["use_mlock"],
                    verbose=False,
                )

                if attempt["n_gpu_layers"] != 0:
                    kwargs["main_gpu"] = profile.gpu_index
                    if use_multi_split:
                        kwargs["split_mode"] = lc.LLAMA_SPLIT_MODE_LAYER
                        kwargs["tensor_split"] = profile.tensor_split
                    else:
                        kwargs["split_mode"] = lc.LLAMA_SPLIT_MODE_NONE

                if attempt["flash_attn"]:
                    kwargs["flash_attn"] = True
                if has_swa:
                    kwargs["swa_full"] = False
                if attempt["kv_dtype"] == "q8_0" and hasattr(lc, "GGML_TYPE_Q8_0"):
                    kwargs["type_k"] = lc.GGML_TYPE_Q8_0
                    kwargs["type_v"] = lc.GGML_TYPE_Q8_0

                try:
                    self._model = Llama(**kwargs)
                except TypeError:
                    # Older llama-cpp-python compatibility: strip newer optional kwargs
                    for opt_key in ("flash_attn", "type_k", "type_v", "swa_full", "n_ubatch", "n_threads_batch", "split_mode"):
                        kwargs.pop(opt_key, None)
                    attempt["flash_attn"] = False
                    attempt["kv_dtype"] = "f16"
                    self._model = Llama(**kwargs)

                chosen_attempt = attempt
                break
            except Exception as exc:
                logger.warning("Load attempt '%s' failed: %s", attempt["label"], exc)
                self._unload_model_unlocked()
                if i == len(attempts) - 1:
                    raise

        load_duration = time.time() - start_time
        try:
            actual_n_ctx = self._model.n_ctx()
        except Exception:
            self._unload_model_unlocked()
            raise

        self._info = ModelInfo(
            path=model_path,
            filename=os.path.basename(model_path),
            size_mb=round(file_size_mb, 1),
            arch=arch_info.get("arch", ""),
            n_ctx=actual_n_ctx,
            n_gpu_layers=chosen_attempt["n_gpu_layers"],
            gpu_backend="none" if chosen_attempt["n_gpu_layers"] == 0 else profile.gpu_backend,
            loaded=True,
            load_time_sec=round(load_duration, 2),
            n_threads=opt_threads,
            n_threads_batch=opt_threads_batch,
            n_batch=opt_batch,
            n_ubatch=opt_ubatch,
            flash_attn=chosen_attempt["flash_attn"],
            kv_dtype=chosen_attempt["kv_dtype"],
            swa_full=False,
            use_mmap=opt_mmap,
            use_mlock=chosen_attempt["use_mlock"],
            main_gpu=profile.gpu_index,
            split_mode="none" if chosen_attempt["n_gpu_layers"] == 0 else split_mode_name,
        )
        logger.info("Loaded %s in %.2fs (%s)", self._info.filename, load_duration, chosen_attempt["label"])
        return self._info

    def _unload_model_unlocked(self) -> None:
        self._engine.cancel_generation()
        self._engine.wait_until_idle(timeout=5.0)
        try:
            if self._model is not None:
                close_fn = getattr(self._model, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
                del self._model
        finally:
            self._model = None
            self._arch_info = {}
            self._info = ModelInfo()
            gc.collect()

    def unload_model(self) -> None:
        """Stop inference cleanly, wait for thread exit, and free VRAM/RAM."""
        with self._load_lock:
            self._unload_model_unlocked()

    def count_tokens(self, text: str) -> int:
        """Exact token count via loaded model tokenizer (safe fallback if unloaded)."""
        if not text:
            return 1
        with self._load_lock:
            model = self._model
            if model is None:
                return max(1, len(text) // 3)
            try:
                tokens = model.tokenize(text.encode("utf-8"), add_bos=False)
                return max(1, len(tokens))
            except Exception:
                return max(1, len(text) // 3)

    def cancel_generation(self) -> None:
        self._engine.cancel_generation()

    def last_generation_stats(self) -> dict:
        return self._engine.get_last_stats()

    def _effective_sampling(self, top_p: float, top_k: int) -> tuple[float, int]:
        arch_p = self._arch_info.get("sampling_top_p") or 0.0
        arch_k = self._arch_info.get("sampling_top_k") or 0
        eff_p = arch_p if 0.0 < arch_p <= 1.0 else top_p
        eff_k = arch_k if arch_k > 0 else top_k
        return eff_p, eff_k

    def generate_stream(
        self,
        messages: list[dict],
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
    ):
        model = self._model
        if model is None:
            raise RuntimeError("No model loaded. Load a model first.")
        eff_p, eff_k = self._effective_sampling(top_p, DEFAULT_TOP_K)
        return self._engine.generate_stream(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=eff_p,
            top_k=eff_k,
            repeat_penalty=REPEAT_PENALTY,
        )

    async def agenerate_stream(
        self,
        messages: list[dict],
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
    ):
        model = self._model
        if model is None:
            raise RuntimeError("No model loaded. Load a model first.")
        eff_p, eff_k = self._effective_sampling(top_p, DEFAULT_TOP_K)
        async for token in self._engine.agenerate_stream(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=eff_p,
            top_k=eff_k,
            repeat_penalty=REPEAT_PENALTY,
        ):
            yield token

    def get_status(self) -> dict:
        info = self._info
        return {
            "loaded": bool(self._model is not None and info.loaded),
            "filename": info.filename,
            "path": info.path,
            "size_mb": info.size_mb,
            "arch": info.arch,
            "n_ctx": info.n_ctx,
            "n_gpu_layers": info.n_gpu_layers,
            "gpu_backend": info.gpu_backend,
            "load_time_sec": info.load_time_sec,
            "n_threads": info.n_threads,
            "n_threads_batch": info.n_threads_batch,
            "n_batch": info.n_batch,
            "n_ubatch": info.n_ubatch,
            "flash_attn": info.flash_attn,
            "kv_dtype": info.kv_dtype,
            "use_mmap": info.use_mmap,
            "use_mlock": info.use_mlock,
            "main_gpu": info.main_gpu,
            "split_mode": info.split_mode,
        }

    def get_hardware_info(self, force: bool = False) -> dict:
        with self._hardware_lock:
            if (
                force
                or time.time() - self._hardware_timestamp >= self._HARDWARE_TTL_SEC
                or self._hardware.cpu_physical_cores <= 0
            ):
                self._hardware = self.detect_hardware()
                self._hardware_timestamp = time.time()

            p = self._hardware
            return {
                "cpu_physical_cores": p.cpu_physical_cores,
                "cpu_total_cores": p.cpu_total_cores,
                "recommended_threads": p.recommended_threads,
                "recommended_threads_batch": p.recommended_threads_batch,
                "ram_total_mb": p.ram_total_mb,
                "ram_available_mb": p.ram_available_mb,
                "gpu_backend": p.gpu_backend,
                "gpu_name": p.gpu_name,
                "gpu_index": p.gpu_index,
                "vram_total_mb": p.vram_total_mb,
                "vram_free_mb": p.vram_free_mb,
                "multi_gpu": p.multi_gpu,
                "multi_gpu_mode": p.multi_gpu_mode,
                "all_gpus": list(p.all_gpus),
                "usable_gpu_count": len(p.usable_gpus),
                "cuda_driver_version": p.cuda_driver_version,
                "backend_mismatch": p.backend_mismatch,
                "backend_mismatch_msg": p.backend_mismatch_msg,
                "flash_attn_supported": p.flash_attn_supported,
            }

    @property
    def is_loaded(self) -> bool:
        return bool(self._model is not None and self._info.loaded)

    @property
    def context_size(self) -> int:
        return self._info.n_ctx if self._info.loaded else 4096


model_manager = ChatModelManager()
