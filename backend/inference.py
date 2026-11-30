"""
inference.py — Dedicated streaming inference engine with deadlock-free zero-poll async bridge.

Key guarantees:
  1. Single-worker dedicated ThreadPoolExecutor prevents starving FastAPI's asyncio pool.
  2. Per-generation Event isolation ensures cancel_generation() never aborts a subsequent request.
  3. Producer writes to a bounded stdlib queue.Queue(128) and wakes the event loop
     via coalesced loop.call_soon_threadsafe(wake_event.set) — sub-ms token delivery,
     zero 50ms/100ms polling sleeps, zero leaked coroutines.
  4. wait_until_idle() lets unload_model() ensure C++ inference exits before freeing VRAM.
"""

import asyncio
import queue as _stdlib_queue
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from typing import TYPE_CHECKING, Generator, Optional

from backend.config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    REPEAT_PENALTY,
)

if TYPE_CHECKING:
    from llama_cpp import Llama

_inference_executor = ThreadPoolExecutor(
    max_workers=1,
    thread_name_prefix="hive-inference",
)

THINKING_SENTINEL = "\x00THINKING\x00"


class InferenceEngine:
    """Thread-safe streaming token generator with cancellation and perf telemetry."""

    _LOCK_TIMEOUT_SEC = 15

    def __init__(self):
        self._inference_lock = Lock()
        self._state_lock = Lock()
        self._active_cancel: Optional[Event] = None
        self._wake_targets: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []
        self._last_stats: dict = {}

    def cancel_generation(self) -> None:
        """Signal running inference to stop immediately and wake any waiting stream."""
        with self._state_lock:
            if self._active_cancel is not None:
                self._active_cancel.set()
            targets = list(self._wake_targets)
        for loop, wake_event in targets:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(wake_event.set)
            except RuntimeError:
                pass

    def wait_until_idle(self, timeout: float = 5.0) -> bool:
        """Wait for any in-flight inference to release the lock before unloading model."""
        acquired = self._inference_lock.acquire(timeout=timeout)
        if acquired:
            self._inference_lock.release()
            return True
        return False

    def get_last_stats(self) -> dict:
        return dict(self._last_stats)

    def generate_stream(
        self,
        model: Optional["Llama"],
        messages: list[dict],
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        top_k: int = DEFAULT_TOP_K,
        repeat_penalty: float = REPEAT_PENALTY,
        cancel_event: Optional[Event] = None,
    ) -> Generator[str, None, None]:
        """Synchronously stream tokens with per-generation cancel isolation."""
        if model is None:
            raise RuntimeError("No model is loaded. Load a model first.")

        gen_cancel = cancel_event or Event()
        if cancel_event is None:
            with self._state_lock:
                self._active_cancel = gen_cancel

        acquired = self._inference_lock.acquire(timeout=self._LOCK_TIMEOUT_SEC)
        if not acquired:
            if cancel_event is None:
                with self._state_lock:
                    if self._active_cancel is gen_cancel:
                        self._active_cancel = None
            raise RuntimeError(
                "Inference timeout — previous generation is still running. Try again in a moment."
            )

        try:
            if gen_cancel.is_set():
                return

            with self._state_lock:
                self._active_cancel = gen_cancel

            start_ts = time.perf_counter()
            first_token_ts: Optional[float] = None
            chunk_count = 0

            yield THINKING_SENTINEL

            stream = model.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repeat_penalty=repeat_penalty,
                stream=True,
            )

            for chunk in stream:
                if gen_cancel.is_set():
                    break

                delta = chunk.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content")
                if content:
                    if first_token_ts is None:
                        first_token_ts = time.perf_counter()
                    chunk_count += 1
                    yield content

            end_ts = time.perf_counter()
            if first_token_ts is not None:
                ttft_ms = round((first_token_ts - start_ts) * 1000)
                gen_dur = max(0.001, end_ts - first_token_ts)
                self._last_stats = {
                    "ttft_ms": ttft_ms,
                    "chunks": chunk_count,
                    "generation_sec": round(gen_dur, 2),
                    "generation_tps": round(chunk_count / gen_dur, 1),
                }
        finally:
            with self._state_lock:
                if self._active_cancel is gen_cancel:
                    self._active_cancel = None
            self._inference_lock.release()

    async def agenerate_stream(
        self,
        model: Optional["Llama"],
        messages: list[dict],
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        top_k: int = DEFAULT_TOP_K,
        repeat_penalty: float = REPEAT_PENALTY,
    ):
        """Async generator bridging the worker thread with zero polling latency."""
        loop = asyncio.get_running_loop()
        q: _stdlib_queue.Queue[str | Exception | None] = _stdlib_queue.Queue(maxsize=128)
        wake_event = asyncio.Event()
        producer_done = Event()
        consumer_gone = Event()
        gen_cancel = Event()

        with self._state_lock:
            self._active_cancel = gen_cancel
            self._wake_targets.append((loop, wake_event))

        def _notify() -> None:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(wake_event.set)
            except RuntimeError:
                pass

        def _put_with_cancel(item: str | Exception | None) -> bool:
            while not consumer_gone.is_set() and not gen_cancel.is_set():
                try:
                    q.put(item, timeout=0.25)
                    _notify()
                    return True
                except _stdlib_queue.Full:
                    if gen_cancel.is_set() or consumer_gone.is_set():
                        return False
            return False

        def _produce() -> None:
            try:
                for token in self.generate_stream(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repeat_penalty=repeat_penalty,
                    cancel_event=gen_cancel,
                ):
                    if gen_cancel.is_set() or consumer_gone.is_set():
                        break
                    if not _put_with_cancel(token):
                        break
            except Exception as exc:
                _put_with_cancel(exc)
            finally:
                if not consumer_gone.is_set():
                    try:
                        q.put(None, timeout=0.5)
                    except _stdlib_queue.Full:
                        pass
                producer_done.set()
                _notify()

        loop.run_in_executor(_inference_executor, _produce)
        consumer_interrupted = True

        try:
            while True:
                if gen_cancel.is_set():
                    consumer_interrupted = False
                    break

                # Drain any immediately available item first
                try:
                    item = q.get_nowait()
                except _stdlib_queue.Empty:
                    if producer_done.is_set():
                        while not q.empty():
                            item = q.get_nowait()
                            if item is None:
                                consumer_interrupted = False
                                return
                            if isinstance(item, Exception):
                                raise item
                            yield item
                        consumer_interrupted = False
                        return

                    wake_event.clear()
                    # Re-check immediately after clear() to close missed-wakeup race
                    if not q.empty() or producer_done.is_set() or gen_cancel.is_set():
                        continue

                    try:
                        await asyncio.wait_for(wake_event.wait(), timeout=2.0)
                    except asyncio.TimeoutError:
                        pass
                    continue

                if item is None:
                    consumer_interrupted = False
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            consumer_gone.set()
            if consumer_interrupted:
                gen_cancel.set()
            with self._state_lock:
                self._wake_targets[:] = [
                    pair for pair in self._wake_targets if pair != (loop, wake_event)
                ]
                if self._active_cancel is gen_cancel:
                    self._active_cancel = None
            while not q.empty():
                try:
                    q.get_nowait()
                except _stdlib_queue.Empty:
                    break
