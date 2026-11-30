"""
routes/gpu_setup.py — Non-blocking SSE GPU build pipeline and build log endpoint.
"""

import asyncio
import json
import os
import sys
import threading

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from backend.config import BUILD_LOG_PATH, logger

router = APIRouter(tags=["gpu"])

_gpu_setup_lock = threading.Lock()
_rebuild_in_progress = False


@router.get("/api/chat/gpu/rebuild/log")
async def gpu_rebuild_log():
    if not os.path.isfile(BUILD_LOG_PATH):
        return {"log": "No build log available yet."}
    try:
        with open(BUILD_LOG_PATH, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        return {"log": content[-10000:] if len(content) > 10000 else content}
    except OSError as exc:
        return {"log": f"Error reading log: {exc}"}


@router.post("/api/chat/gpu/rebuild/stream")
async def rebuild_gpu_backend_stream():
    """Stream real-time SSE progress while rebuilding llama-cpp-python (SYCL -> Vulkan)."""
    global _rebuild_in_progress
    with _gpu_setup_lock:
        if _rebuild_in_progress:
            raise HTTPException(status_code=409, detail="GPU build already in progress")
        _rebuild_in_progress = True

    async def stream():
        global _rebuild_in_progress
        from backend.gpu_detect import run_gpu_rebuild
        from backend.model_manager import model_manager

        was_loaded_in_proc = "llama_cpp" in sys.modules
        loop = asyncio.get_running_loop()
        event_queue: asyncio.Queue[dict | None] = asyncio.Queue()

        def _emit(payload: dict) -> None:
            loop.call_soon_threadsafe(event_queue.put_nowait, payload)

        def _worker() -> None:
            try:
                res = run_gpu_rebuild(emit=_emit, was_loaded_in_proc=was_loaded_in_proc)
                if res.get("success"):
                    model_manager.invalidate_hardware_cache()
            except Exception as exc:
                logger.exception("SSE GPU rebuild failed unexpectedly")
                _emit({
                    "step": "error",
                    "progress": 0,
                    "detail": f"Unexpected error: {exc}",
                    "status": "error",
                })
            finally:
                loop.call_soon_threadsafe(event_queue.put_nowait, None)

        threading.Thread(target=_worker, daemon=True).start()

        try:
            while True:
                payload = await event_queue.get()
                if payload is None:
                    break
                yield f"data: {json.dumps(payload)}\n\n"
        finally:
            with _gpu_setup_lock:
                _rebuild_in_progress = False

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
