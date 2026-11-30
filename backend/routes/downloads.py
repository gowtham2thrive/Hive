"""
routes/downloads.py — Download lifecycle REST endpoints and WebSocket progress stream.
"""

import asyncio
import os
import platform
import subprocess
import threading

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from backend.config import (
    get_models_dir,
    logger,
    resolve_repo_file_path,
    validate_relative_filename,
    validate_repo_id,
)
from backend.downloader import (
    cancel_download,
    delete_local_file,
    dismiss_download,
    download_model_file,
    pause_download,
    register_progress_listener,
    reserve_download,
    unregister_progress_listener,
)

router = APIRouter(tags=["downloads"])


class DownloadRequest(BaseModel):
    repo_id: str
    filename: str


class CancelRequest(BaseModel):
    filename: str
    repo_id: str


class PauseRequest(BaseModel):
    filename: str
    repo_id: str


class FileActionRequest(BaseModel):
    filename: str
    repo_id: str


def _validate_inputs(repo_id: str, filename: str) -> tuple[str, str]:
    try:
        clean_repo = validate_repo_id(repo_id)
        clean_file = validate_relative_filename(filename)
        return clean_repo, clean_file
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/download")
def start_download(req: DownloadRequest):
    repo_id, filename = _validate_inputs(req.repo_id, req.filename)
    if repo_id == "local":
        raise HTTPException(status_code=400, detail="Cannot download from local pseudo-repository.")

    target_dir = get_models_dir()
    if not reserve_download(repo_id, filename, target_dir):
        return {"message": "Download already in progress or completed."}

    def download_task():
        try:
            download_model_file(repo_id, filename, target_dir)
        except Exception as exc:
            logger.error("Download failed for %s: %s", filename, exc)

    thread = threading.Thread(target=download_task, daemon=True)
    thread.start()
    return {"message": f"Started downloading {filename}"}


@router.post("/api/cancel")
def handle_cancel_download(req: CancelRequest):
    repo_id, filename = _validate_inputs(req.repo_id, req.filename)
    cancel_download(repo_id, filename, get_models_dir())
    return {"message": f"Requested cancellation for {filename}"}


@router.post("/api/pause")
def handle_pause_download(req: PauseRequest):
    repo_id, filename = _validate_inputs(req.repo_id, req.filename)
    pause_download(repo_id, filename)
    return {"message": f"Requested pause for {filename}"}


@router.post("/api/open_folder")
def handle_open_folder(req: FileActionRequest):
    repo_id, filename = _validate_inputs(req.repo_id, req.filename)
    models_dir = get_models_dir()
    try:
        file_path = resolve_repo_file_path(models_dir, repo_id, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")

    norm_path = os.path.normpath(file_path)
    current_platform = platform.system()
    try:
        if current_platform == "Windows":
            subprocess.run(["explorer", f"/select,{norm_path}"], check=False)
        elif current_platform == "Darwin":
            subprocess.run(["open", "-R", norm_path], check=False)
        else:
            subprocess.run(["xdg-open", os.path.dirname(norm_path)], check=False)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=500, detail=f"File explorer not available on {current_platform}"
        ) from exc
    return {"message": "Opened folder"}


@router.post("/api/delete")
def handle_delete_file(req: FileActionRequest):
    repo_id, filename = _validate_inputs(req.repo_id, req.filename)
    try:
        delete_local_file(repo_id, filename, get_models_dir())
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"message": f"Deleted {filename}"}


@router.post("/api/dismiss")
def handle_dismiss_download(req: FileActionRequest):
    """Remove a stale canceled/errored entry from the downloads list."""
    repo_id, filename = _validate_inputs(req.repo_id, req.filename)
    dismiss_download(repo_id, filename)
    return {"message": f"Dismissed {filename}"}


@router.websocket("/ws/progress")
async def websocket_progress(websocket: WebSocket):
    from backend.downloader import get_active_downloads

    await websocket.accept()
    loop = asyncio.get_running_loop()
    wake_event = asyncio.Event()
    register_progress_listener(loop, wake_event)

    last_snapshot = None
    try:
        while True:
            active = get_active_downloads()
            if active != last_snapshot:
                await websocket.send_json(active)
                last_snapshot = active

            wake_event.clear()
            # Re-check immediately after clearing to avoid missed-wakeup races
            if get_active_downloads() != last_snapshot:
                continue
            try:
                await asyncio.wait_for(wake_event.wait(), timeout=15.0)
            except asyncio.TimeoutError:
                # Keepalive / periodic resync
                pass
    except WebSocketDisconnect:
        logger.debug("Progress WebSocket client disconnected")
    except Exception as exc:
        logger.warning("Progress WebSocket error: %s", exc)
    finally:
        unregister_progress_listener(loop, wake_event)
