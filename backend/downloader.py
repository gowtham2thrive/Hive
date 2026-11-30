"""
downloader.py — Resilient chunked GGUF downloader with HTTP range resume,
automatic retry on transient drops, speed/ETA tracking, concurrency cap,
cross-restart .downloading recovery, and event-driven WS notifications.
"""

import asyncio
import glob
import os
import threading
import time
from typing import Optional

import requests
from huggingface_hub import hf_hub_url

from backend.config import (
    DOWNLOAD_CHUNK_SIZE,
    DOWNLOAD_PROGRESS_THROTTLE_SEC,
    MAX_CONCURRENT_DOWNLOADS,
    logger,
    resolve_repo_file_path,
    scan_local_models,
)

_lock = threading.Lock()
_download_semaphore = threading.Semaphore(MAX_CONCURRENT_DOWNLOADS)
_session = requests.Session()

active_downloads: dict[str, dict] = {}
cancel_requests: set[str] = set()
pause_requests: set[str] = set()

# Event-driven listeners: list of (asyncio.AbstractEventLoop, asyncio.Event)
_listeners_lock = threading.Lock()
_progress_listeners: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []
_last_notify_ts: float = 0.0

_MAX_TRANSIENT_RETRIES = 4


def register_progress_listener(
    loop: asyncio.AbstractEventLoop, event: asyncio.Event
) -> None:
    with _listeners_lock:
        _progress_listeners.append((loop, event))


def unregister_progress_listener(
    loop: asyncio.AbstractEventLoop, event: asyncio.Event
) -> None:
    with _listeners_lock:
        _progress_listeners[:] = [
            pair for pair in _progress_listeners if pair != (loop, event)
        ]


def _notify_listeners(force: bool = False) -> None:
    """Wake subscribed WebSocket consumers safely from worker threads."""
    global _last_notify_ts
    now = time.monotonic()
    if not force and (now - _last_notify_ts) < DOWNLOAD_PROGRESS_THROTTLE_SEC:
        return
    _last_notify_ts = now

    with _listeners_lock:
        listeners = list(_progress_listeners)

    for loop, event in listeners:
        try:
            if not loop.is_closed():
                loop.call_soon_threadsafe(event.set)
        except RuntimeError:
            pass


def _parse_total_from_416(content_range: Optional[str]) -> int:
    if content_range and "/" in content_range:
        tail = content_range.split("/")[-1].strip()
        if tail.isdigit():
            return int(tail)
    return 0


def download_model_file(
    repo_id: str,
    filename: str,
    models_dir: str,
    session: Optional[requests.Session] = None,
) -> Optional[str]:
    """Download a GGUF file with Range resume, retries, and speed/ETA reporting."""
    composite_key = f"{repo_id}/{filename}"
    file_path = resolve_repo_file_path(models_dir, repo_id, filename)
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    temp_path = file_path + ".downloading"

    with _lock:
        cancel_requests.discard(composite_key)
        pause_requests.discard(composite_key)
        existing_size = os.path.getsize(temp_path) if os.path.exists(temp_path) else 0
        active_downloads[composite_key] = {
            "total": 0,
            "completed": existing_size,
            "status": "queued",
            "repo_id": repo_id,
            "speed_bps": 0,
            "eta_sec": None,
        }
    _notify_listeners(force=True)

    http = session or _session

    with _download_semaphore:
        # Check if cancelled or paused while queued
        with _lock:
            if composite_key in cancel_requests:
                cancel_requests.discard(composite_key)
                active_downloads[composite_key]["status"] = "canceled"
                if os.path.exists(temp_path):
                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass
                _notify_listeners(force=True)
                return None

            if composite_key in pause_requests:
                pause_requests.discard(composite_key)
                active_downloads[composite_key]["status"] = "paused"
                _notify_listeners(force=True)
                return None

            active_downloads[composite_key]["status"] = "starting"
        _notify_listeners(force=True)

        url = hf_hub_url(repo_id=repo_id, filename=filename)
        retries = 0
        ema_speed = 0.0

        while True:
            response = None
            try:
                resume_byte_pos = os.path.getsize(temp_path) if os.path.exists(temp_path) else 0
                headers = {"Range": f"bytes={resume_byte_pos}-"} if resume_byte_pos > 0 else {}

                response = http.get(
                    url,
                    headers=headers,
                    stream=True,
                    allow_redirects=True,
                    timeout=(10, 30),
                )

                # Handle 416 Range Not Satisfiable (already complete or oversized partial)
                if response.status_code == 416:
                    remote_total = _parse_total_from_416(response.headers.get("content-range"))
                    response.close()
                    response = None
                    if remote_total > 0 and resume_byte_pos == remote_total:
                        if os.path.exists(file_path):
                            os.remove(file_path)
                        os.rename(temp_path, file_path)
                        with _lock:
                            active_downloads[composite_key].update({
                                "total": remote_total,
                                "completed": remote_total,
                                "status": "completed",
                                "speed_bps": 0,
                                "eta_sec": 0,
                            })
                        _notify_listeners(force=True)
                        return file_path

                    # Partial file is larger/corrupt; restart cleanly
                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass
                    resume_byte_pos = 0
                    response = http.get(url, stream=True, allow_redirects=True, timeout=(10, 30))

                if response.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {response.status_code}")

                if response.status_code == 206:
                    content_range = response.headers.get("content-range")
                    if content_range and "/" in content_range:
                        total_size = int(content_range.split("/")[1])
                    else:
                        total_size = int(response.headers.get("content-length", 0)) + resume_byte_pos
                    mode = "ab"
                else:
                    total_size = int(response.headers.get("content-length", 0))
                    resume_byte_pos = 0
                    mode = "wb"

                with _lock:
                    active_downloads[composite_key].update({
                        "total": total_size,
                        "completed": resume_byte_pos,
                        "status": "downloading",
                    })
                _notify_listeners(force=True)

                cancelled = False
                paused = False
                window_start = time.monotonic()
                window_bytes = 0

                with open(temp_path, mode) as f:
                    for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
                        with _lock:
                            if composite_key in cancel_requests:
                                cancelled = True
                                cancel_requests.discard(composite_key)
                                active_downloads[composite_key].update({
                                    "status": "canceled",
                                    "speed_bps": 0,
                                    "eta_sec": None,
                                })
                                break
                            if composite_key in pause_requests:
                                paused = True
                                pause_requests.discard(composite_key)
                                active_downloads[composite_key].update({
                                    "status": "paused",
                                    "speed_bps": 0,
                                    "eta_sec": None,
                                })
                                break

                        if not chunk:
                            continue

                        f.write(chunk)
                        chunk_len = len(chunk)
                        resume_byte_pos += chunk_len
                        window_bytes += chunk_len

                        now = time.monotonic()
                        dt = now - window_start
                        if dt >= 0.25:
                            inst_speed = window_bytes / dt
                            ema_speed = inst_speed if ema_speed <= 0 else (0.35 * inst_speed + 0.65 * ema_speed)
                            window_start = now
                            window_bytes = 0
                            eta = (
                                int((total_size - resume_byte_pos) / ema_speed)
                                if total_size > resume_byte_pos and ema_speed > 0
                                else None
                            )
                            with _lock:
                                active_downloads[composite_key].update({
                                    "completed": resume_byte_pos,
                                    "speed_bps": int(ema_speed),
                                    "eta_sec": eta,
                                })
                            _notify_listeners(force=False)
                        else:
                            with _lock:
                                active_downloads[composite_key]["completed"] = resume_byte_pos

                if cancelled:
                    if os.path.exists(temp_path):
                        try:
                            os.remove(temp_path)
                        except OSError:
                            pass
                    _notify_listeners(force=True)
                    return None

                if paused:
                    _notify_listeners(force=True)
                    return None

                if os.path.exists(file_path):
                    os.remove(file_path)
                os.rename(temp_path, file_path)

                final_size = total_size or os.path.getsize(file_path)
                with _lock:
                    active_downloads[composite_key].update({
                        "total": final_size,
                        "completed": final_size,
                        "status": "completed",
                        "speed_bps": 0,
                        "eta_sec": 0,
                    })
                _notify_listeners(force=True)
                return file_path

            except (
                requests.exceptions.ConnectionError,
                requests.exceptions.ChunkedEncodingError,
                requests.exceptions.Timeout,
            ) as exc:
                retries += 1
                if retries <= _MAX_TRANSIENT_RETRIES:
                    wait_sec = min(8.0, float(2 ** (retries - 1)))
                    logger.warning(
                        "Download transient drop for %s (%s); retry %d/%d in %.1fs",
                        composite_key, exc, retries, _MAX_TRANSIENT_RETRIES, wait_sec,
                    )
                    with _lock:
                        active_downloads[composite_key].update({
                            "status": f"reconnecting ({retries}/{_MAX_TRANSIENT_RETRIES})...",
                            "speed_bps": 0,
                            "eta_sec": None,
                        })
                    _notify_listeners(force=True)
                    time.sleep(wait_sec)
                    continue

                with _lock:
                    active_downloads[composite_key].update({
                        "status": f"error: {exc}",
                        "speed_bps": 0,
                        "eta_sec": None,
                    })
                    cancel_requests.discard(composite_key)
                _notify_listeners(force=True)
                raise

            except Exception as exc:
                with _lock:
                    active_downloads[composite_key].update({
                        "status": f"error: {exc}",
                        "speed_bps": 0,
                        "eta_sec": None,
                    })
                    cancel_requests.discard(composite_key)
                _notify_listeners(force=True)
                raise

            finally:
                if response is not None:
                    response.close()


def cancel_download(repo_id: str, filename: str, models_dir: str) -> None:
    composite_key = f"{repo_id}/{filename}"
    temp_to_delete = None
    with _lock:
        entry = active_downloads.get(composite_key)
        if entry and entry["status"] in ("queued", "starting", "downloading", "paused") or (
            entry and entry["status"].startswith("reconnecting")
        ):
            if entry["status"] == "paused":
                entry["status"] = "canceled"
                entry["speed_bps"] = 0
                entry["eta_sec"] = None
                file_path = resolve_repo_file_path(models_dir, repo_id, filename)
                temp_to_delete = file_path + ".downloading"
            else:
                cancel_requests.add(composite_key)
                entry["status"] = "canceling..."
    if temp_to_delete and os.path.exists(temp_to_delete):
        try:
            os.remove(temp_to_delete)
        except OSError:
            pass
    _notify_listeners(force=True)


def pause_download(repo_id: str, filename: str) -> None:
    composite_key = f"{repo_id}/{filename}"
    with _lock:
        entry = active_downloads.get(composite_key)
        if entry and (
            entry["status"] in ("queued", "starting", "downloading")
            or entry["status"].startswith("reconnecting")
        ):
            pause_requests.add(composite_key)
            entry["status"] = "pausing..."
    _notify_listeners(force=True)


def get_active_downloads() -> dict[str, dict]:
    with _lock:
        return {k: dict(v) for k, v in active_downloads.items()}


def clear_local_completed_files() -> None:
    with _lock:
        to_delete = [
            k for k, v in active_downloads.items()
            if v["status"] in ("completed", "paused")
        ]
        for k in to_delete:
            del active_downloads[k]
    _notify_listeners(force=True)


def sync_local_files(models_dir: str) -> None:
    """Populate completed local .gguf files AND orphaned .downloading partials as paused."""
    local_models = scan_local_models(models_dir)
    base_abs = os.path.abspath(models_dir)
    partial_files = (
        glob.glob(os.path.join(base_abs, "**", "*.gguf.downloading"), recursive=True)
        if os.path.isdir(base_abs)
        else []
    )

    with _lock:
        for item in local_models:
            composite_key = item["composite_key"]
            cur = active_downloads.get(composite_key)
            if cur is None or cur["status"] not in ("downloading", "starting", "queued", "pausing...", "canceling..."):
                active_downloads[composite_key] = {
                    "total": item["size_bytes"],
                    "completed": item["size_bytes"],
                    "status": "completed",
                    "repo_id": item["repo_id"],
                    "speed_bps": 0,
                    "eta_sec": 0,
                }

        for ppath in partial_files:
            if not os.path.isfile(ppath):
                continue
            rel = os.path.relpath(ppath, base_abs).replace("\\", "/")
            if not rel.endswith(".downloading"):
                continue
            rel_gguf = rel[: -len(".downloading")]
            parts = rel_gguf.split("/")
            if len(parts) >= 3:
                repo_id = "/".join(parts[:2])
                rel_name = "/".join(parts[2:])
            elif len(parts) == 2:
                repo_id = parts[0]
                rel_name = parts[1]
            else:
                repo_id = "local"
                rel_name = parts[0]

            composite_key = f"{repo_id}/{rel_name}"
            cur = active_downloads.get(composite_key)
            if cur is None:
                try:
                    part_size = os.path.getsize(ppath)
                except OSError:
                    part_size = 0
                active_downloads[composite_key] = {
                    "total": 0,
                    "completed": part_size,
                    "status": "paused",
                    "repo_id": repo_id,
                    "speed_bps": 0,
                    "eta_sec": None,
                }

    _notify_listeners(force=True)


def delete_local_file(repo_id: str, filename: str, models_dir: str) -> None:
    composite_key = f"{repo_id}/{filename}"
    with _lock:
        cur = active_downloads.get(composite_key)
        if cur and cur["status"] in ("downloading", "starting", "queued"):
            raise RuntimeError(f"Cannot delete '{filename}' while it is being downloaded. Cancel it first.")

    file_path = resolve_repo_file_path(models_dir, repo_id, filename)
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
    except OSError as exc:
        raise RuntimeError(f"Failed to delete '{filename}': {exc}") from exc

    temp_path = file_path + ".downloading"
    if os.path.exists(temp_path):
        try:
            os.remove(temp_path)
        except OSError:
            pass

    with _lock:
        active_downloads.pop(composite_key, None)
    _notify_listeners(force=True)


def dismiss_download(repo_id: str, filename: str) -> None:
    composite_key = f"{repo_id}/{filename}"
    with _lock:
        cur = active_downloads.get(composite_key)
        if cur:
            status = cur["status"]
            if status == "canceled" or status.startswith("error"):
                del active_downloads[composite_key]
    _notify_listeners(force=True)
