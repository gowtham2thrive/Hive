"""
routes/discovery.py — Hugging Face GGUF model search and metadata routes.
Includes TTL caching and file size / quantization / hardware fit metadata.
"""

import asyncio
import re
import threading
import time
from typing import Optional

from fastapi import APIRouter, HTTPException
from huggingface_hub import HfApi

from backend.config import HF_CACHE_TTL, validate_repo_id

router = APIRouter(tags=["discovery"])

hf_api = HfApi()

_cache_lock = threading.Lock()
_search_cache: dict[str, tuple[float, list]] = {}
_model_cache: dict[str, tuple[float, dict]] = {}

_QUANT_PATTERN = re.compile(
    r"(IQ\d_[A-Z0-9]+|Q\d+_[A-Z0-9_]+|F16|F32|BF16)", re.IGNORECASE
)


def _extract_quant(filename: str) -> str:
    match = _QUANT_PATTERN.search(filename or "")
    return match.group(1).upper() if match else ""


def _compute_fit(size_bytes: Optional[int], hw: Optional[dict]) -> str:
    """Rate how a model file fits the current system hardware."""
    if not size_bytes or size_bytes <= 0 or not hw:
        return "unknown"
    size_mb = size_bytes / (1024 * 1024)
    vram_free = hw.get("vram_free_mb") or hw.get("vram_total_mb") or 0
    ram_avail = hw.get("ram_available_mb") or hw.get("ram_total_mb") or 0
    has_gpu = hw.get("gpu_backend") not in (None, "", "none", "intel_no_oneapi") and not hw.get("backend_mismatch", False)

    if has_gpu and vram_free > 0:
        if size_mb * 1.15 <= vram_free:
            return "fits_gpu"
        if vram_free >= 1024 and (ram_avail == 0 or size_mb * 1.15 <= ram_avail):
            return "partial_gpu"
    if ram_avail > 0 and size_mb * 1.15 <= ram_avail:
        return "cpu_only"
    if ram_avail > 0:
        return "exceeds_ram"
    return "unknown"


def _search_hf_sync(query: str) -> list[dict]:
    models = list(hf_api.list_models(search=query, limit=20, filter="gguf"))
    result = []
    for m in models:
        result.append({
            "id": m.id,
            "author": m.author or (m.id.split("/")[0] if "/" in m.id else "Unknown"),
            "downloads": getattr(m, "downloads", 0) or 0,
            "likes": getattr(m, "likes", 0) or 0,
        })

    if not result:
        models = list(hf_api.list_models(search=query, limit=20))
        for m in models:
            if "gguf" in m.id.lower():
                result.append({
                    "id": m.id,
                    "author": m.author or (m.id.split("/")[0] if "/" in m.id else "Unknown"),
                    "downloads": getattr(m, "downloads", 0) or 0,
                    "likes": getattr(m, "likes", 0) or 0,
                })
    return result


def _get_model_info_sync(repo_id: str) -> dict:
    info = hf_api.model_info(repo_id, files_metadata=True)
    files = []
    file_details = []
    for sib in getattr(info, "siblings", []) or []:
        rfilename = getattr(sib, "rfilename", "")
        if rfilename.endswith(".gguf"):
            size_bytes = getattr(sib, "size", None)
            if size_bytes is None and getattr(sib, "lfs", None):
                size_bytes = getattr(sib.lfs, "size", None)
            files.append(rfilename)
            file_details.append({
                "filename": rfilename,
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 1) if size_bytes else None,
                "quant": _extract_quant(rfilename),
            })

    card_data = getattr(info, "cardData", None)
    if card_data is not None and hasattr(card_data, "to_dict"):
        card_data = card_data.to_dict()

    return {
        "id": info.id,
        "files": files,
        "file_details": file_details,
        "description": card_data,
    }


def _hf_http_exception(exc: Exception) -> HTTPException:
    resp = getattr(exc, "response", None)
    status_code = getattr(resp, "status_code", None)
    if status_code == 404 or "Repository Not Found" in str(exc) or "Entry Not Found" in str(exc):
        return HTTPException(status_code=404, detail="Repository not found on Hugging Face")
    if isinstance(exc, (OSError, TimeoutError)) or "HTTPError" in type(exc).__name__ or "Request" in type(exc).__name__:
        return HTTPException(
            status_code=502,
            detail=f"Unable to reach Hugging Face: {exc}",
        )
    return HTTPException(status_code=500, detail=str(exc))


@router.get("/api/search")
async def search_models(q: str):
    cleaned = (q or "").strip()
    if not cleaned:
        return []

    cache_key = cleaned.lower()
    now = time.monotonic()
    with _cache_lock:
        cached = _search_cache.get(cache_key)
        if cached and (now - cached[0]) < HF_CACHE_TTL:
            return cached[1]

    try:
        result = await asyncio.to_thread(_search_hf_sync, cleaned)
        with _cache_lock:
            if len(_search_cache) > 100:
                _search_cache.clear()
            _search_cache[cache_key] = (time.monotonic(), result)
        return result
    except Exception as exc:
        raise _hf_http_exception(exc) from exc


@router.get("/api/model/{repo_id:path}")
async def get_model_details(repo_id: str):
    try:
        repo_id = validate_repo_id(repo_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if repo_id == "local":
        raise HTTPException(status_code=400, detail="Invalid repo_id format. Expected 'owner/model-name'.")

    now = time.monotonic()
    payload = None
    with _cache_lock:
        cached = _model_cache.get(repo_id)
        if cached and (now - cached[0]) < HF_CACHE_TTL:
            payload = dict(cached[1])

    if payload is None:
        try:
            payload = await asyncio.to_thread(_get_model_info_sync, repo_id)
            with _cache_lock:
                if len(_model_cache) > 100:
                    _model_cache.clear()
                _model_cache[repo_id] = (time.monotonic(), payload)
            payload = dict(payload)
        except Exception as exc:
            raise _hf_http_exception(exc) from exc

    # Enrich dynamically with live hardware fit rating
    hw = None
    try:
        from backend.model_manager import model_manager
        hw = await asyncio.to_thread(model_manager.get_hardware_info)
    except Exception:
        hw = None

    enriched_details = []
    for item in payload.get("file_details", []):
        copy_item = dict(item)
        copy_item["fit"] = _compute_fit(copy_item.get("size_bytes"), hw)
        enriched_details.append(copy_item)

    payload["file_details"] = enriched_details
    return payload
