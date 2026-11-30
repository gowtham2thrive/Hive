"""
routes/model.py — Chat model loading, unloading, status, listing, and file picker.
"""

import asyncio
import subprocess

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.config import get_models_dir, pick_os_path, scan_local_models

router = APIRouter(tags=["model"])


class LoadModelRequest(BaseModel):
    path: str


@router.post("/api/chat/model/load")
async def load_model(req: LoadModelRequest):
    """Load a GGUF model from disk."""
    from backend.model_manager import model_manager

    try:
        info = await asyncio.to_thread(
            model_manager.load_model,
            model_path=req.path,
        )
        return {
            "status": "ok",
            "message": f"Model loaded: {info.filename}",
            "model": model_manager.get_status(),
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {exc}") from exc


@router.post("/api/chat/model/unload")
async def unload_model():
    """Unload the current model and free memory."""
    from backend.model_manager import model_manager

    await asyncio.to_thread(model_manager.unload_model)
    return {"status": "ok", "message": "Model unloaded."}


@router.get("/api/chat/model/status")
async def model_status():
    """Get current model load status."""
    from backend.model_manager import model_manager

    return model_manager.get_status()


@router.get("/api/chat/model/list")
async def list_local_models():
    """List available .gguf files in the Hive models directory."""
    models = scan_local_models(get_models_dir())
    return [
        {
            "filename": m["filename"],
            "path": m["path"],
            "size_mb": m["size_mb"],
        }
        for m in models
    ]


@router.get("/api/chat/model/pick")
async def pick_model_file():
    """Open a native OS file picker dialog for .gguf files."""
    try:
        path = await asyncio.to_thread(pick_os_path, "file")
        if not path:
            return {"selected": False, "path": ""}
        return {"selected": True, "path": path}
    except subprocess.TimeoutExpired:
        return {"selected": False, "path": ""}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"File picker failed: {exc}") from exc
