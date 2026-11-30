"""
routes/system.py — Configuration, OS directory picker, and hardware status routes.
"""

import asyncio
import subprocess

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.config import get_models_dir, pick_os_path, set_models_dir
from backend.downloader import clear_local_completed_files, sync_local_files

router = APIRouter(tags=["system"])


class ConfigRequest(BaseModel):
    models_dir: str


@router.get("/api/config")
def get_config():
    return {"models_dir": get_models_dir()}


@router.post("/api/config")
def update_config(req: ConfigRequest):
    try:
        current_dir = set_models_dir(req.models_dir, persist=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to create directory: {exc}") from exc

    clear_local_completed_files()
    sync_local_files(current_dir)
    return {"message": "Config updated", "models_dir": current_dir}


@router.get("/api/choose_directory")
async def choose_directory():
    try:
        result = await asyncio.to_thread(pick_os_path, "dir")
        return {"directory": result or ""}
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=408, detail="Directory chooser timed out") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/api/chat/hardware")
async def get_hardware_info(force: bool = False):
    """Return full hardware profile: CPU, RAM, GPU, VRAM, backend status."""
    from backend.model_manager import model_manager

    try:
        return await asyncio.to_thread(model_manager.get_hardware_info, force=force)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Hardware detection failed: {exc}") from exc
