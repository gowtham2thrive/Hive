"""
routes/system.py — Configuration, OS directory picker, and hardware status routes.
"""

import asyncio
import subprocess
import sys

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.config import get_models_dir, set_models_dir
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


def _pick_directory_sync() -> str:
    if sys.platform == "win32":
        ps_script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$f = New-Object System.Windows.Forms.Form; "
            "$f.TopMost = $true; $f.ShowInTaskbar = $false; "
            "$f.WindowState = [System.Windows.Forms.FormWindowState]::Minimized; "
            "$f.Show(); $f.Hide(); "
            "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
            '$d.Description = "Select Models Directory"; '
            "$res = $d.ShowDialog($f); "
            "$f.Dispose(); "
            'if ($res -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.SelectedPath }'
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return proc.stdout.strip()

    script = (
        "import tkinter as tk; from tkinter import filedialog; "
        "root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True); "
        "d = filedialog.askdirectory(parent=root); print(d)"
    )
    return subprocess.check_output([sys.executable, "-c", script], text=True, timeout=120).strip()


@router.get("/api/choose_directory")
async def choose_directory():
    try:
        result = await asyncio.to_thread(_pick_directory_sync)
        return {"directory": result or ""}
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=408, detail="Directory chooser timed out") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/api/chat/hardware")
async def get_hardware_info(force: bool = False):
    """Return full hardware profile: CPU, RAM, GPU, VRAM, backend status."""
    from backend.chat_model_manager import chat_model_manager

    try:
        if force:
            chat_model_manager._hardware_timestamp = 0.0
        return await asyncio.to_thread(chat_model_manager.get_hardware_info)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Hardware detection failed: {exc}") from exc
