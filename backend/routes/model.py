"""
routes/model.py — Chat model loading, unloading, status, listing, and file picker.
"""

import asyncio
import subprocess
import sys

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.config import get_models_dir, scan_local_models

router = APIRouter(tags=["model"])


class LoadModelRequest(BaseModel):
    path: str


@router.post("/api/chat/model/load")
async def load_model(req: LoadModelRequest):
    """Load a GGUF model from disk."""
    from backend.chat_model_manager import chat_model_manager

    try:
        info = await asyncio.to_thread(
            chat_model_manager.load_model,
            model_path=req.path,
        )
        return {
            "status": "ok",
            "message": f"Model loaded: {info.filename}",
            "model": chat_model_manager.get_status(),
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
    from backend.chat_model_manager import chat_model_manager

    await asyncio.to_thread(chat_model_manager.unload_model)
    return {"status": "ok", "message": "Model unloaded."}


@router.get("/api/chat/model/status")
async def model_status():
    """Get current model load status."""
    from backend.chat_model_manager import chat_model_manager

    return chat_model_manager.get_status()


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


def _pick_gguf_sync() -> str:
    if sys.platform == "win32":
        ps_script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$f = New-Object System.Windows.Forms.Form; "
            "$f.TopMost = $true; "
            "$f.ShowInTaskbar = $false; "
            "$f.WindowState = [System.Windows.Forms.FormWindowState]::Minimized; "
            "$f.Show(); $f.Hide(); "
            "$d = New-Object System.Windows.Forms.OpenFileDialog; "
            '$d.Title = "Select GGUF Model"; '
            '$d.Filter = "GGUF Models (*.gguf)|*.gguf|All Files (*.*)|*.*"; '
            "$d.Multiselect = $false; "
            "$null = $d.ShowDialog($f); "
            "$f.Dispose(); "
            "Write-Output $d.FileName"
        )
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return result.stdout.strip()

    script = (
        "import tkinter as tk; from tkinter import filedialog; "
        "root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True); "
        "d = filedialog.askopenfilename(parent=root, title='Select GGUF Model', "
        "filetypes=[('GGUF Models', '*.gguf'), ('All Files', '*.*')]); print(d)"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
    )
    return result.stdout.strip()


@router.get("/api/chat/model/pick")
async def pick_model_file():
    """Open a native OS file picker dialog for .gguf files."""
    try:
        path = await asyncio.to_thread(_pick_gguf_sync)
        if not path:
            return {"selected": False, "path": ""}
        return {"selected": True, "path": path}
    except subprocess.TimeoutExpired:
        return {"selected": False, "path": ""}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"File picker failed: {exc}") from exc
