"""
config.py — Centralised constants, logging, thread-safe config storage,
path validation, and shared local model scanning for Hive.
"""

import glob
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Optional

# ── Project Paths ──────────────────────────────────────────────────

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BACKEND_DIR)
FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")
CONFIG_FILE = os.path.join(PROJECT_ROOT, "config.json")
DEFAULT_MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DB_PATH = os.path.join(BACKEND_DIR, "hive_chat.db")
BUILD_LOG_PATH = os.path.join(PROJECT_ROOT, "build_log.txt")
GPU_MARKER_PATH = os.path.join(PROJECT_ROOT, ".gpu_backend")

# ── System Prompt & Generation Defaults ────────────────────────────

SYSTEM_PROMPT = (
    "You are Hive Assistant, a helpful AI assistant. "
    "Respond thoroughly and completely — always finish your response. "
    "Use markdown formatting when appropriate for code, lists, and emphasis."
)

DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9
DEFAULT_TOP_K = 40
DEFAULT_MAX_TOKENS = 1024
REPEAT_PENALTY = 1.03

# ── Context Window Budget ──────────────────────────────────────────

SAFETY_BUFFER = 100              # Overhead for chat template framing
MIN_RESPONSE_TOKENS = 128        # Absolute minimum response token budget
PER_MESSAGE_TOKEN_OVERHEAD = 6   # Role/header tokens per turn in chat template
MAX_PRACTICAL_CTX = 32768        # Practical ceiling for chat speed/VRAM

# ── Streaming & Cache Tuning ───────────────────────────────────────

WS_FLUSH_INTERVAL_MS = 30        # WebSocket micro-batch interval
HARDWARE_CACHE_TTL = 60.0        # Seconds before hardware profile re-scans
HF_CACHE_TTL = 300.0             # Seconds to cache Hugging Face search/info

# ── Download Defaults ──────────────────────────────────────────────

DOWNLOAD_CHUNK_SIZE = 8 * 1024 * 1024  # 8 MB stream chunks
MAX_CONCURRENT_DOWNLOADS = 3
DOWNLOAD_PROGRESS_THROTTLE_SEC = 0.2   # Max 5 WS pushes/sec during active download

# ── Logging Setup ──────────────────────────────────────────────────


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure the shared 'hive' logger cleanly without duplicating handlers."""
    hive_logger = logging.getLogger("hive")
    if not hive_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        hive_logger.addHandler(handler)
    hive_logger.setLevel(level)
    return hive_logger


logger = setup_logging()

# ── Thread-Safe Config Persistence ─────────────────────────────────

_config_lock = threading.Lock()


def _read_config_unlocked() -> dict:
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to load config from %s: %s. Using defaults.", CONFIG_FILE, exc)
    return {"models_dir": DEFAULT_MODELS_DIR}


def _write_config_unlocked(cfg: dict) -> None:
    os.makedirs(os.path.dirname(CONFIG_FILE), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=".config_", suffix=".tmp", dir=os.path.dirname(CONFIG_FILE)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=4)
        os.replace(tmp_path, CONFIG_FILE)
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def load_config() -> dict:
    with _config_lock:
        return dict(_read_config_unlocked())


def _ensure_initial_models_dir() -> str:
    cfg = load_config()
    models_dir = cfg.get("models_dir") or DEFAULT_MODELS_DIR
    try:
        os.makedirs(models_dir, exist_ok=True)
        return models_dir
    except OSError as exc:
        logger.error(
            "Failed to create models directory '%s': %s. Falling back to default.",
            models_dir,
            exc,
        )
        os.makedirs(DEFAULT_MODELS_DIR, exist_ok=True)
        return DEFAULT_MODELS_DIR


_models_dir: str = _ensure_initial_models_dir()


def get_models_dir() -> str:
    """Thread-safe read of the configured models directory."""
    with _config_lock:
        return _models_dir


def validate_models_dir(raw_path: str) -> str:
    """Validate and normalize a candidate models directory path."""
    cleaned = (raw_path or "").strip()
    if not cleaned:
        raise ValueError("models_dir cannot be empty")

    norm = os.path.normpath(os.path.abspath(cleaned))
    if os.path.isfile(norm):
        raise ValueError("Cannot use an existing file as models path")
    p = Path(norm)

    # Reject drive roots / filesystem root (e.g., C:\ or /)
    if norm == p.anchor or str(p) == p.anchor:
        raise ValueError("Cannot use a filesystem or drive root as models path")

    critical_env_vars = ["WINDIR", "SYSTEMROOT", "ProgramFiles", "ProgramFiles(x86)", "ProgramData"]
    critical_paths = [
        os.path.normpath(os.environ[var])
        for var in critical_env_vars
        if os.environ.get(var)
    ]
    if os.name == "nt":
        critical_paths.extend([r"C:\Windows", r"C:\Program Files", r"C:\Program Files (x86)"])
    else:
        critical_paths.extend(["/bin", "/sbin", "/usr", "/etc", "/lib", "/System", "/Library"])

    norm_lower = norm.lower()
    for cp in critical_paths:
        cp_norm = os.path.normpath(cp).lower()
        if norm_lower == cp_norm or norm_lower.startswith(cp_norm + os.sep):
            raise ValueError("Cannot use a system directory as models path")

    return norm


def set_models_dir(new_dir: str, persist: bool = True) -> str:
    """Validate, create, and optionally persist the models directory."""
    global _models_dir
    validated = validate_models_dir(new_dir)
    os.makedirs(validated, exist_ok=True)
    with _config_lock:
        _models_dir = validated
        if persist:
            cfg = _read_config_unlocked()
            cfg["models_dir"] = validated
            _write_config_unlocked(cfg)
    return validated


# ── Path & Repo Security Validation ────────────────────────────────

_REPO_ID_PATTERN = re.compile(r"[\w.-]+/[\w.-]+")


def validate_repo_id(repo_id: str) -> str:
    """Validate that repo_id is 'local' or a valid HuggingFace 'owner/model' ID."""
    if repo_id == "local":
        return repo_id
    if not repo_id or any(ch in repo_id for ch in ("\x00", "\n", "\r")) or not _REPO_ID_PATTERN.fullmatch(repo_id):
        raise ValueError("Invalid repo_id format. Expected 'owner/model-name'.")
    if any(not part or part in (".", "..") or part.startswith(".") for part in repo_id.split("/")):
        raise ValueError("Invalid repo_id format. Expected 'owner/model-name'.")
    return repo_id


def validate_relative_filename(filename: str) -> str:
    """Validate a single filename or safe relative repo subpath (e.g. 'Q4_K_M/model.gguf')."""
    if not filename or "\x00" in filename:
        raise ValueError("Invalid filename")

    norm_slashes = filename.replace("\\", "/").strip()
    if norm_slashes.startswith("/") or (len(norm_slashes) >= 2 and norm_slashes[1] == ":"):
        raise ValueError("Invalid filename")

    parts = norm_slashes.split("/")
    if any(not part or part in (".", "..") or part.startswith(".") for part in parts):
        raise ValueError("Invalid filename")

    return "/".join(parts)


def get_repo_dir(models_dir: str, repo_id: str) -> str:
    """Return the validated base directory for a repo inside models_dir."""
    validate_repo_id(repo_id)
    if repo_id == "local":
        return os.path.abspath(models_dir)
    parts = [p for p in repo_id.split("/") if p and p not in (".", "..")]
    return os.path.abspath(os.path.join(models_dir, *parts))


def resolve_repo_file_path(models_dir: str, repo_id: str, filename: str) -> str:
    """Resolve and jail a filename (including safe HF subpaths) under models_dir/repo_id."""
    safe_rel = validate_relative_filename(filename)
    repo_dir = get_repo_dir(models_dir, repo_id)
    target = os.path.abspath(os.path.join(repo_dir, *safe_rel.split("/")))

    if os.path.commonpath([repo_dir, target]) != repo_dir:
        raise ValueError("Invalid filename path traversal attempt")
    return target


# ── Shared Local Model Scanner ─────────────────────────────────────


def parse_local_relpath(rel_path: str) -> tuple[str, str, str]:
    """Split a models-dir-relative path into (repo_id, rel_filename, composite_key)."""
    parts = rel_path.replace("\\", "/").split("/")
    if len(parts) >= 3:
        # owner/model-name/[optional-subpath/]file.gguf
        repo_id = "/".join(parts[:2])
        filename = "/".join(parts[2:])
    else:
        repo_id = "local"
        filename = "/".join(parts)
    return repo_id, filename, f"{repo_id}/{filename}"


def scan_local_models(models_dir: Optional[str] = None) -> list[dict]:
    """Scan models_dir recursively once for completed .gguf files."""
    base = models_dir or get_models_dir()
    if not os.path.isdir(base):
        return []

    items = []
    base_abs = os.path.abspath(base)
    for filepath in glob.glob(os.path.join(base_abs, "**", "*.gguf"), recursive=True):
        if not os.path.isfile(filepath):
            continue
        rel_path = os.path.relpath(filepath, base_abs).replace("\\", "/")
        parts = rel_path.split("/")
        repo_id, filename, composite_key = parse_local_relpath(rel_path)
        try:
            size_bytes = os.path.getsize(filepath)
        except OSError:
            continue

        items.append({
            "filename": composite_key,
            "display_name": parts[-1],
            "rel_filename": filename,
            "repo_id": repo_id,
            "composite_key": composite_key,
            "path": filepath,
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / (1024 * 1024), 1),
        })

    items.sort(key=lambda m: m["composite_key"].lower())
    return items


# ── Shared Native OS File / Folder Picker ──────────────────────────


def pick_os_path(mode: str = "file", title: str = "") -> str:
    """Open a native OS file ('file' for .gguf) or directory ('dir') picker dialog."""
    if mode not in ("file", "dir"):
        raise ValueError(f"Unsupported picker mode: {mode}")

    if sys.platform == "win32":
        if mode == "file":
            dialog_title = title or "Select GGUF Model"
            dialog_setup = (
                "$d = New-Object System.Windows.Forms.OpenFileDialog; "
                f'$d.Title = "{dialog_title}"; '
                '$d.Filter = "GGUF Models (*.gguf)|*.gguf|All Files (*.*)|*.*"; '
                "$d.Multiselect = $false; "
                "$null = $d.ShowDialog($f); "
                "$out = $d.FileName"
            )
        else:
            dialog_title = title or "Select Models Directory"
            dialog_setup = (
                "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
                f'$d.Description = "{dialog_title}"; '
                "$res = $d.ShowDialog($f); "
                "$out = if ($res -eq [System.Windows.Forms.DialogResult]::OK) { $d.SelectedPath } else { '' }"
            )

        ps_script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$f = New-Object System.Windows.Forms.Form; "
            "$f.TopMost = $true; $f.ShowInTaskbar = $false; "
            "$f.WindowState = [System.Windows.Forms.FormWindowState]::Minimized; "
            "$f.Show(); $f.Hide(); "
            f"{dialog_setup}; "
            "$f.Dispose(); "
            "Write-Output $out"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return proc.stdout.strip()

    if mode == "file":
        tk_call = (
            "filedialog.askopenfilename(parent=root, title='Select GGUF Model', "
            "filetypes=[('GGUF Models', '*.gguf'), ('All Files', '*.*')])"
        )
    else:
        tk_call = "filedialog.askdirectory(parent=root)"

    script = (
        "import tkinter as tk; from tkinter import filedialog; "
        f"root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True); print({tk_call})"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
    )
    return proc.stdout.strip()
