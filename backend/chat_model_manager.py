"""
chat_model_manager.py — Backward-compatible shim re-exporting model_manager symbols.
"""

from backend.hardware import HardwareProfile
from backend.model_manager import (
    ChatModelManager,
    ModelInfo,
    chat_model_manager,
    model_manager,
)

__all__ = [
    "ChatModelManager",
    "HardwareProfile",
    "ModelInfo",
    "chat_model_manager",
    "model_manager",
]
