"""
gguf_meta.py — High-speed GGUF header metadata reader (stdlib only).

Skips large tokenizer arrays (e.g. 262k+ vocab tokens / 515k+ merges) using
direct byte-seeking so metadata parsing takes <50 ms even on huge vocab models
instead of ~400 ms, while extracting rich architecture, SWA, shared-KV,
chat-template, and native sampling fields.
"""

import os
import struct
from typing import Any

# GGUF value type codes: id -> (name, struct_fmt, byte_size)
_GGUF_TYPES = {
    0: ("uint8", "B", 1),
    1: ("int8", "b", 1),
    2: ("uint16", "H", 2),
    3: ("int16", "h", 2),
    4: ("uint32", "I", 4),
    5: ("int32", "i", 4),
    6: ("float32", "f", 4),
    7: ("bool", "?", 1),
    8: ("string", None, None),
    9: ("array", None, None),
    10: ("uint64", "Q", 8),
    11: ("int64", "q", 8),
    12: ("float64", "d", 8),
}

_SKIP_ARRAY_PREFIXES = (
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.scores",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.token_type_count",
)

_KV_DTYPE_BYTES = {
    "f16": 2.0,
    "bf16": 2.0,
    "f32": 4.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
}


def _read_u32(f) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_string(f) -> str:
    length = _read_u64(f)
    if length > 64 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    return f.read(length).decode("utf-8", errors="replace")


def _skip_array_elements(f, elem_type: int, count: int) -> None:
    if count <= 0:
        return
    if elem_type == 8:
        # Fast-skip string array without decoding UTF-8 or allocating Python strings
        unpack_u64 = struct.Struct("<Q").unpack
        read = f.read
        seek = f.seek
        seek_cur = os.SEEK_CUR
        for _ in range(count):
            length = unpack_u64(read(8))[0]
            seek(length, seek_cur)
        return
    if elem_type == 9:
        for _ in range(count):
            sub_type = _read_u32(f)
            sub_count = _read_u64(f)
            _skip_array_elements(f, sub_type, sub_count)
        return

    type_info = _GGUF_TYPES.get(elem_type)
    if type_info is None:
        raise ValueError(f"Unknown GGUF array element type: {elem_type}")
    _, _, size = type_info
    f.seek(size * count, os.SEEK_CUR)


def _read_typed_value(f, value_type: int) -> Any:
    if value_type == 8:
        return _read_string(f)
    if value_type == 9:
        elem_type = _read_u32(f)
        count = _read_u64(f)
        type_info = _GGUF_TYPES.get(elem_type)
        if type_info is not None and type_info[1] is not None:
            _, fmt, size = type_info
            raw = f.read(size * count)
            return list(struct.unpack(f"<{count}{fmt}", raw))
        return [_read_typed_value(f, elem_type) for _ in range(count)]

    type_info = _GGUF_TYPES.get(value_type)
    if type_info is None:
        raise ValueError(f"Unknown GGUF value type: {value_type}")
    _, fmt, size = type_info
    return struct.unpack(f"<{fmt}", f.read(size))[0]


def read_gguf_metadata(filepath: str, skip_large_arrays: bool = True) -> dict:
    """Read metadata key-value pairs from a GGUF file header without loading tensors."""
    metadata: dict[str, Any] = {}

    with open(filepath, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file (magic: {magic!r})")

        version = _read_u32(f)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")

        _tensor_count = _read_u64(f)
        metadata_kv_count = _read_u64(f)

        for _ in range(metadata_kv_count):
            key = _read_string(f)
            value_type = _read_u32(f)

            if skip_large_arrays and value_type == 9 and key.startswith(_SKIP_ARRAY_PREFIXES):
                elem_type = _read_u32(f)
                count = _read_u64(f)
                _skip_array_elements(f, elem_type, count)
                metadata[key] = f"<skipped array[{count}]>"
            elif skip_large_arrays and key == "tokenizer.chat_template" and value_type == 8:
                # Only record presence + small prefix instead of storing multi-KB template
                length = _read_u64(f)
                sample = f.read(min(64, length)).decode("utf-8", errors="replace")
                if length > 64:
                    f.seek(length - 64, os.SEEK_CUR)
                metadata[key] = sample
            else:
                metadata[key] = _read_typed_value(f, value_type)

    return metadata


# ── High-Level Architecture & KV Estimation ────────────────────────


def _int_val(meta: dict, key: str, default: int = 0) -> int:
    val = meta.get(key, default)
    try:
        return int(val)
    except (ValueError, TypeError):
        return default


def _float_val(meta: dict, key: str, default: float = 0.0) -> float:
    val = meta.get(key, default)
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def _empty_architecture() -> dict:
    return {
        "arch": "",
        "block_count": 0,
        "context_length": 0,
        "embedding_length": 0,
        "head_count": 0,
        "head_count_kv": 0,
        "key_length": 0,
        "value_length": 0,
        "key_length_swa": 0,
        "value_length_swa": 0,
        "shared_kv_layers": 0,
        "sliding_window": 0,
        "sliding_window_pattern": [],
        "size_label": "",
        "file_type": 0,
        "has_chat_template": False,
        "sampling_top_k": 0,
        "sampling_top_p": 0.0,
        "sampling_temp": 0.0,
    }


def get_model_architecture(filepath: str) -> dict:
    """Extract architecture, KV dimensions, SWA config, and sampling hints."""
    try:
        meta = read_gguf_metadata(filepath, skip_large_arrays=True)
    except (ValueError, OSError, struct.error):
        return _empty_architecture()

    arch = str(meta.get("general.architecture", ""))
    block_count = _int_val(meta, f"{arch}.block_count")
    embed_dim = _int_val(meta, f"{arch}.embedding_length")
    head_count = _int_val(meta, f"{arch}.attention.head_count")
    head_count_kv = _int_val(meta, f"{arch}.attention.head_count_kv") or head_count

    fallback_head_dim = int(embed_dim / head_count) if (embed_dim > 0 and head_count > 0) else 0
    key_length = _int_val(meta, f"{arch}.attention.key_length") or fallback_head_dim
    value_length = _int_val(meta, f"{arch}.attention.value_length") or key_length

    key_length_swa = _int_val(meta, f"{arch}.attention.key_length_swa") or key_length
    value_length_swa = _int_val(meta, f"{arch}.attention.value_length_swa") or value_length
    shared_kv_layers = _int_val(meta, f"{arch}.attention.shared_kv_layers")
    sliding_window = _int_val(meta, f"{arch}.attention.sliding_window")

    raw_pattern = meta.get(f"{arch}.attention.sliding_window_pattern", [])
    swa_pattern = [bool(x) for x in raw_pattern] if isinstance(raw_pattern, list) else []

    return {
        "arch": arch,
        "block_count": block_count,
        "context_length": _int_val(meta, f"{arch}.context_length"),
        "embedding_length": embed_dim,
        "head_count": head_count,
        "head_count_kv": head_count_kv,
        "key_length": key_length,
        "value_length": value_length,
        "key_length_swa": key_length_swa,
        "value_length_swa": value_length_swa,
        "shared_kv_layers": shared_kv_layers,
        "sliding_window": sliding_window,
        "sliding_window_pattern": swa_pattern,
        "size_label": str(meta.get("general.size_label", "")),
        "file_type": _int_val(meta, "general.file_type"),
        "has_chat_template": bool(meta.get("tokenizer.chat_template")),
        "sampling_top_k": _int_val(meta, "general.sampling.top_k"),
        "sampling_top_p": _float_val(meta, "general.sampling.top_p"),
        "sampling_temp": _float_val(meta, "general.sampling.temp"),
    }


def estimate_kv_cache_mb(
    arch_info: dict,
    n_ctx: int,
    kv_dtype: str = "f16",
    swa_full: bool = False,
) -> float:
    """
    Estimate total KV cache size in MB for a given context length, accounting for:
      - shared_kv_layers
      - separate key_length & value_length (plus SWA dimensions)
      - SWA cache capping (sliding_window + n_ubatch headroom when swa_full=False)
      - KV dtype quantization (f16, q8_0, q4_0)
    """
    n_layers = arch_info.get("block_count", 0)
    n_kv_heads = arch_info.get("head_count_kv", 0)
    k_len = arch_info.get("key_length", 0)
    v_len = arch_info.get("value_length", 0) or k_len
    if not all([n_layers, n_kv_heads, k_len]) or n_ctx <= 0:
        return 0.0

    bpe = _KV_DTYPE_BYTES.get(kv_dtype, 2.0)
    shared = arch_info.get("shared_kv_layers", 0)
    kv_layers = max(1, n_layers - shared)
    sliding_window = arch_info.get("sliding_window", 0)
    pattern = arch_info.get("sliding_window_pattern") or []

    if sliding_window > 0 and pattern and not swa_full:
        # Only the first `kv_layers` layers hold distinct KV caches when shared KV is active
        active_pattern = pattern[:kv_layers]
        swa_layers = sum(1 for is_swa in active_pattern if is_swa)
        full_layers = len(active_pattern) - swa_layers
        k_swa = arch_info.get("key_length_swa", 0) or k_len
        v_swa = arch_info.get("value_length_swa", 0) or v_len

        swa_cells = min(n_ctx, sliding_window + 256)
        full_bytes = full_layers * n_kv_heads * (k_len + v_len) * bpe * n_ctx
        swa_bytes = swa_layers * n_kv_heads * (k_swa + v_swa) * bpe * swa_cells
        return (full_bytes + swa_bytes) / (1024 * 1024)

    total_bytes = kv_layers * n_kv_heads * (k_len + v_len) * bpe * n_ctx
    return total_bytes / (1024 * 1024)


def estimate_fit_layers(
    file_size_mb: float,
    vram_free_mb: int,
    arch_info: dict,
    n_ctx: int,
    kv_dtype: str = "f16",
    compute_mb: int = 350,
    min_layers: int = 0,
) -> int:
    """Estimate how many model layers (-1 for all, 0 for CPU) fit inside free VRAM."""
    if vram_free_mb == 0:
        return -1

    block_count = arch_info.get("block_count", 0)
    if block_count == 0:
        needed = file_size_mb * 1.2 + compute_mb
        if vram_free_mb >= needed:
            return -1
        return max(1, int(32 * (vram_free_mb / needed))) if needed > 0 else -1

    per_layer_mb = file_size_mb / (block_count + 2) if file_size_mb > 0 else 0.0
    if per_layer_mb <= 0:
        return -1

    kv_mb = estimate_kv_cache_mb(arch_info, n_ctx=n_ctx, kv_dtype=kv_dtype, swa_full=False)
    available_for_weights = vram_free_mb - kv_mb - compute_mb
    if available_for_weights <= per_layer_mb:
        return min_layers

    layers_that_fit = int(available_for_weights / per_layer_mb)
    if layers_that_fit >= block_count:
        return -1

    if min_layers > 0:
        return max(min_layers, layers_that_fit)

    min_useful = max(1, block_count // 20)
    return 0 if layers_that_fit < min_useful else layers_that_fit
