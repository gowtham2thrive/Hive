"""
hardware.py — Multi-vendor CPU, RAM, and GPU discovery with GGML / llama.cpp device reconciliation.

Fixes the critical mismatch where WMI/OS GPU enumeration order differs from
ggml_vulkan / llama_prepare_model_devices() indices, and accounts for llama.cpp
filtering out UMA/iGPUs when a discrete GPU is present.
"""

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Optional

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore[assignment]


@dataclass
class GPUDevice:
    """A single GPU device detected in the system."""

    index: int = 0
    ggml_index: Optional[int] = None
    llama_index: Optional[int] = None
    name: str = ""
    vendor: str = ""           # nvidia | intel | amd | apple | unknown
    gpu_type: str = "discrete" # discrete | integrated
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    backend: str = ""          # cuda | sycl | vulkan | metal | rocm | intel_no_oneapi | none
    usable_for_llama: bool = True
    exclusion_reason: str = ""
    benchmark_tps: float = 0.0
    benchmark_cached: bool = False


@dataclass
class HardwareProfile:
    """Complete hardware profile for dynamic optimization and UI status."""

    cpu_physical_cores: int = 1
    cpu_total_cores: int = 1
    ram_total_mb: int = 0
    ram_available_mb: int = 0
    gpu_backend: str = "none"
    gpu_name: str = "No GPU detected"
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    recommended_threads: int = 1
    recommended_threads_batch: int = 1
    recommended_batch: int = 512
    recommended_gpu_layers: int = 0
    flash_attn_supported: bool = False

    # Multi-GPU and verification fields
    gpu_index: int = 0          # llama_index of the primary GPU
    multi_gpu: bool = False
    all_gpus: list = field(default_factory=list)
    cuda_driver_version: str = ""
    installed_backend: str = "unknown"
    gpu_offload_supported: bool = False
    backend_mismatch: bool = False
    backend_mismatch_msg: str = ""

    # Intel legacy fields
    intel_gpu_raw_name: str = ""
    oneapi_available: bool = False

    # Multi-GPU inventory
    all_detected_gpus: list = field(default_factory=list)
    usable_gpus: list = field(default_factory=list)
    tensor_split: list = field(default_factory=list)
    multi_gpu_mode: str = "none"  # none | single | native | vulkan_unified
    total_vram_mb: int = 0
    total_vram_free_mb: int = 0
    cross_vendor_vulkan_ready: bool = False
    cross_vendor_message: str = ""


# ── Vendor Detectors (stdlib-only, shared with gpu_detect.py) ───────


def detect_nvidia_gpus() -> list[GPUDevice]:
    """Detect all NVIDIA GPUs via nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return []
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return []

    if result.returncode != 0 or not result.stdout.strip():
        return []

    gpus = []
    for line in result.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            try:
                gpus.append(
                    GPUDevice(
                        index=int(parts[0]),
                        name=parts[1],
                        vendor="nvidia",
                        gpu_type="discrete",
                        vram_total_mb=int(parts[2]),
                        vram_free_mb=int(parts[3]),
                        backend="cuda",
                    )
                )
            except (ValueError, IndexError):
                continue
    return gpus


def detect_intel_gpus(ram_available_mb: int = 0) -> list[GPUDevice]:
    """Detect all Intel GPUs via intel_gpu.py."""
    try:
        from backend.intel_gpu import detect_all_intel_gpus
    except ImportError:
        from intel_gpu import detect_all_intel_gpus  # type: ignore[import-untyped]

    intel_gpus = detect_all_intel_gpus()
    has_vulkaninfo = shutil.which("vulkaninfo") is not None
    devices = []

    for gpu in intel_gpus:
        vram_total = gpu.get("vram_mb", 0)
        gpu_type = gpu.get("gpu_type", "integrated")

        if gpu_type == "integrated" and ram_available_mb > 0:
            vram_free = min(vram_total or int(ram_available_mb * 0.5), int(ram_available_mb * 0.5))
        else:
            vram_free = vram_total

        if gpu.get("has_oneapi"):
            backend = "sycl"
        elif has_vulkaninfo:
            backend = "vulkan"
        else:
            backend = "intel_no_oneapi"

        devices.append(
            GPUDevice(
                index=len(devices),
                name=gpu["name"],
                vendor="intel",
                gpu_type=gpu_type,
                vram_total_mb=vram_total,
                vram_free_mb=vram_free,
                backend=backend,
            )
        )
    return devices


def detect_amd_gpus() -> list[GPUDevice]:
    """Detect AMD GPUs via rocm-smi / rocminfo."""
    if not (shutil.which("rocm-smi") or shutil.which("rocminfo")):
        return []

    gpu_name = "AMD GPU (ROCm)"
    vram_total = 0
    vram_free = 0
    try:
        result = subprocess.run(
            ["rocm-smi", "--showproductname"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                if "Card" in line or "GPU" in line:
                    parts = line.split(":")
                    if len(parts) >= 2 and parts[-1].strip():
                        gpu_name = parts[-1].strip()
                        break

        vram_result = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if vram_result.returncode == 0:
            for line in vram_result.stdout.splitlines():
                if "Total" in line:
                    m = re.search(r"(\d+)", line)
                    if m:
                        val = int(m.group(1))
                        vram_total = val // (1024 * 1024) if val > 1_000_000 else val
                elif "Used" in line:
                    m = re.search(r"(\d+)", line)
                    if m:
                        val = int(m.group(1))
                        used = val // (1024 * 1024) if val > 1_000_000 else val
                        vram_free = max(0, vram_total - used)
    except Exception:
        pass

    return [
        GPUDevice(
            index=0,
            name=gpu_name,
            vendor="amd",
            gpu_type="discrete",
            vram_total_mb=vram_total,
            vram_free_mb=vram_free,
            backend="rocm" if platform.system() == "Linux" else "vulkan",
        )
    ]


def detect_apple_gpus() -> list[GPUDevice]:
    """Detect Apple Silicon / Metal GPUs."""
    if platform.system() != "Darwin":
        return []
    try:
        result = subprocess.run(
            ["system_profiler", "SPDisplaysDataType"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if "Metal" not in result.stdout:
            return []
    except Exception:
        return []

    gpu_name = "Apple Silicon (Metal)"
    for line in result.stdout.splitlines():
        s = line.strip()
        if "Chip" in s or "Chipset Model" in s:
            chip = s.split(":")[-1].strip()
            if chip:
                gpu_name = f"{chip} (Metal)"
                break

    return [
        GPUDevice(
            index=0,
            name=gpu_name,
            vendor="apple",
            gpu_type="discrete",
            vram_total_mb=0,
            vram_free_mb=0,
            backend="metal",
        )
    ]


def detect_vulkan_gpus(already_found: list[GPUDevice]) -> list[GPUDevice]:
    """Detect extra Vulkan-capable GPUs not already covered by vendor detectors."""
    if not shutil.which("vulkaninfo"):
        return []

    known_names = {g.name.lower() for g in already_found}
    try:
        result = subprocess.run(
            ["vulkaninfo", "--summary"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode != 0:
            result = subprocess.run(
                ["vulkaninfo"],
                capture_output=True,
                text=True,
                timeout=10,
            )
        if result.returncode != 0:
            return []
    except Exception:
        return []

    extras = []
    for line in result.stdout.splitlines():
        if "deviceName" not in line:
            continue
        parts = line.split("=")
        if len(parts) < 2:
            continue
        name = parts[-1].strip()[:80]
        name_lower = name.lower()
        if any(kn in name_lower or name_lower in kn for kn in known_names):
            continue
        if any(sw in name_lower for sw in ("llvmpipe", "swrast", "lavapipe", "microsoft basic")):
            continue
        extras.append(
            GPUDevice(
                index=len(already_found) + len(extras),
                name=name,
                vendor="unknown",
                gpu_type="discrete",
                vram_total_mb=0,
                vram_free_mb=0,
                backend="vulkan",
            )
        )
    return extras


# ── Live GGML / llama.cpp Device Probe ─────────────────────────────

_PROBE_SCRIPT = r"""
import ctypes, json, os, sys
try:
    import llama_cpp
except Exception:
    print("[]")
    sys.exit(0)

pkg = os.path.dirname(llama_cpp.__file__)
lib_dir = os.path.join(pkg, "lib")
search_dirs = [lib_dir, pkg]

def find_lib(names):
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if f.lower() in names:
                return os.path.join(d, f)
    return None

ggml_p = find_lib({"ggml.dll", "libggml.so", "libggml.dylib"})
base_p = find_lib({"ggml-base.dll", "libggml-base.so", "libggml-base.dylib"}) or ggml_p
if not ggml_p or not base_p:
    print("[]")
    sys.exit(0)

ggml = ctypes.CDLL(ggml_p)
base = ctypes.CDLL(base_p) if base_p != ggml_p else ggml
if hasattr(ggml, "ggml_backend_load_all"):
    ggml.ggml_backend_load_all()
if not (hasattr(ggml, "ggml_backend_dev_count") and hasattr(ggml, "ggml_backend_dev_get")):
    print("[]")
    sys.exit(0)

ggml.ggml_backend_dev_get.restype = ctypes.c_void_p
base.ggml_backend_dev_name.argtypes = [ctypes.c_void_p]
base.ggml_backend_dev_name.restype = ctypes.c_char_p
base.ggml_backend_dev_description.argtypes = [ctypes.c_void_p]
base.ggml_backend_dev_description.restype = ctypes.c_char_p
base.ggml_backend_dev_type.argtypes = [ctypes.c_void_p]
base.ggml_backend_dev_type.restype = ctypes.c_int
base.ggml_backend_dev_memory.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)
]

out = []
cnt = ggml.ggml_backend_dev_count()
for i in range(cnt):
    d = ggml.ggml_backend_dev_get(i)
    dev_type = int(base.ggml_backend_dev_type(d))
    if dev_type == 0:  # CPU device
        continue
    name = (base.ggml_backend_dev_name(d) or b"").decode("utf-8", errors="replace")
    desc = (base.ggml_backend_dev_description(d) or b"").decode("utf-8", errors="replace")
    fm, tm = ctypes.c_size_t(), ctypes.c_size_t()
    base.ggml_backend_dev_memory(d, ctypes.byref(fm), ctypes.byref(tm))
    out.append({
        "ggml_index": len(out),
        "backend_name": name,
        "description": desc,
        "dev_type": dev_type,  # 1 = discrete GPU, 2 = integrated UMA GPU
        "free_mb": int(fm.value // (1024 * 1024)),
        "total_mb": int(tm.value // (1024 * 1024)),
    })
print(json.dumps(out))
"""


def probe_ggml_devices() -> list[dict]:
    """Probe actual ggml backend devices in an isolated subprocess."""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _PROBE_SCRIPT],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            # Take last JSON line (ggml_vulkan may print diagnostics before JSON)
            for line in reversed(proc.stdout.strip().splitlines()):
                line_s = line.strip()
                if line_s.startswith("[") and line_s.endswith("]"):
                    data = json.loads(line_s)
                    if isinstance(data, list):
                        return data
    except Exception:
        pass
    return []


def _norm_gpu_name(name: str) -> str:
    cleaned = (name or "").lower()
    for token in ("(r)", "(tm)", "(c)", "graphics", "corporation", "nvidia", "amd", "intel"):
        cleaned = cleaned.replace(token, " ")
    return " ".join(cleaned.split())


def _backend_from_ggml_name(backend_name: str) -> str:
    b = (backend_name or "").lower()
    if "cuda" in b:
        return "cuda"
    if "vulkan" in b:
        return "vulkan"
    if "sycl" in b:
        return "sycl"
    if "metal" in b:
        return "metal"
    if "rocm" in b or "hip" in b:
        return "rocm"
    return "vulkan"


def reconcile_ggml_devices(
    detected: list[GPUDevice],
    ggml_devices: list[dict],
) -> list[GPUDevice]:
    """
    Align vendor-detected GPUs with ggml's live device list and llama.cpp's
    llama_prepare_model_devices() index mapping.

    Crucially: when at least one discrete device (dev_type == 1) exists in ggml,
    llama.cpp filters out integrated UMA devices (dev_type == 2), so discrete
    devices map sequentially to llama_index = 0..k-1.
    """
    devices = [GPUDevice(**vars(g)) for g in detected]

    if not ggml_devices:
        # Offline fallback before llama_cpp is installed: still assign logical llama_index
        discrete = [g for g in devices if g.gpu_type == "discrete" and g.backend not in ("", "none", "intel_no_oneapi")]
        targets = discrete if discrete else [g for g in devices if g.backend not in ("", "none", "intel_no_oneapi")]
        for idx, g in enumerate(targets):
            g.llama_index = idx
            g.usable_for_llama = True
        for g in devices:
            if g not in targets:
                g.usable_for_llama = False
                if discrete and g.gpu_type == "integrated":
                    g.exclusion_reason = "Integrated GPU excluded when discrete GPU is present"
        return devices

    has_discrete_ggml = any(gd.get("dev_type") == 1 for gd in ggml_devices)
    llama_counter = 0

    for gd in ggml_devices:
        desc = gd.get("description", "")
        norm_desc = _norm_gpu_name(desc)
        dev_type = gd.get("dev_type", 1)
        ggml_idx = gd.get("ggml_index", 0)
        compiled_backend = _backend_from_ggml_name(gd.get("backend_name", ""))
        is_discrete = dev_type == 1

        if has_discrete_ggml and not is_discrete:
            assigned_llama_idx = None
            usable = False
            reason = "Integrated UMA GPU excluded by llama.cpp while discrete GPU is active"
        else:
            assigned_llama_idx = llama_counter
            llama_counter += 1
            usable = True
            reason = ""

        # Match existing GPUDevice
        matched: Optional[GPUDevice] = None
        for g in devices:
            if g.ggml_index is not None:
                continue
            norm_g = _norm_gpu_name(g.name)
            if norm_desc and norm_g and (norm_desc in norm_g or norm_g in norm_desc):
                matched = g
                break

        if matched is None:
            matched = GPUDevice(
                index=len(devices),
                name=desc or gd.get("backend_name", "GPU"),
                vendor="intel" if "intel" in desc.lower() else "nvidia" if "nvidia" in desc.lower() else "amd" if "amd" in desc.lower() or "radeon" in desc.lower() else "unknown",
                gpu_type="discrete" if is_discrete else "integrated",
                vram_total_mb=gd.get("total_mb", 0),
                vram_free_mb=gd.get("free_mb", 0),
                backend=compiled_backend,
            )
            devices.append(matched)
        else:
            matched.gpu_type = "discrete" if is_discrete else "integrated"
            matched.backend = compiled_backend
            if gd.get("total_mb", 0) > 0:
                matched.vram_total_mb = gd["total_mb"]
            if gd.get("free_mb", 0) > 0:
                matched.vram_free_mb = gd["free_mb"]

        matched.ggml_index = ggml_idx
        matched.llama_index = assigned_llama_idx
        matched.usable_for_llama = usable
        matched.exclusion_reason = reason

    # Any vendor-detected GPUs absent from ggml are not usable by current llama.cpp build
    for g in devices:
        if g.ggml_index is None:
            g.usable_for_llama = False
            if not g.exclusion_reason:
                g.exclusion_reason = "Not exposed by active llama.cpp backend"

    return devices


# ── Verification Wrapper ───────────────────────────────────────────


def verify_gpu_support() -> dict:
    """Delegate GPU binary verification to gpu_detect.check_installed_gpu_support."""
    from backend.gpu_detect import check_installed_gpu_support

    return check_installed_gpu_support(fresh_subprocess=True)


# ── Full Hardware Detection ────────────────────────────────────────


def detect_hardware() -> HardwareProfile:
    """Scan CPU, RAM, and multi-vendor GPUs, reconciled against ggml."""
    profile = HardwareProfile()

    # CPU
    if psutil is not None:
        try:
            profile.cpu_physical_cores = psutil.cpu_count(logical=False) or 1
            profile.cpu_total_cores = psutil.cpu_count(logical=True) or 1
        except Exception:
            profile.cpu_physical_cores = os.cpu_count() or 1
            profile.cpu_total_cores = profile.cpu_physical_cores
    else:
        profile.cpu_physical_cores = os.cpu_count() or 1
        profile.cpu_total_cores = profile.cpu_physical_cores

    # Reserve 2 cores for OS/uvicorn/browser on decode; 1 core on batch prefill
    profile.recommended_threads = max(1, profile.cpu_physical_cores - 2)
    profile.recommended_threads_batch = max(1, profile.cpu_physical_cores - 1)

    # RAM
    if psutil is not None:
        try:
            mem = psutil.virtual_memory()
            profile.ram_total_mb = int(mem.total / (1024 * 1024))
            profile.ram_available_mb = int(mem.available / (1024 * 1024))
        except Exception:
            pass

    profile.recommended_batch = 1024 if profile.ram_available_mb > 8192 else 512

    # Multi-vendor GPU scan
    all_gpus: list[GPUDevice] = []
    nvidia_gpus = detect_nvidia_gpus()
    all_gpus.extend(nvidia_gpus)

    if nvidia_gpus:
        try:
            header = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=5)
            if header.returncode == 0:
                m = re.search(r"CUDA Version:\s+(\d+\.\d+)", header.stdout)
                if m:
                    profile.cuda_driver_version = m.group(1)
        except Exception:
            pass

    intel_gpus = detect_intel_gpus(ram_available_mb=profile.ram_available_mb)
    all_gpus.extend(intel_gpus)

    amd_gpus = detect_amd_gpus()
    all_gpus.extend(amd_gpus)

    apple_gpus = detect_apple_gpus()
    all_gpus.extend(apple_gpus)

    vulkan_extras = detect_vulkan_gpus(already_found=all_gpus)
    all_gpus.extend(vulkan_extras)

    # Reconcile with live ggml device probe when llama_cpp is installed
    gpu_check = verify_gpu_support()
    profile.installed_backend = gpu_check.get("method", "unknown")
    profile.gpu_offload_supported = bool(gpu_check.get("gpu_offload_supported", False))

    ggml_devices = probe_ggml_devices() if gpu_check.get("installed") else []
    reconciled = reconcile_ggml_devices(all_gpus, ggml_devices)
    for idx, g in enumerate(reconciled):
        g.index = idx

    profile.all_detected_gpus = reconciled

    # Check Intel legacy metadata
    for g in reconciled:
        if g.vendor == "intel":
            profile.intel_gpu_raw_name = g.name
            from backend.intel_gpu import find_oneapi_binary

            profile.oneapi_available = find_oneapi_binary("icx") is not None
            break

    # Select usable GPUs for llama.cpp
    usable = [
        g
        for g in reconciled
        if g.usable_for_llama and g.backend not in ("", "none", "intel_no_oneapi")
    ]
    profile.usable_gpus = usable

    if usable:
        # Prefer discrete over integrated, then most free VRAM
        best = max(
            usable,
            key=lambda g: (1 if g.gpu_type == "discrete" else 0, g.vram_free_mb, g.vram_total_mb),
        )
        profile.gpu_backend = best.backend
        profile.gpu_name = best.name
        profile.gpu_index = best.llama_index if best.llama_index is not None else 0
        profile.vram_total_mb = best.vram_total_mb
        profile.vram_free_mb = best.vram_free_mb
        profile.recommended_gpu_layers = -1
        # Flash attention supported across CUDA, Metal, ROCm, SYCL, and Vulkan in modern llama.cpp
        profile.flash_attn_supported = best.backend in ("cuda", "metal", "rocm", "sycl", "vulkan")
        profile.multi_gpu = len(usable) > 1
        profile.total_vram_mb = sum(g.vram_total_mb for g in usable)
        profile.total_vram_free_mb = sum(g.vram_free_mb for g in usable)

        if len(usable) >= 2:
            vendors = {g.vendor for g in usable if g.vendor}
            profile.multi_gpu_mode = "native" if len(vendors) <= 1 else "vulkan_unified"
        else:
            profile.multi_gpu_mode = "single"
    else:
        intel_no_oneapi = [g for g in reconciled if g.backend == "intel_no_oneapi"]
        if intel_no_oneapi:
            g0 = intel_no_oneapi[0]
            profile.gpu_backend = "intel_no_oneapi"
            profile.gpu_name = f"{g0.name} (CPU mode — GPU backend not built)"
            profile.vram_total_mb = g0.vram_total_mb
            profile.vram_free_mb = g0.vram_free_mb
        else:
            profile.gpu_backend = "none"
            profile.gpu_name = "No GPU - running on CPU"
        profile.recommended_gpu_layers = 0

    profile.all_gpus = [
        {
            "index": g.index,
            "ggml_index": g.ggml_index,
            "llama_index": g.llama_index,
            "name": g.name,
            "vendor": g.vendor,
            "type": g.gpu_type,
            "backend": g.backend,
            "vram_total_mb": g.vram_total_mb,
            "vram_free_mb": g.vram_free_mb,
            "usable_for_llama": g.usable_for_llama,
            "exclusion_reason": g.exclusion_reason,
        }
        for g in reconciled
    ]

    # Backend mismatch assessment
    has_hw_gpu = profile.gpu_backend not in ("none", "intel_no_oneapi")
    if has_hw_gpu and not profile.gpu_offload_supported:
        profile.backend_mismatch = True
        if profile.oneapi_available and profile.gpu_backend == "sycl":
            profile.backend_mismatch_msg = (
                f"GPU detected ({profile.gpu_name}) but llama-cpp-python needs to be "
                "rebuilt with GPU support. Use 'Rebuild GPU Backend' to fix."
            )
        else:
            profile.backend_mismatch_msg = (
                f"GPU detected ({profile.gpu_name}) but llama-cpp-python was installed "
                "without GPU support. Use 'Rebuild GPU Backend' or delete .gpu_backend and restart."
            )
    elif profile.gpu_backend == "intel_no_oneapi":
        profile.backend_mismatch = True
        profile.backend_mismatch_msg = (
            f"{profile.gpu_name} — Install Intel oneAPI Base Toolkit or click "
            "'Rebuild GPU Backend' for Vulkan GPU acceleration."
        )

    return profile
