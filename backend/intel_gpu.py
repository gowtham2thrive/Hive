"""
intel_gpu.py — Shared Intel GPU detection utilities (single + multi-GPU).

STDLIB ONLY — no llama_cpp or third-party dependencies — so this module
can be imported by gpu_detect.py before dependencies are installed.
"""

import os
import platform
import re
import shutil
import subprocess
from typing import Optional


# ── oneAPI Binary Discovery ────────────────────────────────────────


def find_oneapi_binary(binary_name: str) -> Optional[str]:
    """Search PATH and known Intel oneAPI install directories for a binary."""
    found = shutil.which(binary_name)
    if found:
        return found

    search_dirs = [
        r"C:\Program Files (x86)\Intel\oneAPI\compiler",
        r"C:\Program Files\Intel\oneAPI\compiler",
    ]
    for base_dir in search_dirs:
        if not os.path.isdir(base_dir):
            continue
        try:
            for version_dir in os.listdir(base_dir):
                bin_path = os.path.join(base_dir, version_dir, "bin", binary_name)
                for candidate in (bin_path, bin_path + ".exe"):
                    if os.path.isfile(candidate):
                        return candidate
        except OSError:
            continue
    return None


# ── Windows WMI / Registry Helpers ─────────────────────────────────


def _run_cmd(cmd: list[str], timeout: int = 5) -> Optional[subprocess.CompletedProcess]:
    """Run a command safely, returning None on any failure."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (FileNotFoundError, subprocess.TimeoutExpired, Exception):
        return None


def _classify_intel_gpu(name: str, vram_mb: int) -> str:
    """Classify an Intel GPU as discrete or integrated."""
    discrete_keywords = (
        "Arc", "A310", "A350", "A370", "A380", "A530", "A550",
        "A570", "A580", "A730", "A750", "A770", "B570", "B580",
    )
    name_lower = (name or "").lower()
    if any(kw.lower() in name_lower for kw in discrete_keywords):
        return "discrete"
    if vram_mb >= 4096:
        return "discrete"
    return "integrated"


def _detect_intel_via_wmi_combined() -> list[dict]:
    """Detect ALL Intel GPUs via WMI + 64-bit registry VRAM in a single PowerShell call."""
    if platform.system() != "Windows":
        return []

    ps_script = (
        "$gpus = Get-CimInstance Win32_VideoController | "
        "Where-Object { $_.Name -like '*Intel*' -and "
        "($_.Name -like '*Arc*' -or $_.Name -like '*Iris*' -or "
        "$_.Name -like '*Xe*' -or $_.Name -like '*UHD*' -or "
        "$_.Name -like '*Graphics*') }; "
        "foreach ($gpu in $gpus) { "
        "$name = $gpu.Name; "
        "$adapterRam = $gpu.AdapterRAM; "
        "$regVram = 0; "
        "Get-ChildItem "
        "'HKLM:\\SYSTEM\\ControlSet001\\Control\\Class"
        "\\{4d36e968-e325-11ce-bfc1-08002be10318}' "
        "-EA SilentlyContinue | ForEach-Object { "
        "$p = Get-ItemProperty $_.PSPath -EA SilentlyContinue; "
        "if ($p.DriverDesc -and $p.DriverDesc -eq $name) { "
        "$regVram = $p.'HardwareInformation.qwMemorySize' "
        "} }; "
        "Write-Output \"$name|$regVram|$adapterRam\" }"
    )

    proc = _run_cmd(["powershell", "-NoProfile", "-Command", ps_script], timeout=10)
    if not proc or proc.returncode != 0 or not proc.stdout.strip():
        return []

    results = []
    for line in proc.stdout.strip().splitlines():
        parts = line.split("|", 2)
        if len(parts) < 3:
            continue

        name = parts[0].strip()
        reg_vram_str = parts[1].strip()
        adapter_ram_str = parts[2].strip()

        vram_mb = 0
        if reg_vram_str and reg_vram_str != "0":
            try:
                vram_bytes = int(reg_vram_str)
                if vram_bytes > 0:
                    vram_mb = vram_bytes // (1024 * 1024)
            except (ValueError, TypeError):
                pass

        if vram_mb == 0 and adapter_ram_str:
            try:
                vram_bytes = int(adapter_ram_str)
                if vram_bytes > 0:
                    vram_mb = vram_bytes // (1024 * 1024)
            except (ValueError, TypeError):
                pass

        gpu_type = _classify_intel_gpu(name, vram_mb)
        results.append({
            "name": name,
            "vram_mb": vram_mb,
            "gpu_type": gpu_type,
        })

    # Prefer discrete GPUs first, then higher VRAM
    results.sort(key=lambda g: (1 if g["gpu_type"] == "discrete" else 0, g["vram_mb"]), reverse=True)
    return results


# ── sycl-ls / xpu-smi Detection ────────────────────────────────────


def _detect_intel_via_sycl_ls() -> dict:
    """Detect Intel GPU via sycl-ls (requires oneAPI installed)."""
    result = {"name": "", "has_oneapi": False, "detected": False}

    sycl_ls_path = find_oneapi_binary("sycl-ls")
    if not sycl_ls_path:
        if find_oneapi_binary("icx"):
            result["has_oneapi"] = True
        return result

    proc = _run_cmd([sycl_ls_path], timeout=5)
    if proc is None:
        result["has_oneapi"] = True
        return result

    if proc.returncode == 0:
        for line in proc.stdout.splitlines():
            if "Intel" in line and "gpu" in line.lower():
                raw = line.strip()
                if "," in raw:
                    name = raw.rsplit(",", 1)[-1].strip()
                elif "]" in raw:
                    name = raw.rsplit("]", 1)[-1].strip()
                else:
                    name = raw[:120]
                name = re.sub(r"\s+OpenCL\s+[\d.]+.*$", "", name).strip()
                result["name"] = name or raw[:80]
                result["has_oneapi"] = True
                result["detected"] = True
                break

        if not result["detected"]:
            result["has_oneapi"] = True

    return result


def _detect_intel_via_xpu_smi() -> dict:
    """Detect Intel GPU via xpu-smi tool."""
    result = {"name": "", "detected": False}
    if not shutil.which("xpu-smi"):
        return result

    proc = _run_cmd(["xpu-smi", "discovery"], timeout=5)
    if proc and proc.returncode == 0 and "Intel" in (proc.stdout or ""):
        for line in proc.stdout.splitlines():
            if "Device Name" in line:
                result["name"] = line.split(":")[-1].strip()[:80]
                result["detected"] = True
                break
    return result


# ── Public Orchestrators ───────────────────────────────────────────


def detect_all_intel_gpus() -> list[dict]:
    """Detect ALL Intel GPUs with discrete/integrated classification and oneAPI status."""
    sycl_info = _detect_intel_via_sycl_ls()
    has_oneapi = sycl_info["has_oneapi"]
    wmi_gpus = _detect_intel_via_wmi_combined()

    if not wmi_gpus:
        if sycl_info["detected"]:
            return [{
                "name": sycl_info["name"],
                "vram_mb": 0,
                "gpu_type": _classify_intel_gpu(sycl_info["name"], 0),
                "has_oneapi": has_oneapi,
                "backend": "sycl" if has_oneapi else "intel_no_oneapi",
            }]
        xpu_info = _detect_intel_via_xpu_smi()
        if xpu_info["detected"]:
            return [{
                "name": xpu_info["name"],
                "vram_mb": 0,
                "gpu_type": _classify_intel_gpu(xpu_info["name"], 0),
                "has_oneapi": has_oneapi,
                "backend": "sycl" if has_oneapi else "intel_no_oneapi",
            }]
        return []

    for gpu in wmi_gpus:
        gpu["has_oneapi"] = has_oneapi
        gpu["backend"] = "sycl" if has_oneapi else "intel_no_oneapi"
    return wmi_gpus


def detect_intel_gpu() -> dict:
    """Backward-compatible single-GPU summary returning the primary Intel GPU."""
    gpus = detect_all_intel_gpus()
    if not gpus:
        has_oneapi = (
            find_oneapi_binary("sycl-ls") is not None
            or find_oneapi_binary("icx") is not None
        )
        return {
            "name": "",
            "vram_mb": 0,
            "has_oneapi": has_oneapi,
            "backend": "",
            "detected": False,
        }

    best = gpus[0]
    return {
        "name": best["name"],
        "vram_mb": best["vram_mb"],
        "has_oneapi": best["has_oneapi"],
        "backend": best["backend"],
        "detected": True,
    }
