"""
gpu_detect.py — Unified GPU build toolchain installer, builder, marker manager, and CLI.

Hardware detection and GPU offload probing live in backend/hardware.py.
This module owns the single build/install pipeline shared by both start.bat
(--ensure-backend) and the SSE API route (routes/gpu_setup.py).
"""

import configparser
import datetime
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from typing import Callable, Optional

if __package__ is None:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.config import BUILD_LOG_PATH, GPU_MARKER_PATH, PROJECT_ROOT
from backend.hardware import (
    probe_llama_support,
    recommend_install_backend,
    verify_gpu_support,
)

WHEEL_BASE_URL = "https://abetlen.github.io/llama-cpp-python/whl"


def _tools_dir() -> str:
    return os.path.join(PROJECT_ROOT, ".build_tools")


def apply_longpaths_env(env: dict) -> dict:
    """Ensure git subprocesses inside pip handle long paths on Windows."""
    env["GIT_CONFIG_COUNT"] = "1"
    env["GIT_CONFIG_KEY_0"] = "core.longpaths"
    env["GIT_CONFIG_VALUE_0"] = "true"
    return env


def write_gpu_marker(backend: str, gpu_offload: bool) -> None:
    """Persist the active GPU backend and verified offload status to .gpu_backend."""
    try:
        with open(GPU_MARKER_PATH, "w", encoding="utf-8") as f:
            f.write(f"[backend]\ntype={backend}\ngpu_offload={gpu_offload}\n")
    except OSError:
        pass


def read_gpu_marker() -> Optional[dict]:
    """Read .gpu_backend if present, returning {'type': str, 'gpu_offload': bool}."""
    if not os.path.isfile(GPU_MARKER_PATH):
        return None
    parser = configparser.ConfigParser()
    try:
        parser.read(GPU_MARKER_PATH, encoding="utf-8")
        if not parser.has_section("backend"):
            return None
        b_type = parser.get("backend", "type", fallback="cpu").strip()
        offload_raw = parser.get("backend", "gpu_offload", fallback="False").strip()
        return {"type": b_type, "gpu_offload": offload_raw.lower() == "true"}
    except (configparser.Error, OSError):
        return None


def check_installed_gpu_support(fresh_subprocess: bool = False) -> dict:
    """Verify installed llama-cpp-python GPU offload support via hardware.verify_gpu_support."""
    del fresh_subprocess
    return verify_gpu_support()


def write_build_log(label: str, proc: subprocess.CompletedProcess) -> None:
    """Append build output to build_log.txt for debugging failed builds."""
    try:
        with open(BUILD_LOG_PATH, "a", encoding="utf-8", errors="replace") as f:
            f.write(f"\n{'=' * 72}\n")
            f.write(f"[{datetime.datetime.now().isoformat()}] {label}\n")
            f.write(f"Exit code: {proc.returncode}\n")
            f.write(f"{'─' * 72}\n")
            if proc.stdout:
                f.write("STDOUT:\n")
                f.write(proc.stdout[-5000:] if len(proc.stdout) > 5000 else proc.stdout)
                f.write("\n")
            if proc.stderr:
                f.write("STDERR:\n")
                f.write(proc.stderr[-5000:] if len(proc.stderr) > 5000 else proc.stderr)
                f.write("\n")
            f.write(f"{'=' * 72}\n")
    except OSError:
        pass


def extract_build_errors(proc: subprocess.CompletedProcess) -> str:
    """Extract concise failure lines from a compiler/pip CompletedProcess."""
    combined = (proc.stderr or "") + "\n" + (proc.stdout or "")
    keywords = (
        "error:",
        "error at",
        "fatal error",
        "failed to build",
        "cannot find",
        "not found",
        "*** ",
        "no rule to make target",
    )
    error_lines = [
        line.strip()[:200]
        for line in combined.splitlines()
        if line.strip()
        and any(kw in line.lower() for kw in keywords)
        and "warning" not in line.lower()
        and "note:" not in line.lower()
    ]
    if error_lines:
        return "\n".join(list(dict.fromkeys(error_lines[-10:]))[-5:])
    lines = [l.strip() for l in combined.strip().splitlines() if l.strip()]
    return "\n".join(lines[-4:]) if lines else "Unknown build error"


# ── Build Tool & SDK Discovery / Setup ─────────────────────────────


def find_setvars_bat() -> Optional[str]:
    for base in (r"C:\Program Files (x86)\Intel\oneAPI", r"C:\Program Files\Intel\oneAPI"):
        candidate = os.path.join(base, "setvars.bat")
        if os.path.isfile(candidate):
            return candidate
    return None


def find_vcvars() -> Optional[str]:
    """Find Visual Studio vcvarsall.bat to configure the MSVC x64 environment."""
    vs_paths = (
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvarsall.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvarsall.bat",
    )
    for path in vs_paths:
        if os.path.isfile(path):
            return path

    vswhere = r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
    if os.path.isfile(vswhere):
        try:
            proc = subprocess.run(
                [
                    vswhere, "-latest", "-property", "installationPath",
                    "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                ],
                capture_output=True, text=True, timeout=10,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                vcvars = os.path.join(proc.stdout.strip(), "VC", "Auxiliary", "Build", "vcvarsall.bat")
                if os.path.isfile(vcvars):
                    return vcvars
        except Exception:
            pass
    return None


def get_mingw_bin() -> Optional[str]:
    """Return cached portable MinGW-w64 bin directory if present."""
    tools_dir = _tools_dir()
    mingw_bin = os.path.join(tools_dir, "mingw64", "bin")
    if os.path.isfile(os.path.join(mingw_bin, "g++.exe")):
        return mingw_bin
    if os.path.isdir(tools_dir):
        try:
            for name in os.listdir(tools_dir):
                candidate = os.path.join(tools_dir, name, "bin", "g++.exe")
                if os.path.isfile(candidate):
                    return os.path.dirname(candidate)
        except OSError:
            pass
    return None


def download_mingw() -> Optional[str]:
    """Download and extract portable WinLibs MinGW-w64 into .build_tools/."""
    existing = get_mingw_bin()
    if existing:
        os.environ["PATH"] = existing + os.pathsep + os.environ.get("PATH", "")
        return existing

    tools_dir = _tools_dir()
    os.makedirs(tools_dir, exist_ok=True)
    download_url = None
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/brechtsanders/winlibs_mingw/releases/latest",
            headers={"Accept": "application/vnd.github.v3+json"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
            for asset in data.get("assets", []):
                name = asset["name"]
                if "x86_64" in name and name.endswith(".zip") and "llvm" not in name.lower() and "i686" not in name:
                    download_url = asset["browser_download_url"]
                    break
    except Exception:
        pass

    if not download_url:
        download_url = (
            "https://github.com/brechtsanders/winlibs_mingw/releases/download/"
            "16.1.0posix-14.0.0-ucrt-r3/"
            "winlibs-x86_64-posix-seh-gcc-16.1.0-mingw-w64ucrt-14.0.0-r3.zip"
        )

    zip_path = os.path.join(tools_dir, "mingw64.zip")
    try:
        urllib.request.urlretrieve(download_url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tools_dir)
        found = get_mingw_bin()
        if found:
            os.environ["PATH"] = found + os.pathsep + os.environ.get("PATH", "")
        return found
    except Exception:
        return None
    finally:
        if os.path.isfile(zip_path):
            try:
                os.remove(zip_path)
            except OSError:
                pass


def get_vulkan_sdk_dir() -> Optional[str]:
    """Return an active or portable Vulkan SDK directory with headers, lib, and shader compiler."""
    def _has_shader_compiler(base: str) -> bool:
        return any(
            os.path.isfile(os.path.join(base, "Bin", exe))
            for exe in ("glslc.exe", "glslangValidator.exe")
        )

    env_sdk = os.environ.get("VULKAN_SDK")
    if (
        env_sdk
        and os.path.isdir(env_sdk)
        and os.path.isfile(os.path.join(env_sdk, "Include", "vulkan", "vulkan.h"))
        and _has_shader_compiler(env_sdk)
    ):
        return env_sdk

    sdk_dir = os.path.join(_tools_dir(), "vulkan_sdk")
    if (
        os.path.isfile(os.path.join(sdk_dir, "Include", "vulkan", "vulkan.h"))
        and os.path.isfile(os.path.join(sdk_dir, "Lib", "vulkan-1.lib"))
        and _has_shader_compiler(sdk_dir)
    ):
        return sdk_dir
    return None


def setup_vulkan_sdk() -> Optional[str]:
    """Provision minimal Vulkan SDK (headers, import lib via gendef/dlltool, glslangValidator)."""
    existing = get_vulkan_sdk_dir()
    if existing:
        os.environ["VULKAN_SDK"] = existing
        return existing

    tools_dir = _tools_dir()
    sdk_dir = os.path.join(tools_dir, "vulkan_sdk")
    include_dir = os.path.join(sdk_dir, "Include")
    lib_dir = os.path.join(sdk_dir, "Lib")
    bin_dir = os.path.join(sdk_dir, "Bin")
    os.makedirs(include_dir, exist_ok=True)
    os.makedirs(lib_dir, exist_ok=True)
    os.makedirs(bin_dir, exist_ok=True)

    # 1. Vulkan Headers
    if not os.path.isfile(os.path.join(include_dir, "vulkan", "vulkan.h")):
        zip_path = os.path.join(tools_dir, "vulkan_headers.zip")
        try:
            headers_url = "https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/v1.4.318.zip"
            try:
                req = urllib.request.Request(
                    "https://api.github.com/repos/KhronosGroup/Vulkan-Headers/releases/latest",
                    headers={"Accept": "application/vnd.github.v3+json"},
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    tag = json.loads(resp.read())["tag_name"]
                    headers_url = f"https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/{tag}.zip"
            except Exception:
                pass

            urllib.request.urlretrieve(headers_url, zip_path)
            include_abs = os.path.abspath(include_dir)
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.namelist():
                    if "/include/" in member and not member.endswith("/"):
                        parts = member.split("/include/", 1)
                        if len(parts) == 2:
                            target = os.path.abspath(os.path.join(include_abs, parts[1].replace("/", os.sep)))
                            if os.path.commonpath([include_abs, target]) != include_abs:
                                continue
                            os.makedirs(os.path.dirname(target), exist_ok=True)
                            with zf.open(member) as src, open(target, "wb") as dst:
                                dst.write(src.read())
            if not os.path.isfile(os.path.join(include_dir, "vulkan", "vulkan.h")):
                return None
        except Exception:
            return None
        finally:
            if os.path.isfile(zip_path):
                try:
                    os.remove(zip_path)
                except OSError:
                    pass

    # 2. Import library from system vulkan-1.dll via MinGW gendef + dlltool
    if not os.path.isfile(os.path.join(lib_dir, "vulkan-1.lib")):
        vulkan_dll = next(
            (
                os.path.join(d, "vulkan-1.dll")
                for d in (r"C:\Windows\System32", r"C:\Windows\SysWOW64")
                if os.path.isfile(os.path.join(d, "vulkan-1.dll"))
            ),
            None,
        )
        mingw_bin = get_mingw_bin()
        if not vulkan_dll or not mingw_bin:
            return None

        gendef = os.path.join(mingw_bin, "gendef.exe")
        dlltool = os.path.join(mingw_bin, "dlltool.exe")
        if not (os.path.isfile(gendef) and os.path.isfile(dlltool)):
            return None
        try:
            def_proc = subprocess.run([gendef, "-", vulkan_dll], capture_output=True, text=True, timeout=30)
            if def_proc.returncode != 0 or not def_proc.stdout:
                return None
            def_path = os.path.join(lib_dir, "vulkan-1.def")
            with open(def_path, "w", encoding="utf-8") as f:
                f.write(def_proc.stdout)
            lib_path = os.path.join(lib_dir, "vulkan-1.lib")
            subprocess.run(
                [dlltool, "-d", def_path, "-l", lib_path, "-D", "vulkan-1.dll"],
                capture_output=True, text=True, timeout=30,
            )
            if not os.path.isfile(lib_path):
                return None
        except Exception:
            return None

    # 3. glslangValidator shader compiler
    if not (
        os.path.isfile(os.path.join(bin_dir, "glslc.exe"))
        or os.path.isfile(os.path.join(bin_dir, "glslangValidator.exe"))
    ):
        zip_path = os.path.join(tools_dir, "glslang.zip")
        try:
            glslang_url = "https://github.com/KhronosGroup/glslang/releases/download/master-tot/glslang-master-windows-x64-Release.zip"
            req = urllib.request.Request(glslang_url, headers={"User-Agent": "Hive-Installer"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(zip_path, "wb") as f:
                f.write(resp.read())
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.namelist():
                    if member.split("/")[-1].lower() == "glslangvalidator.exe":
                        with open(os.path.join(bin_dir, "glslangValidator.exe"), "wb") as out_f:
                            out_f.write(zf.read(member))
                        break
            if not os.path.isfile(os.path.join(bin_dir, "glslangValidator.exe")):
                return None
        except Exception:
            return None
        finally:
            if os.path.isfile(zip_path):
                try:
                    os.remove(zip_path)
                except OSError:
                    pass

    os.environ["VULKAN_SDK"] = sdk_dir
    return sdk_dir


# ── Unified Build & Install Pipeline ───────────────────────────────


def run_gpu_rebuild(
    emit: Optional[Callable[[dict], None]] = None,
    was_loaded_in_proc: bool = False,
) -> dict:
    """
    Single unified GPU source-build orchestrator (SYCL -> Vulkan) shared by
    both the SSE rebuild endpoint and the CLI launcher.
    """
    def _send(step: str, progress: int, detail: str, status: str = "running", **extra) -> None:
        if emit:
            emit({"step": step, "progress": progress, "detail": detail, "status": status, **extra})

    _send("prerequisites", 5, "Checking system build prerequisites...")
    scripts_dir = os.path.join(os.path.dirname(sys.executable), "Scripts")
    has_cmake = shutil.which("cmake") is not None or os.path.isfile(os.path.join(scripts_dir, "cmake.exe"))
    if not has_cmake:
        _send("prerequisites", 8, "Installing CMake build tool...")
        cmake_proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "cmake", "--quiet"],
            capture_output=True, text=True, timeout=180,
        )
        if cmake_proc.returncode != 0:
            err = (cmake_proc.stderr or cmake_proc.stdout or "CMake install failed")[:200]
            _send("prerequisites", 0, f"Failed to install CMake: {err}", status="error")
            return {"success": False, "error": err, "gpu_offload": False}

    setvars_bat = find_setvars_bat()
    has_oneapi = setvars_bat is not None
    _send("prerequisites", 12, "Intel oneAPI found" if has_oneapi else "Intel oneAPI not installed (using Vulkan path)")

    vcvars = find_vcvars()
    has_msvc = vcvars is not None
    _send("prerequisites", 16, "MSVC Build Tools found" if has_msvc else "MSVC not found — checking GCC / MinGW")

    local_mingw = get_mingw_bin()
    has_mingw = local_mingw is not None
    has_system_gcc = shutil.which("g++") is not None

    if not has_msvc and not has_mingw and not has_system_gcc:
        _send("prerequisites", 22, "Downloading portable MinGW C++ compiler...")
        local_mingw = download_mingw()
        if not local_mingw:
            err = "Failed to obtain C++ compiler. Install Visual Studio Build Tools or MinGW-w64."
            _send("prerequisites", 0, err, status="error")
            return {"success": False, "error": err, "gpu_offload": False}
        has_mingw = True

    chosen_backend = "vulkan"
    build_success = False

    # Attempt SYCL when oneAPI + MSVC are both present
    if has_oneapi and has_msvc:
        _send("build", 32, "Building with Intel SYCL (this may take 5–15 minutes)...")
        sycl_env = apply_longpaths_env(os.environ.copy())
        if os.path.isdir(scripts_dir) and scripts_dir not in sycl_env.get("PATH", ""):
            sycl_env["PATH"] = scripts_dir + os.pathsep + sycl_env.get("PATH", "")
        build_cmd = (
            f'call "{setvars_bat}" --force > nul 2>&1 && '
            f'call "{vcvars}" x64 > nul 2>&1 && '
            f'set "CMAKE_ARGS=-DGGML_SYCL=on -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx" && '
            f'"{sys.executable}" -m pip install llama-cpp-python --upgrade --force-reinstall --no-cache-dir'
        )
        try:
            proc = subprocess.run(build_cmd, capture_output=True, text=True, timeout=1200, shell=True, env=sycl_env)
            write_build_log("SYCL build", proc)
            if proc.returncode == 0:
                build_success = True
                chosen_backend = "sycl"
                _send("build", 85, "SYCL build succeeded!")
            else:
                _send("build", 42, "SYCL build failed — falling back to Vulkan...")
        except subprocess.TimeoutExpired:
            _send("build", 42, "SYCL build timed out — falling back to Vulkan...")

    # Vulkan source build
    if not build_success:
        _send("build", 48, "Setting up portable Vulkan SDK...")
        vulkan_sdk = get_vulkan_sdk_dir() or setup_vulkan_sdk()
        if not vulkan_sdk:
            err = "Vulkan SDK setup failed. Check build_log.txt."
            _send("build", 0, err, status="error")
            return {"success": False, "error": err, "gpu_offload": False}

        env = apply_longpaths_env(os.environ.copy())
        env["CMAKE_ARGS"] = "-DGGML_VULKAN=on"
        env["VULKAN_SDK"] = vulkan_sdk
        for extra_dir in (scripts_dir, os.path.join(vulkan_sdk, "Bin")):
            if os.path.isdir(extra_dir) and extra_dir not in env.get("PATH", ""):
                env["PATH"] = extra_dir + os.pathsep + env.get("PATH", "")

        if not has_msvc:
            if has_mingw and local_mingw and local_mingw not in env.get("PATH", ""):
                env["PATH"] = local_mingw + os.pathsep + env.get("PATH", "")
            if sys.platform == "win32":
                env["CMAKE_GENERATOR"] = "MinGW Makefiles"
                env["FORCE_CMAKE"] = "1"

        targets = (
            [("git source", "llama-cpp-python @ git+https://github.com/abetlen/llama-cpp-python.git"),
             ("PyPI sdist", "llama-cpp-python")]
            if shutil.which("git")
            else [("PyPI sdist", "llama-cpp-python")]
        )

        for idx, (label, pkg_spec) in enumerate(targets):
            _send("build", 58 + idx * 14, f"Compiling Vulkan backend from {label} (5–15 min)...")
            try:
                if has_msvc:
                    vk_cmd = (
                        f'call "{vcvars}" x64 > nul 2>&1 && '
                        f'set "CMAKE_ARGS=-DGGML_VULKAN=on" && '
                        f'set "VULKAN_SDK={vulkan_sdk}" && '
                        f'"{sys.executable}" -m pip install "{pkg_spec}" --upgrade --force-reinstall --no-cache-dir'
                    )
                    proc = subprocess.run(vk_cmd, capture_output=True, text=True, timeout=1500, shell=True, env=env)
                else:
                    proc = subprocess.run(
                        [sys.executable, "-m", "pip", "install", pkg_spec, "--upgrade", "--force-reinstall", "--no-cache-dir"],
                        capture_output=True, text=True, timeout=1500, env=env,
                    )
                write_build_log(f"Vulkan build ({label})", proc)
                if proc.returncode == 0:
                    build_success = True
                    chosen_backend = "vulkan"
                    _send("build", 85, f"Vulkan build ({label}) succeeded!")
                    break
                err = extract_build_errors(proc)
                if idx == len(targets) - 1:
                    _send("build", 0, f"Build failed:\n{err}", status="error")
                    return {"success": False, "error": err, "gpu_offload": False}
                _send("build", 68, f"{label} failed, retrying with PyPI source...")
            except subprocess.TimeoutExpired:
                if idx == len(targets) - 1:
                    _send("build", 0, "Build timed out.", status="error")
                    return {"success": False, "error": "Build timed out", "gpu_offload": False}

    _send("verify", 92, "Verifying GPU offload in isolated subprocess...")
    gpu_check = check_installed_gpu_support(fresh_subprocess=True)
    has_offload = bool(gpu_check.get("gpu_offload_supported", False))
    write_gpu_marker(chosen_backend, has_offload)

    msg = (
        "GPU build verified! Restart Hive to activate the new GPU DLLs."
        if was_loaded_in_proc
        else "GPU acceleration ready!"
    )
    _send("done", 100, msg, status="done", gpu_offload=has_offload, restart_required=was_loaded_in_proc)
    return {
        "success": True,
        "backend": chosen_backend,
        "gpu_offload": has_offload,
        "restart_required": was_loaded_in_proc,
    }


def _pip_install_wheel(extra_index_url: str, force_reinstall: bool = True) -> bool:
    cmd = [sys.executable, "-m", "pip", "install", "llama-cpp-python", "--extra-index-url", extra_index_url, "--upgrade", "--no-cache-dir", "--quiet"]
    if force_reinstall:
        cmd.append("--force-reinstall")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode == 0


def ensure_installed_backend() -> int:
    """CLI bootstrap used by start.bat: verify cached backend or install optimal llama-cpp-python."""
    probe = probe_llama_support()
    marker = read_gpu_marker()

    if probe.get("installed"):
        if marker:
            m_type = marker["type"]
            m_offload = marker["gpu_offload"]
            if not m_offload and m_type != "cpu":
                if probe.get("gpu_offload_supported"):
                    m_offload = True
                    write_gpu_marker(m_type, True)
                else:
                    print(f"  [WARN] .gpu_backend shows {m_type} with gpu_offload=False (delete .gpu_backend to rebuild)")
            print(f"  [OK] GPU backend: {m_type} (cached, offload={m_offload})")
            return 0
        if probe.get("gpu_offload_supported"):
            print("  [OK] Existing install has GPU support")
            write_gpu_marker("custom", True)
            return 0
        print("  [!] Existing install lacks GPU support. Re-detecting...")

    print("  [*] Detecting GPU hardware...")
    det = recommend_install_backend()
    backend = det["recommended_backend"]
    cuda_ver = det.get("cuda_version", "")
    print(f"  [*] Recommended backend: {backend.upper()} ({det.get('gpu_name', 'CPU')})")

    installed_backend = None
    if backend == "cuda" and cuda_ver:
        print(f"  [*] Installing llama-cpp-python with CUDA {cuda_ver}...")
        if _pip_install_wheel(f"{WHEEL_BASE_URL}/{cuda_ver}"):
            installed_backend = "cuda"
    elif backend == "metal":
        print("  [*] Installing llama-cpp-python with Metal support...")
        if _pip_install_wheel(f"{WHEEL_BASE_URL}/metal"):
            installed_backend = "metal"
    elif backend == "rocm":
        print("  [*] Building llama-cpp-python with ROCm support...")
        env = apply_longpaths_env(os.environ.copy())
        env["CMAKE_ARGS"] = "-DGGML_HIPBLAS=on"
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "llama-cpp-python", "--upgrade", "--force-reinstall", "--no-cache-dir", "--quiet"],
            env=env,
        )
        if proc.returncode == 0:
            installed_backend = "rocm"
        else:
            backend = "vulkan"

    if installed_backend is None and backend in ("sycl", "vulkan"):
        res = run_gpu_rebuild(emit=lambda ev: print(f"  [{ev['progress']:3d}%] {ev['detail']}"))
        if res.get("success"):
            return 0
        print("  [!] GPU source build failed. Falling back to CPU...")

    if installed_backend is None:
        print("  [*] Installing llama-cpp-python (CPU mode)...")
        if not _pip_install_wheel(f"{WHEEL_BASE_URL}/cpu", force_reinstall=False):
            print("  [ERROR] Failed to install llama-cpp-python.")
            return 1
        installed_backend = "cpu"

    offload = installed_backend != "cpu" and bool(check_installed_gpu_support(fresh_subprocess=True).get("gpu_offload_supported"))
    write_gpu_marker(installed_backend, offload)
    print(f"  [OK] Installed {installed_backend} backend (offload={offload})")
    return 0


def main():
    args = sys.argv[1:]

    if "--ensure-backend" in args:
        sys.exit(ensure_installed_backend())

    if "--check" in args:
        result = check_installed_gpu_support()
        if "--json" in args:
            print(json.dumps(result, indent=2))
        else:
            if not result["installed"]:
                print("  [!] llama-cpp-python is not installed")
            elif result["gpu_offload_supported"]:
                print(f"  [OK] GPU offload supported (detected via {result['method']})")
            else:
                print("  [!] GPU offload NOT supported in current install")
                print("      Delete .gpu_backend and restart Hive to re-detect")
        sys.exit(0 if result.get("gpu_offload_supported") else 1)

    if "--build-vulkan" in args:
        res = run_gpu_rebuild(emit=lambda ev: print(f"  [{ev['progress']:3d}%] {ev['detail']}"))
        if "--json" in args:
            print(json.dumps(res, indent=2))
        sys.exit(0 if res.get("success") else 1)

    det = recommend_install_backend()
    if "--json" in args:
        print(json.dumps(det, indent=2))
    else:
        print(f"Backend: {det['recommended_backend']} | GPU: {det['gpu_name']}")


if __name__ == "__main__":
    main()
