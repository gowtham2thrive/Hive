"""
routes/gpu_setup.py — Non-blocking SSE GPU build pipeline + verification endpoints.

Sets GIT_CONFIG_COUNT / core.longpaths=true for Windows git submodule checkouts,
verifies compiled GPU offload inside a fresh child Python process (never stale
in-memory DLLs), and writes the .gpu_backend marker accurately.
"""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from backend.config import BUILD_LOG_PATH, GPU_MARKER_PATH, logger

router = APIRouter(tags=["gpu"])

_gpu_setup_lock = threading.Lock()
_gpu_setup_state: dict = {
    "running": False,
    "completed": False,
    "error": None,
    "restart_required": False,
    "gpu_offload": False,
}


def get_gpu_setup_state() -> dict:
    return dict(_gpu_setup_state)


def _update_gpu_marker(backend: str, gpu_offload: bool) -> None:
    try:
        with open(GPU_MARKER_PATH, "w", encoding="utf-8") as f:
            f.write(f"[backend]\ntype={backend}\ngpu_offload={gpu_offload}\n")
    except OSError:
        pass


def _find_setvars_bat() -> str | None:
    for base in (
        r"C:\Program Files (x86)\Intel\oneAPI",
        r"C:\Program Files\Intel\oneAPI",
    ):
        candidate = os.path.join(base, "setvars.bat")
        if os.path.isfile(candidate):
            return candidate
    return None


def _extract_build_errors(proc: subprocess.CompletedProcess) -> str:
    combined = (proc.stderr or "") + "\n" + (proc.stdout or "")
    error_lines = []
    for line in combined.splitlines():
        line_s = line.strip()
        if not line_s:
            continue
        lower = line_s.lower()
        if any(
            kw in lower
            for kw in (
                "error:",
                "error at",
                "fatal error",
                "failed to build",
                "cannot find",
                "not found",
                "*** ",
                "no rule to make target",
            )
        ):
            if "warning" not in lower and "note:" not in lower:
                error_lines.append(line_s[:200])
    if error_lines:
        unique = list(dict.fromkeys(error_lines[-10:]))
        return "\n".join(unique[-5:])
    lines = [l.strip() for l in combined.strip().splitlines() if l.strip()]
    return "\n".join(lines[-4:]) if lines else "Unknown build error"


def _apply_longpaths_env(env: dict) -> dict:
    """Ensure git subprocesses inside pip handle long paths on Windows."""
    env["GIT_CONFIG_COUNT"] = "1"
    env["GIT_CONFIG_KEY_0"] = "core.longpaths"
    env["GIT_CONFIG_VALUE_0"] = "true"
    return env


@router.get("/api/chat/gpu/verify")
async def verify_gpu_support():
    """Check if installed llama-cpp-python supports GPU offload (fresh-process safe)."""
    from backend.gpu_detect import check_installed_gpu_support

    try:
        return await asyncio.to_thread(check_installed_gpu_support, True)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"GPU verification failed: {exc}") from exc


@router.get("/api/chat/gpu/rebuild/status")
async def gpu_rebuild_status():
    return get_gpu_setup_state()


@router.get("/api/chat/gpu/rebuild/log")
async def gpu_rebuild_log():
    if not os.path.isfile(BUILD_LOG_PATH):
        return {"log": "No build log available yet."}
    try:
        with open(BUILD_LOG_PATH, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        return {"log": content[-10000:] if len(content) > 10000 else content}
    except OSError as exc:
        return {"log": f"Error reading log: {exc}"}


@router.post("/api/chat/gpu/rebuild/stream")
async def rebuild_gpu_backend_stream():
    """Stream real-time SSE progress while rebuilding llama-cpp-python (SYCL -> Vulkan)."""
    with _gpu_setup_lock:
        if _gpu_setup_state["running"]:
            raise HTTPException(status_code=409, detail="GPU build already in progress")
        _gpu_setup_state.update({
            "running": True,
            "completed": False,
            "error": None,
            "restart_required": False,
            "gpu_offload": False,
        })

    def sse_event(step: str, progress: int, detail: str, status: str = "running", **extra) -> str:
        payload = {"step": step, "progress": progress, "detail": detail, "status": status, **extra}
        return f"data: {json.dumps(payload)}\n\n"

    async def stream():
        from backend.model_manager import model_manager
        from backend.gpu_detect import (
            check_installed_gpu_support,
            download_mingw,
            find_vcvars,
            get_mingw_bin,
            get_vulkan_sdk_dir,
            setup_vulkan_sdk,
            write_build_log,
        )

        was_loaded_in_proc = "llama_cpp" in sys.modules

        try:
            yield sse_event("prerequisites", 5, "Checking system build prerequisites...")

            scripts_dir = os.path.join(os.path.dirname(sys.executable), "Scripts")
            has_cmake = shutil.which("cmake") is not None or os.path.isfile(
                os.path.join(scripts_dir, "cmake.exe")
            )
            if not has_cmake:
                yield sse_event("prerequisites", 8, "Installing CMake build tool...")
                cmake_proc = await asyncio.to_thread(
                    subprocess.run,
                    [sys.executable, "-m", "pip", "install", "cmake", "--quiet"],
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
                if cmake_proc.returncode != 0:
                    err = (cmake_proc.stderr or cmake_proc.stdout or "CMake install failed")[:200]
                    _gpu_setup_state["error"] = err
                    yield sse_event("prerequisites", 0, f"Failed to install CMake: {err}", status="error")
                    return

            setvars_bat = _find_setvars_bat()
            has_oneapi = setvars_bat is not None
            yield sse_event(
                "prerequisites",
                12,
                "Intel oneAPI found" if has_oneapi else "Intel oneAPI not installed (using Vulkan path)",
            )

            vcvars = find_vcvars()
            has_msvc = vcvars is not None
            yield sse_event(
                "prerequisites",
                16,
                "MSVC Build Tools found" if has_msvc else "MSVC not found — checking GCC / MinGW",
            )

            local_mingw = get_mingw_bin()
            has_mingw = local_mingw is not None
            has_system_gcc = shutil.which("g++") is not None

            if not has_msvc and not has_mingw and not has_system_gcc:
                yield sse_event("prerequisites", 22, "Downloading portable MinGW C++ compiler...")
                mingw_bin = await asyncio.to_thread(download_mingw)
                if not mingw_bin:
                    _gpu_setup_state["error"] = "No C++ compiler available"
                    yield sse_event(
                        "prerequisites", 0,
                        "Failed to obtain C++ compiler. Install Visual Studio Build Tools or MinGW-w64.",
                        status="error",
                    )
                    return
                local_mingw = mingw_bin
                has_mingw = True

            can_try_sycl = has_oneapi and has_msvc
            chosen_backend = "vulkan"
            build_success = False

            # SYCL build (if oneAPI + MSVC present)
            if can_try_sycl:
                yield sse_event("build", 32, "Building with Intel SYCL (this may take 5–15 minutes)...")
                sycl_env = _apply_longpaths_env(os.environ.copy())
                if os.path.isdir(scripts_dir) and scripts_dir not in sycl_env.get("PATH", ""):
                    sycl_env["PATH"] = scripts_dir + os.pathsep + sycl_env.get("PATH", "")
                build_cmd = (
                    f'call "{setvars_bat}" --force > nul 2>&1 && '
                    f'call "{vcvars}" x64 > nul 2>&1 && '
                    f'set "CMAKE_ARGS=-DGGML_SYCL=on -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx" && '
                    f'"{sys.executable}" -m pip install llama-cpp-python --upgrade --force-reinstall --no-cache-dir'
                )
                try:
                    proc = await asyncio.to_thread(
                        subprocess.run,
                        build_cmd,
                        capture_output=True,
                        text=True,
                        timeout=1200,
                        shell=True,
                        env=sycl_env,
                    )
                    write_build_log("SYCL build (SSE)", proc)
                    if proc.returncode == 0:
                        build_success = True
                        chosen_backend = "sycl"
                        yield sse_event("build", 85, "SYCL build succeeded!")
                    else:
                        logger.warning("SYCL build failed: %s", _extract_build_errors(proc))
                        yield sse_event("build", 42, "SYCL build failed — falling back to Vulkan...")
                except subprocess.TimeoutExpired:
                    yield sse_event("build", 42, "SYCL build timed out — falling back to Vulkan...")

            # Vulkan build
            if not build_success:
                yield sse_event("build", 48, "Setting up portable Vulkan SDK...")
                vulkan_sdk = get_vulkan_sdk_dir() or await asyncio.to_thread(setup_vulkan_sdk)
                if not vulkan_sdk:
                    _gpu_setup_state["error"] = "Vulkan SDK setup failed"
                    yield sse_event("build", 0, "Vulkan SDK setup failed. Check build_log.txt.", status="error")
                    return

                env = _apply_longpaths_env(os.environ.copy())
                env["CMAKE_ARGS"] = "-DGGML_VULKAN=on"
                env["VULKAN_SDK"] = vulkan_sdk
                if os.path.isdir(scripts_dir) and scripts_dir not in env.get("PATH", ""):
                    env["PATH"] = scripts_dir + os.pathsep + env.get("PATH", "")
                sdk_bin = os.path.join(vulkan_sdk, "Bin")
                if os.path.isdir(sdk_bin):
                    env["PATH"] = sdk_bin + os.pathsep + env.get("PATH", "")

                if not has_msvc:
                    if has_mingw and local_mingw and local_mingw not in env.get("PATH", ""):
                        env["PATH"] = local_mingw + os.pathsep + env.get("PATH", "")
                    if sys.platform == "win32":
                        env["CMAKE_GENERATOR"] = "MinGW Makefiles"
                        env["FORCE_CMAKE"] = "1"

                has_git = shutil.which("git") is not None
                targets = (
                    [("git source", "llama-cpp-python @ git+https://github.com/abetlen/llama-cpp-python.git"),
                     ("PyPI sdist", "llama-cpp-python")]
                    if has_git
                    else [("PyPI sdist", "llama-cpp-python")]
                )

                for idx, (label, pkg_spec) in enumerate(targets):
                    yield sse_event("build", 58 + idx * 14, f"Compiling Vulkan backend from {label} (5–15 min)...")
                    try:
                        if has_msvc:
                            vk_cmd = (
                                f'call "{vcvars}" x64 > nul 2>&1 && '
                                f'set "CMAKE_ARGS=-DGGML_VULKAN=on" && '
                                f'set "VULKAN_SDK={vulkan_sdk}" && '
                                f'"{sys.executable}" -m pip install "{pkg_spec}" --upgrade --force-reinstall --no-cache-dir'
                            )
                            proc = await asyncio.to_thread(
                                subprocess.run,
                                vk_cmd,
                                capture_output=True,
                                text=True,
                                timeout=1500,
                                shell=True,
                                env=env,
                            )
                        else:
                            proc = await asyncio.to_thread(
                                subprocess.run,
                                [sys.executable, "-m", "pip", "install", pkg_spec, "--upgrade", "--force-reinstall", "--no-cache-dir"],
                                capture_output=True,
                                text=True,
                                timeout=1500,
                                env=env,
                            )

                        write_build_log(f"Vulkan build ({label})", proc)
                        if proc.returncode == 0:
                            build_success = True
                            chosen_backend = "vulkan"
                            yield sse_event("build", 85, f"Vulkan build ({label}) succeeded!")
                            break
                        err = _extract_build_errors(proc)
                        logger.warning("Vulkan build (%s) failed: %s", label, err)
                        if idx == len(targets) - 1:
                            _gpu_setup_state["error"] = err
                            yield sse_event("build", 0, f"Build failed:\n{err}", status="error")
                            return
                        yield sse_event("build", 68, f"{label} failed, retrying with PyPI source...")
                    except subprocess.TimeoutExpired:
                        if idx == len(targets) - 1:
                            _gpu_setup_state["error"] = "Build timed out"
                            yield sse_event("build", 0, "Build timed out.", status="error")
                            return

            # Fresh-subprocess verification
            yield sse_event("verify", 92, "Verifying GPU offload in isolated subprocess...")
            gpu_check = await asyncio.to_thread(check_installed_gpu_support, True)
            has_offload = bool(gpu_check.get("gpu_offload_supported", False))
            _update_gpu_marker(chosen_backend, has_offload)
            model_manager._hardware_timestamp = 0.0

            _gpu_setup_state.update({
                "completed": True,
                "error": None,
                "restart_required": was_loaded_in_proc,
                "gpu_offload": has_offload,
            })

            msg = (
                "GPU build verified! Restart Hive to activate the new GPU DLLs."
                if was_loaded_in_proc
                else "GPU acceleration ready!"
            )
            yield sse_event(
                "done",
                100,
                msg,
                status="done",
                gpu_offload=has_offload,
                restart_required=was_loaded_in_proc,
            )

        except Exception as exc:
            logger.exception("SSE GPU rebuild failed unexpectedly")
            _gpu_setup_state["error"] = str(exc)
            yield sse_event("error", 0, f"Unexpected error: {exc}", status="error")
        finally:
            with _gpu_setup_lock:
                _gpu_setup_state["running"] = False

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/api/chat/gpu/rebuild")
async def rebuild_gpu_backend():
    """Blocking compatibility endpoint (fresh-subprocess verified, no broken DLL reload)."""
    from backend.model_manager import model_manager
    from backend.gpu_detect import build_vulkan_llama, check_build_tools, install_build_tools

    with _gpu_setup_lock:
        if _gpu_setup_state["running"]:
            raise HTTPException(status_code=409, detail="GPU build already in progress")
        _gpu_setup_state["running"] = True

    was_loaded_in_proc = "llama_cpp" in sys.modules
    try:
        if not check_build_tools():
            tools_result = await asyncio.to_thread(install_build_tools)
            if not tools_result["success"]:
                return {
                    "success": False,
                    "error": f"Build tools installation failed: {', '.join(tools_result['failed'])}",
                    "details": tools_result,
                }

        result = await asyncio.to_thread(build_vulkan_llama)
        if result.get("success"):
            _update_gpu_marker("vulkan", result.get("gpu_offload", False))
            model_manager._hardware_timestamp = 0.0
            result["restart_required"] = was_loaded_in_proc
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"GPU rebuild failed: {exc}") from exc
    finally:
        with _gpu_setup_lock:
            _gpu_setup_state["running"] = False
