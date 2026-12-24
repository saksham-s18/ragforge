"""Hardware/software/service capture. Never records secrets or environment values."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
_PACKAGES = (
    "fastapi",
    "uvicorn",
    "sqlalchemy",
    "asyncpg",
    "qdrant-client",
    "aiokafka",
    "httpx",
    "fastembed",
    "onnxruntime",
    "numpy",
    "pydantic",
)


def _run(cmd: list[str], timeout: float = 10.0) -> str:
    try:
        done = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False, cwd=REPO_ROOT
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout.strip()


def _total_memory_bytes() -> int | None:
    if sys.platform == "win32":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined,unused-ignore]
            return int(status.ullTotalPhys)
        return None
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return None
    return int(pages * size)


def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(  # type: ignore[attr-defined,unused-ignore]
                winreg.HKEY_LOCAL_MACHINE,  # type: ignore[attr-defined,unused-ignore]
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()  # type: ignore[attr-defined,unused-ignore]
        except OSError:
            return platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in _PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _docker_images(containers: list[str]) -> dict[str, str]:
    if not containers:
        return {}
    raw = _run(["docker", "inspect", "--format", "{{.Name}} {{.Config.Image}}", *containers])
    images: dict[str, str] = {}
    for line in raw.splitlines():
        name, _, image = line.strip().partition(" ")
        images[name.lstrip("/")] = image
    return images


def capture_environment(containers: list[str] | None = None) -> dict[str, Any]:
    memory = _total_memory_bytes()
    docker_info = _run(["docker", "info", "--format", "{{.NCPU}} {{.MemTotal}} {{.ServerVersion}}"])
    docker_parts = docker_info.split()
    status_lines = _run(["git", "status", "--porcelain"]).splitlines()
    return {
        "captured_at": datetime.now(UTC).isoformat(),
        "hardware": {
            "cpu": _cpu_name(),
            "logical_cpus": os.cpu_count(),
            "memory_gib": round(memory / 2**30, 2) if memory else None,
            "machine": platform.machine(),
        },
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
        },
        "python": {
            "version": sys.version.split()[0],
            "implementation": platform.python_implementation(),
        },
        "packages": _versions(),
        "docker": {
            "server_version": docker_parts[2] if len(docker_parts) > 2 else None,
            "vm_cpus": int(docker_parts[0]) if docker_parts and docker_parts[0].isdigit() else None,
            "vm_memory_gib": (
                round(int(docker_parts[1]) / 2**30, 2)
                if len(docker_parts) > 1 and docker_parts[1].isdigit()
                else None
            ),
            "images": _docker_images(containers or []),
        },
        "git": {
            "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
            "head": _run(["git", "rev-parse", "HEAD"]),
            # Count only: the benchmark measures the working tree, which may be dirty.
            "dirty_entries": len(status_lines),
        },
    }
