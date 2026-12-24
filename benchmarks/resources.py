"""Background resource sampling: owned processes (RSS/CPU) and named containers.

No psutil dependency: Windows uses the Win32 API through ctypes, Linux reads /proc.
Container numbers come from read-only ``docker stats --no-stream``. Sampling runs in
a thread so it never shares the measured event loop.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ProcessSample:
    rss_bytes: int
    cpu_seconds: float


def _windows_sample(pid: int) -> ProcessSample | None:
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined,unused-ignore]
    psapi = ctypes.windll.psapi  # type: ignore[attr-defined,unused-ignore]
    handle = kernel32.OpenProcess(0x1000 | 0x0010, False, pid)  # QUERY_LIMITED | VM_READ
    if not handle:
        return None
    try:
        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return None
        creation, exit_, kernel, user = (wintypes.FILETIME() for _ in range(4))
        if not kernel32.GetProcessTimes(
            handle,
            ctypes.byref(creation),
            ctypes.byref(exit_),
            ctypes.byref(kernel),
            ctypes.byref(user),
        ):
            return None

        def _ft(value: Any) -> float:
            return float((value.dwHighDateTime << 32) | value.dwLowDateTime) / 1e7

        return ProcessSample(int(counters.WorkingSetSize), _ft(kernel) + _ft(user))
    finally:
        kernel32.CloseHandle(handle)


def _linux_sample(pid: int) -> ProcessSample | None:
    import os

    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        rss_pages = int(Path(f"/proc/{pid}/statm").read_text().split()[1])
    except (OSError, IndexError, ValueError):
        return None
    ticks = os.sysconf("SC_CLK_TCK")  # type: ignore[attr-defined,unused-ignore]
    page = os.sysconf("SC_PAGE_SIZE")  # type: ignore[attr-defined,unused-ignore]
    return ProcessSample(rss_pages * page, (int(stat[11]) + int(stat[12])) / ticks)


def _windows_children() -> dict[int, list[int]]:
    """parent pid -> child pids (Toolhelp32 snapshot)."""
    import ctypes
    from ctypes import wintypes

    class Entry(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", ctypes.c_char * 260),
        ]

    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined,unused-ignore]
    kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    snapshot = kernel32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
    children: dict[int, list[int]] = {}
    if not snapshot or snapshot == ctypes.c_void_p(-1).value:
        return children
    try:
        entry = Entry()
        entry.dwSize = ctypes.sizeof(Entry)
        ok = kernel32.Process32First(ctypes.c_void_p(snapshot), ctypes.byref(entry))
        while ok:
            children.setdefault(int(entry.th32ParentProcessID), []).append(int(entry.th32ProcessID))
            ok = kernel32.Process32Next(ctypes.c_void_p(snapshot), ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(snapshot))
    return children


def _tree(pid: int) -> list[int]:
    """The process plus its descendants (a Windows venv python.exe is a launcher whose
    child is the real interpreter, so the tree is what must be measured)."""
    if sys.platform != "win32":
        return [pid]
    children = _windows_children()
    out, stack = [], [pid]
    while stack:
        current = stack.pop()
        out.append(current)
        stack.extend(children.get(current, []))
    return out


def sample_process(pid: int) -> ProcessSample | None:
    """Summed RSS and CPU time of ``pid`` and its descendants."""
    samples = [
        s
        for p in _tree(pid)
        if (s := _windows_sample(p) if sys.platform == "win32" else _linux_sample(p)) is not None
    ]
    if not samples:
        return None
    return ProcessSample(sum(s.rss_bytes for s in samples), sum(s.cpu_seconds for s in samples))


def _parse_size(text: str) -> float:
    units = {"B": 1, "KiB": 2**10, "MiB": 2**20, "GiB": 2**30, "kB": 1e3, "MB": 1e6, "GB": 1e9}
    text = text.strip()
    for unit in sorted(units, key=len, reverse=True):
        if text.endswith(unit):
            try:
                return float(text[: -len(unit)]) * units[unit]
            except ValueError:
                return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def docker_stats(containers: list[str]) -> dict[str, dict[str, float]]:
    if not containers:
        return {}
    try:
        done = subprocess.run(
            [
                "docker",
                "stats",
                "--no-stream",
                "--format",
                "{{.Name}}|{{.CPUPerc}}|{{.MemUsage}}",
                *containers,
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    out: dict[str, dict[str, float]] = {}
    for line in done.stdout.splitlines():
        parts = line.split("|")
        if len(parts) != 3:
            continue
        name, cpu, mem = parts
        out[name] = {
            "cpu_percent": float(cpu.rstrip("%") or 0),
            "mem_bytes": _parse_size(mem.split("/")[0]),
        }
    return out


@dataclass
class ResourceMonitor:
    """Samples owned PIDs every ``interval`` s and containers every ``container_interval`` s."""

    pids: dict[str, int] = field(default_factory=dict)
    containers: list[str] = field(default_factory=list)
    interval: float = 1.0
    container_interval: float = 2.0
    _samples: dict[str, list[tuple[float, ProcessSample]]] = field(default_factory=dict)
    _container_samples: dict[str, list[dict[str, float]]] = field(default_factory=dict)
    _stop: threading.Event = field(default_factory=threading.Event)
    _threads: list[threading.Thread] = field(default_factory=list)

    def add_pid(self, label: str, pid: int) -> None:
        self.pids[label] = pid

    def start(self) -> None:
        self._stop.clear()
        self._threads = [
            threading.Thread(target=self._process_loop, daemon=True),
            threading.Thread(target=self._container_loop, daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=30)
        return self.summary()

    def _process_loop(self) -> None:
        while not self._stop.is_set():
            now = time.perf_counter()
            for label, pid in list(self.pids.items()):
                sample = sample_process(pid)
                if sample is not None:
                    self._samples.setdefault(label, []).append((now, sample))
            self._stop.wait(self.interval)

    def _container_loop(self) -> None:
        while not self._stop.is_set():
            for name, values in docker_stats(self.containers).items():
                self._container_samples.setdefault(name, []).append(values)
            self._stop.wait(self.container_interval)

    def summary(self) -> dict[str, Any]:
        processes: dict[str, Any] = {}
        for label, samples in self._samples.items():
            if not samples:
                continue
            (t0, first), (t1, last) = samples[0], samples[-1]
            elapsed = t1 - t0
            processes[label] = {
                "samples": len(samples),
                "rss_peak_mib": round(max(s.rss_bytes for _, s in samples) / 2**20, 1),
                "rss_last_mib": round(last.rss_bytes / 2**20, 1),
                # Average over the sampled window, in cores (1.0 = one core busy).
                "cpu_cores_avg": (
                    round((last.cpu_seconds - first.cpu_seconds) / elapsed, 3) if elapsed else None
                ),
            }
        containers: dict[str, Any] = {}
        for name, readings in self._container_samples.items():
            containers[name] = {
                "samples": len(readings),
                "cpu_percent_avg": round(
                    sum(r["cpu_percent"] for r in readings) / len(readings), 1
                ),
                "cpu_percent_peak": round(max(r["cpu_percent"] for r in readings), 1),
                "mem_peak_mib": round(max(r["mem_bytes"] for r in readings) / 2**20, 1),
            }
        return {"processes": processes, "containers": containers}
