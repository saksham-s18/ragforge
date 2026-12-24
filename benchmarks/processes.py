"""Subprocesses owned by a benchmark run: API servers and pipeline workers.

Children run with the run directory as working directory (so no ``.env`` is ever
loaded) and an environment stripped of every ``RAGFORGE_*`` / provider credential,
plus the run's explicit settings. Only PIDs started here are ever terminated.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from benchmarks.environment import REPO_ROOT

_STRIP_PREFIXES = ("RAGFORGE_", "GROQ_", "OPENAI_", "ANTHROPIC_", "COHERE_", "HF_")


def sanitized_env(extra: dict[str, str]) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(_STRIP_PREFIXES)}
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT / "src"), str(REPO_ROOT)])
    env["PYTHONUNBUFFERED"] = "1"
    env.update(extra)
    return env


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass
class ManagedProcess:
    label: str
    popen: subprocess.Popen[bytes]
    log_path: Path

    @property
    def pid(self) -> int:
        return self.popen.pid

    def alive(self) -> bool:
        return self.popen.poll() is None

    def terminate(self, timeout: float = 15.0) -> int | None:
        if self.popen.poll() is None:
            self.popen.terminate()
            try:
                self.popen.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.popen.kill()
                self.popen.wait(timeout=timeout)
        return self.popen.returncode

    def kill(self) -> None:
        """Abrupt crash (fault injection): no graceful shutdown, no offset commit."""
        if self.popen.poll() is None:
            self.popen.kill()
            self.popen.wait(timeout=15)


@dataclass
class ProcessGroup:
    run_dir: Path
    env: dict[str, str]
    processes: list[ManagedProcess] = field(default_factory=list)

    def spawn(
        self, label: str, args: list[str], extra_env: dict[str, str] | None = None
    ) -> ManagedProcess:
        log_path = self.run_dir / "logs" / f"{label}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handle = log_path.open("ab")
        popen = subprocess.Popen(
            [sys.executable, *args],
            cwd=self.run_dir,
            env=sanitized_env({**self.env, **(extra_env or {})}),
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        handle.close()
        proc = ManagedProcess(label, popen, log_path)
        self.processes.append(proc)
        return proc

    def api(self, label: str, port: int, extra_env: dict[str, str] | None = None) -> ManagedProcess:
        return self.spawn(
            label,
            [
                "-m",
                "uvicorn",
                "benchmarks.bench_app:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--log-level",
                "warning",
                "--no-access-log",
            ],
            extra_env,
        )

    def worker(
        self, kind: str, label: str, extra_env: dict[str, str] | None = None
    ) -> ManagedProcess:
        return self.spawn(
            label,
            ["-m", "ragforge.cli", "worker", kind, "--worker-id", label],
            extra_env,
        )

    def stop_all(self) -> dict[str, int | None]:
        codes: dict[str, int | None] = {}
        for proc in reversed(self.processes):
            codes[proc.label] = proc.terminate()
        self.processes.clear()
        return codes


def wait_http_ready(url: str, timeout: float = 60.0, proc: ManagedProcess | None = None) -> None:
    import httpx

    deadline = time.monotonic() + timeout
    last: Exception | None = None
    while time.monotonic() < deadline:
        if proc is not None and not proc.alive():
            raise RuntimeError(f"{proc.label} exited early; see {proc.log_path}")
        try:
            response = httpx.get(url, timeout=2.0)
            if response.status_code < 500:
                return
        except httpx.HTTPError as exc:
            last = exc
        time.sleep(0.25)
    raise TimeoutError(f"{url} not ready after {timeout}s ({last})")
