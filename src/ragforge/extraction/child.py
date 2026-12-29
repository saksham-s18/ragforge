"""The process that parses one untrusted file: ``python -m ragforge.extraction.child``.

Reads one JSON line (format and limits) and the file from standard input, writes one JSON
object to standard output. Resource limits and the sandbox are set before any parser is imported.
"""

import ctypes
import json
import os
import signal
import sys
from typing import Any

from ragforge.domain.enums import MimeType
from ragforge.extraction import sandbox
from ragforge.extraction.formats import extract
from ragforge.extraction.model import ExtractionFailure, ExtractionLimits

# Prepared in advance: after a MemoryError there may be no memory left to build it.
_OUT_OF_MEMORY = json.dumps(
    {"kind": "memory", "message": "The document needs too much memory."}
).encode()
_PR_SET_PDEATHSIG = 1


def _subordinate(parent: int) -> None:
    """Give way to the parent: for CPU time and memory, and when it ends (Linux).

    Without this a killed service would leave processes behind that nobody waits for, and the
    kernel could end the service instead of the one file that needs too much. With the same
    priority, two extractions doubled the time of embedding a question on two CPUs.
    """
    if sys.platform != "linux":
        return
    os.nice(10)
    try:
        with open("/proc/self/oom_score_adj", "w", encoding="ascii") as file:
            file.write("1000")
    except OSError:
        print("oom_score_adj cannot be set", file=sys.stderr)
    ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
    if os.getppid() != parent:  # it was gone before the kernel knew about the wish
        os._exit(1)


def _restrict(limits: ExtractionLimits) -> None:
    """Kernel limits on memory, CPU time and file output (POSIX only)."""
    try:
        import resource
    except ImportError:  # Windows: the parent's timeout is the only limit
        return
    api: Any = resource
    api.setrlimit(api.RLIMIT_AS, (limits.max_memory_bytes, limits.max_memory_bytes))
    # Threads share the CPU time of the process, so allow more of it than wall-clock time.
    cpu = max(1, int(limits.timeout_seconds * 8))
    api.setrlimit(api.RLIMIT_CPU, (cpu, cpu + 5))
    api.setrlimit(api.RLIMIT_FSIZE, (0, 0))
    api.setrlimit(api.RLIMIT_CORE, (0, 0))


def _isolate(required: bool) -> bool:
    """Keep what a crafted file may start away from secrets and network; False if it must not run.

    The interpreter and its packages stay readable: parsers are imported afterwards.
    """
    try:
        sandbox.restrict([path for path in sys.path if path])
    except sandbox.SandboxUnavailableError:
        return not required  # the service reported it at its start
    return True


def _peak_memory() -> int:
    """Most memory this process held, in bytes; 0 where the system does not say.

    Not ``ru_maxrss``: that one starts with the size of the process that started this one.
    """
    try:
        with open("/proc/self/status", encoding="ascii") as file:
            return next(int(line.split()[1]) * 1024 for line in file if line.startswith("VmHWM:"))
    except (OSError, ValueError, StopIteration):
        return 0


def _failure(kind: str, message: str) -> bytes:
    return json.dumps(
        {"kind": kind, "message": message, "peak_memory_bytes": _peak_memory()}
    ).encode()


def main() -> int:
    stream = sys.stdin.buffer
    header = json.loads(stream.readline())
    limits = ExtractionLimits.model_validate(header["limits"])
    if "parent" in header:
        _subordinate(int(header["parent"]))
    _restrict(limits)
    isolated = _isolate(bool(header.get("sandbox_required")))
    # Libraries may print; standard output carries only the result.
    output, sys.stdout = sys.stdout.buffer, sys.stderr
    try:
        if not isolated:
            raise ExtractionFailure("unavailable", "Files cannot be processed on this server.")
        result = extract(stream.read(), MimeType(header["mime"]), limits)
        text = result.model_dump_json().encode("utf-8", "replace")
        payload = b'{"peak_memory_bytes":%d,"result":' % _peak_memory() + text + b"}"
    except ExtractionFailure as exc:
        payload = _failure(exc.kind, exc.message)
    except MemoryError:
        payload = _OUT_OF_MEMORY
    except RecursionError:
        payload = _failure("invalid", "The document is nested too deeply.")
    except Exception as exc:
        # The type only: a parser's message can quote the document.
        print(f"{type(exc).__module__}.{type(exc).__qualname__}", file=sys.stderr)
        payload = _failure("invalid", "The document could not be parsed.")
    output.write(payload)
    output.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
