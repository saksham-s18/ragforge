"""The process that parses one untrusted file: ``python -m ragforge.extraction.child``.

Reads one JSON line (format and limits) and the file from standard input, writes one JSON
object to standard output. Resource limits are set before any parser is imported.
"""

import json
import sys
from typing import Any

from ragforge.domain.enums import MimeType
from ragforge.extraction.formats import extract
from ragforge.extraction.model import ExtractionFailure, ExtractionLimits

# Prepared in advance: after a MemoryError there may be no memory left to build it.
_OUT_OF_MEMORY = json.dumps(
    {"kind": "too_large", "message": "The document needs too much memory."}
).encode()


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


def main() -> int:
    stream = sys.stdin.buffer
    header = json.loads(stream.readline())
    limits = ExtractionLimits.model_validate(header["limits"])
    _restrict(limits)
    # Libraries may print; standard output carries only the result.
    output, sys.stdout = sys.stdout.buffer, sys.stderr
    try:
        result = extract(stream.read(), MimeType(header["mime"]), limits)
        payload = b'{"result":' + result.model_dump_json().encode("utf-8", "replace") + b"}"
    except ExtractionFailure as exc:
        payload = json.dumps({"kind": exc.kind, "message": exc.message}).encode()
    except MemoryError:
        payload = _OUT_OF_MEMORY
    except RecursionError:
        payload = json.dumps(
            {"kind": "invalid", "message": "The document is nested too deeply."}
        ).encode()
    except Exception as exc:
        # The type only: a parser's message can quote the document.
        print(f"{type(exc).__module__}.{type(exc).__qualname__}", file=sys.stderr)
        payload = json.dumps(
            {"kind": "invalid", "message": "The document could not be parsed."}
        ).encode()
    output.write(payload)
    output.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
