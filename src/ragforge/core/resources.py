"""What the container really allows, and how much of it file extraction may use.

A limit per process says nothing about their sum: two extractions of 1 GB each were allowed
in a container of 1 GB, whose kernel then ends whichever process it likes. The plan divides
the memory the container has.
"""

from dataclasses import dataclass
from pathlib import Path

_MB = 1024 * 1024
# cgroup v2 and v1.
_MEMORY_LIMIT_FILES = (
    Path("/sys/fs/cgroup/memory.max"),
    Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
)
_MEMORY_EVENTS = Path("/sys/fs/cgroup/memory.events")
# cgroup v1 states "no limit" as a number near 2**63.
_NO_LIMIT = 1 << 60
# Below this a parser does not even start reliably (measured: 90 MB for a short file).
MIN_EXTRACTION_MEMORY_MB = 128


def container_memory_limit(files: tuple[Path, ...] = _MEMORY_LIMIT_FILES) -> int | None:
    """Bytes of memory the container may use; None without a limit (or outside Linux)."""
    for file in files:
        try:
            value = int(file.read_text(encoding="ascii"))
        except (OSError, ValueError):  # absent, or "max": no limit
            continue
        return value if 0 < value < _NO_LIMIT else None
    return None


def oom_kills(events: Path = _MEMORY_EVENTS) -> int:
    """Processes of this container that the kernel ended for lack of memory so far."""
    try:
        lines = events.read_text(encoding="ascii").splitlines()
        return next(int(line.split()[1]) for line in lines if line.startswith("oom_kill "))
    except (OSError, ValueError, IndexError, StopIteration):
        return 0


@dataclass(frozen=True)
class ExtractionPlan:
    """Extractions at once and the memory of each. ``concurrent`` 0: no room for any."""

    concurrent: int
    memory_mb: int
    # Why less is allowed than configured, and what to do about it.
    problem: str | None = None


def required_memory_mb(*, concurrent: int, memory_mb: int, reserved_mb: int) -> int:
    """Container memory with which the configured extraction limits hold in full."""
    return reserved_mb + concurrent * memory_mb


def plan_extraction(
    *, concurrent: int, memory_mb: int, reserved_mb: int, container_bytes: int | None
) -> ExtractionPlan:
    """Fit the configured extractions into the container next to the service itself.

    Fewer at once comes before less memory for each: a waiting file is processed later, a
    file without enough memory is refused.
    """
    required = required_memory_mb(
        concurrent=concurrent, memory_mb=memory_mb, reserved_mb=reserved_mb
    )
    if container_bytes is None or container_bytes >= required * _MB:
        return ExtractionPlan(concurrent, memory_mb)
    total = container_bytes // _MB
    available = total - reserved_mb
    advice = (
        f"the container has {total} MB, {concurrent} extractions of {memory_mb} MB next to "
        f"{reserved_mb} MB for the service need {required} MB; raise the container's memory "
        "limit or lower RAGFORGE_EXTRACTION_MAX_CONCURRENT or RAGFORGE_EXTRACTION_MAX_MEMORY_MB"
    )
    if available >= memory_mb:
        fitting = available // memory_mb
        return ExtractionPlan(fitting, memory_mb, f"only {fitting} at once: {advice}")
    if available >= MIN_EXTRACTION_MEMORY_MB:
        return ExtractionPlan(1, available, f"only one at once with {available} MB: {advice}")
    return ExtractionPlan(0, memory_mb, f"files cannot be extracted: {advice}")


__all__ = [
    "MIN_EXTRACTION_MEMORY_MB",
    "ExtractionPlan",
    "container_memory_limit",
    "oom_kills",
    "plan_extraction",
    "required_memory_mb",
]
