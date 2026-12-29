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
_CGROUP = Path("/sys/fs/cgroup")
_MEMORY_EVENTS = _CGROUP / "memory.events"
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


def _fields(file: Path) -> dict[str, int]:
    """A cgroup file of "name number" lines; empty if there is none."""
    try:
        lines = file.read_text(encoding="ascii").splitlines()
        return {name: int(value) for name, value in (line.split() for line in lines)}
    except (OSError, ValueError):
        return {}


def container_usage(cgroup: Path = _CGROUP) -> dict[str, float]:
    """Resources this container used, for /metrics; empty outside a cgroup v2 container.

    Memory is the working set: without file pages that the kernel can drop, which would make
    every container that reads files look full.
    """
    usage: dict[str, float] = {}
    try:
        current = int((cgroup / "memory.current").read_text(encoding="ascii"))
    except (OSError, ValueError):
        pass
    else:
        cache = _fields(cgroup / "memory.stat").get("inactive_file", 0)
        usage["container_memory_bytes"] = max(0, current - cache)
        usage["container_oom_kills_total"] = oom_kills(cgroup / "memory.events")
    limit = container_memory_limit((cgroup / "memory.max",))
    if limit is not None:
        usage["container_memory_limit_bytes"] = limit
    cpu = _fields(cgroup / "cpu.stat")
    for name, field in (
        ("container_cpu_seconds_total", "usage_usec"),
        ("container_cpu_throttled_seconds_total", "throttled_usec"),
    ):
        if field in cpu:
            usage[name] = cpu[field] / 1e6
    return usage


def backup_status(file: str | None) -> dict[str, float]:
    """Time and size of the last backup, as deploy/backup/backup.sh recorded them.

    Zero when a file is configured but missing or damaged: no backup is known, and an alert
    on the age must then fire rather than find no data. Empty when none is configured.
    """
    if file is None:
        return {}
    try:
        written, size = Path(file).read_text(encoding="ascii").split()[:2]
        values = float(int(written)), float(int(size))
    except (OSError, ValueError):
        values = 0.0, 0.0
    return dict(
        zip(
            ("backup_last_success_timestamp_seconds", "backup_last_size_bytes"), values, strict=True
        )
    )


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
    "backup_status",
    "container_memory_limit",
    "container_usage",
    "oom_kills",
    "plan_extraction",
    "required_memory_mb",
]
