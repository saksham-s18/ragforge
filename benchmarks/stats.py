"""Latency recording and summary statistics (no third-party dependencies)."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

PERCENTILES = (50, 90, 95, 99)


def percentile(sorted_values: list[float], pct: float) -> float:
    """Linear-interpolation percentile (same definition as numpy's default)."""
    if not sorted_values:
        return math.nan
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_values[lo]
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (rank - lo)


def summarize(values_seconds: list[float]) -> dict[str, Any]:
    """Milliseconds summary: count, mean, p50/p90/p95/p99, max."""
    ordered = sorted(values_seconds)
    if not ordered:
        return {"count": 0}
    out: dict[str, Any] = {
        "count": len(ordered),
        "mean_ms": round(1000 * sum(ordered) / len(ordered), 3),
        "min_ms": round(1000 * ordered[0], 3),
        "max_ms": round(1000 * ordered[-1], 3),
    }
    for pct in PERCENTILES:
        out[f"p{pct}_ms"] = round(1000 * percentile(ordered, pct), 3)
    return out


@dataclass
class OperationStats:
    """Outcomes of one measured phase of one operation type."""

    name: str
    latencies: list[float] = field(default_factory=list)
    errors: Counter[str] = field(default_factory=Counter)
    timeouts: int = 0
    wall_seconds: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def ok(self, seconds: float) -> None:
        self.latencies.append(seconds)

    def error(self, kind: str) -> None:
        self.errors[kind] += 1

    @property
    def attempts(self) -> int:
        return len(self.latencies) + sum(self.errors.values()) + self.timeouts

    def to_dict(self) -> dict[str, Any]:
        attempts = self.attempts
        return {
            "operation": self.name,
            "attempts": attempts,
            "succeeded": len(self.latencies),
            "errors": dict(self.errors),
            "timeouts": self.timeouts,
            "error_rate": round(sum(self.errors.values()) / attempts, 6) if attempts else 0.0,
            "timeout_rate": round(self.timeouts / attempts, 6) if attempts else 0.0,
            "wall_seconds": round(self.wall_seconds, 3),
            "throughput_per_second": (
                round(len(self.latencies) / self.wall_seconds, 3) if self.wall_seconds else None
            ),
            "latency": summarize(self.latencies),
            **self.extra,
        }


def merge(name: str, parts: list[OperationStats]) -> OperationStats:
    """Combine repetitions; wall time adds up so throughput stays an average."""
    merged = OperationStats(name)
    for part in parts:
        merged.latencies.extend(part.latencies)
        merged.errors.update(part.errors)
        merged.timeouts += part.timeouts
        merged.wall_seconds += part.wall_seconds
    return merged
