"""Usage of the service by tenant, aggregated over time."""

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID

# Upper bounds in seconds; one more bucket counts everything slower.
LATENCY_BOUNDS = (
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
)  # fmt: skip
LATENCY_BUCKETS = len(LATENCY_BOUNDS) + 1

# Requests of the API.
REQUESTS = ("query", "ingest", "preview", "read", "delete", "replay", "usage")
# What can be measured. A fixed list: names become metric labels and rows.
OPERATIONS = (
    *REQUESTS,
    # Stages of answering.
    "retrieval", "rerank", "generation", "verification", "answer",
    # Stages of ingestion.
    "extraction", "indexing", "embedding",
)  # fmt: skip


@dataclass(frozen=True, order=True)
class UsageKey:
    """What one row of the statistics is about. ``bucket_start`` is a full hour (UTC)."""

    tenant_id: UUID
    bucket_start: datetime
    operation: str
    outcome: str = "ok"
    # Public id of the API key, "static" for a key from the settings, "" for a worker.
    key_id: str = ""
    scope: str = ""
    provider: str = ""
    model: str = ""


@dataclass
class UsageCounters:
    count: int = 0
    latency_seconds: float = 0.0
    latency_max_seconds: float = 0.0
    latency_buckets: list[int] = field(default_factory=lambda: [0] * LATENCY_BUCKETS)
    # Chunks indexed, texts embedded or candidates retrieved, depending on the operation.
    items: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_nano_usd: int = 0
    # Model calls without a known price: the cost is too low by them.
    unpriced: int = 0

    def observe(
        self,
        seconds: float,
        *,
        items: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_nano_usd: int | None = 0,
    ) -> None:
        seconds = max(0.0, seconds)
        self.count += 1
        self.latency_seconds += seconds
        self.latency_max_seconds = max(self.latency_max_seconds, seconds)
        self.latency_buckets[bisect_left(LATENCY_BOUNDS, seconds)] += 1
        self.items += items
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cost_nano_usd += cost_nano_usd or 0
        self.unpriced += cost_nano_usd is None

    def add(self, other: "UsageCounters") -> None:
        self.count += other.count
        self.latency_seconds += other.latency_seconds
        self.latency_max_seconds = max(self.latency_max_seconds, other.latency_max_seconds)
        self.latency_buckets = [
            a + b for a, b in zip(self.latency_buckets, other.latency_buckets, strict=True)
        ]
        self.items += other.items
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cost_nano_usd += other.cost_nano_usd
        self.unpriced += other.unpriced


def bucket_percentile(buckets: Sequence[int], q: float, maximum: float) -> float | None:
    """Percentile estimated from a histogram, by linear interpolation inside a bucket.

    The error is at most the width of the bucket. None without observations.
    """
    total = sum(buckets)
    if not total:
        return None
    rank = total * q / 100
    seen = 0
    for index, count in enumerate(buckets):
        if count and seen + count >= rank:
            lower = LATENCY_BOUNDS[index - 1] if index else 0.0
            upper = LATENCY_BOUNDS[index] if index < len(LATENCY_BOUNDS) else maximum
            upper = max(lower, min(upper, maximum))
            return min(maximum, lower + (upper - lower) * (rank - seen) / count)
        seen += count
    return maximum


@dataclass(frozen=True)
class UsageReportRow:
    """Counters of one group; a dimension that was not asked for is None."""

    counters: UsageCounters
    bucket: datetime | None = None
    operation: str | None = None
    outcome: str | None = None
    key_id: str | None = None
    scope: str | None = None
    provider: str | None = None
    model: str | None = None

    def to_dict(self) -> dict[str, Any]:
        c = self.counters

        def percentile(q: float) -> float | None:
            value = bucket_percentile(c.latency_buckets, q, c.latency_max_seconds)
            return None if value is None else round(value * 1000, 1)

        group = {
            name: value
            for name in ("bucket", "operation", "outcome", "key_id", "scope", "provider", "model")
            if (value := getattr(self, name)) is not None
        }
        return {
            **group,
            "count": c.count,
            "items": c.items,
            "latency_ms": {
                "mean": round(c.latency_seconds / c.count * 1000, 1) if c.count else None,
                "p50": percentile(50),
                "p95": percentile(95),
                "p99": percentile(99),
                "max": round(c.latency_max_seconds * 1000, 1) if c.count else None,
            },
            "input_tokens": c.input_tokens,
            "output_tokens": c.output_tokens,
            "estimated_cost_usd": round(c.cost_nano_usd / 1e9, 6),
            "calls_without_price": c.unpriced,
        }


@dataclass(frozen=True)
class TenantPipelineStatus:
    """Content and indexing state of one tenant, read from the authoritative tables."""

    collections: int
    documents: int
    documents_searchable: int
    chunks: int
    jobs_pending: int
    jobs_running: int
    jobs_failed: int
    # Age of the oldest accepted document that is not searchable yet.
    oldest_unfinished_seconds: float
    dead_letters: int
    documents_indexed_24h: int
    chunks_indexed_24h: int
    last_indexed_at: datetime | None


__all__ = [
    "LATENCY_BOUNDS",
    "LATENCY_BUCKETS",
    "OPERATIONS",
    "REQUESTS",
    "TenantPipelineStatus",
    "UsageCounters",
    "UsageKey",
    "UsageReportRow",
    "bucket_percentile",
]
