import copy
import json
import logging
import time
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from threading import Lock
from typing import Any

from ragforge.domain.usage import UsageCounters


@dataclass(frozen=True)
class OperationEvent:
    """One finished operation. All texts come from fixed lists or the configuration."""

    operation: str
    outcome: str
    seconds: float
    provider: str = ""
    model: str = ""
    items: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    # None: the model has no known price.
    cost_nano_usd: int | None = 0


@dataclass
class LatencySummary:
    """Bounded in-memory latency accumulator for observability."""

    count: int = 0
    total_seconds: float = 0.0
    max_seconds: float = 0.0
    last_seconds: float = 0.0

    def observe(self, duration_seconds: float) -> None:
        val = max(0.0, float(duration_seconds))
        self.count += 1
        self.total_seconds += val
        self.last_seconds = val
        if val > self.max_seconds:
            self.max_seconds = val

    @property
    def avg_seconds(self) -> float:
        return self.total_seconds / self.count if self.count > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "total_seconds": round(self.total_seconds, 6),
            "avg_seconds": round(self.avg_seconds, 6),
            "max_seconds": round(self.max_seconds, 6),
            "last_seconds": round(self.last_seconds, 6),
        }


HTTP_LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)


@dataclass
class Histogram:
    """Latency histogram over ``HTTP_LATENCY_BUCKETS`` (values above the last only count)."""

    buckets: list[int] = field(default_factory=lambda: [0] * len(HTTP_LATENCY_BUCKETS))
    count: int = 0
    total_seconds: float = 0.0

    def observe(self, seconds: float) -> None:
        self.count += 1
        self.total_seconds += seconds
        index = bisect_left(HTTP_LATENCY_BUCKETS, seconds)
        if index < len(self.buckets):
            self.buckets[index] += 1


@dataclass
class HttpRequestStats:
    """Requests by (route template, method, status) and latency by route template."""

    counts: dict[tuple[str, str, int], int] = field(default_factory=dict)
    latency: dict[str, Histogram] = field(default_factory=dict)


@dataclass
class PipelineMetrics:
    """Thread-safe observability counters, gauges, and latency trackers for M1.2."""

    published_events_total: int = 0
    consumed_events_total: int = 0
    retries_total: int = 0
    dead_letters_total: int = 0
    reconciliation_discrepancies_total: int = 0
    # Repair upserts undone because their version stopped being servable mid-run.
    reconciliation_repairs_compensated_total: int = 0
    # Retrieval re-runs caused by a serving switch, and requests that gave up (HTTP 503).
    retrieval_epoch_retries_total: int = 0
    retrieval_consistency_failures_total: int = 0
    # Requests answered in retrieval order because the reranker failed or timed out.
    rerank_failures_total: int = 0
    consumer_lag: dict[str, int] = field(default_factory=dict)
    # Event transport (Kafka) outages seen by the outbox publisher (M1.8): failed publish
    # cycles, events handed back to the outbox without spending an attempt, and whether
    # the broker accepted the last publish (None until the publisher has tried).
    transport_unavailable_total: int = 0
    transport_released_events_total: int = 0
    transport_available: bool | None = None
    # Admission control: cycles deferred because the indexing backlog was at its cap,
    # and the last measured published-but-unprocessed backlog (None = unknown).
    admission_deferrals_total: int = 0
    indexing_backlog: int | None = None
    dead_letters_replayed_total: int = 0
    # None until this process records a heartbeat: a process without a worker or
    # publisher loop (e.g. the API) must not report a worker as healthy.
    worker_healthy: bool | None = None
    last_heartbeat_at: datetime | None = None
    processing_latency: LatencySummary = field(default_factory=LatencySummary)
    embedding_latency: LatencySummary = field(default_factory=LatencySummary)
    qdrant_upsert_latency: LatencySummary = field(default_factory=LatencySummary)
    rerank_latency: LatencySummary = field(default_factory=LatencySummary)
    extraction_latency: LatencySummary = field(default_factory=LatencySummary)
    # Files by outcome: "ok" or the kind of the error.
    extractions_total: dict[str, int] = field(default_factory=dict)
    # Files that are extracted or wait now, and what this process allows (None: it has not
    # extracted anything, so nothing is known).
    extraction_running: int = 0
    extraction_waiting: int = 0
    extraction_slots: int | None = None
    extraction_memory_limit_bytes: int | None = None
    # Largest memory of an extraction process so far.
    extraction_peak_memory_bytes: int = 0
    # Files refused before an extraction began, by fixed reason code.
    uploads_rejected_total: dict[str, int] = field(default_factory=dict)
    # Use of the fallback LLM provider by outcome, and whether it can be used (None: there is
    # none, False: it refused its credentials).
    llm_fallback_total: dict[str, int] = field(default_factory=dict)
    llm_fallback_available: bool | None = None
    # Whether the primary provider failed so often that the fallback answers (None: there is
    # no fallback).
    llm_primary_paused: bool | None = None
    # Part of today's LLM budget that is spent (None: no budget), and calls it refused.
    llm_budget_used_ratio: float | None = None
    llm_budget_refused_total: dict[str, int] = field(default_factory=dict)
    # Authentication outcomes. Deliberately unlabelled by tenant or key: global metrics
    # must not reveal which tenants exist or how active they are.
    api_auth_success_total: int = 0
    api_auth_static_key_total: int = 0
    api_auth_failures_total: dict[str, int] = field(default_factory=dict)
    # Usage statistics that could not be written, and counts given up for lack of memory.
    usage_flush_failures_total: int = 0
    usage_dropped_total: int = 0
    # Aggregates of all tenants by (operation, outcome, provider, model).
    _operations: dict[tuple[str, str, str, str], UsageCounters] = field(
        default_factory=dict, repr=False
    )
    _usage_listener: Callable[[OperationEvent], None] | None = field(default=None, repr=False)
    _http: HttpRequestStats = field(default_factory=HttpRequestStats, repr=False)
    _lock: Lock = field(default_factory=Lock, repr=False, compare=False)

    def inc_published(self, count: int = 1) -> None:
        with self._lock:
            self.published_events_total += count

    def inc_consumed(self, count: int = 1) -> None:
        with self._lock:
            self.consumed_events_total += count

    def inc_retries(self, count: int = 1) -> None:
        with self._lock:
            self.retries_total += count

    def inc_dead_letters(self, count: int = 1) -> None:
        with self._lock:
            self.dead_letters_total += count

    def inc_reconciliation_discrepancies(self, count: int = 1) -> None:
        with self._lock:
            self.reconciliation_discrepancies_total += count

    def inc_reconciliation_repairs_compensated(self, count: int = 1) -> None:
        with self._lock:
            self.reconciliation_repairs_compensated_total += count

    def inc_retrieval_epoch_retries(self, count: int = 1) -> None:
        with self._lock:
            self.retrieval_epoch_retries_total += count

    def inc_retrieval_consistency_failures(self, count: int = 1) -> None:
        with self._lock:
            self.retrieval_consistency_failures_total += count

    def observe_rerank(self, seconds: float, failure: str | None) -> None:
        with self._lock:
            self.rerank_latency.observe(seconds)
            self.rerank_failures_total += failure is not None
        self.observe_operation("rerank", seconds, outcome=failure or "ok")

    def set_usage_listener(self, listener: Callable[[OperationEvent], None] | None) -> None:
        """Also pass every observed operation on, to be counted per tenant."""
        self._usage_listener = listener

    def observe_operation(
        self,
        operation: str,
        seconds: float,
        *,
        outcome: str = "ok",
        provider: str = "",
        model: str = "",
        items: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_nano_usd: int | None = 0,
    ) -> None:
        """Record a finished request or stage. Never raises: statistics must not break it."""
        event = OperationEvent(
            operation, outcome, seconds, provider, model, items, input_tokens, output_tokens,
            cost_nano_usd,
        )  # fmt: skip
        with self._lock:
            key = (operation, outcome, provider, model)
            self._operations.setdefault(key, UsageCounters()).observe(
                seconds,
                items=items,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_nano_usd=cost_nano_usd,
            )
        if self._usage_listener is not None:
            try:
                self._usage_listener(event)
            except Exception:
                logging.getLogger(__name__).exception("Usage could not be counted")

    def operations(self) -> dict[tuple[str, str, str, str], UsageCounters]:
        """Consistent copy of the operation statistics of this process."""
        with self._lock:
            return copy.deepcopy(self._operations)

    def inc_usage_flush_failures(self) -> None:
        with self._lock:
            self.usage_flush_failures_total += 1

    def inc_usage_dropped(self, count: int = 1) -> None:
        with self._lock:
            self.usage_dropped_total += count

    def set_extraction_load(self, running: int, waiting: int) -> None:
        with self._lock:
            self.extraction_running = running
            self.extraction_waiting = waiting

    def set_extraction_plan(self, slots: int, memory_bytes: int) -> None:
        with self._lock:
            self.extraction_slots = slots
            self.extraction_memory_limit_bytes = memory_bytes

    def inc_upload_rejected(self, reason: str) -> None:
        with self._lock:
            self.uploads_rejected_total[reason] = self.uploads_rejected_total.get(reason, 0) + 1

    def inc_llm_fallback(self, outcome: str) -> None:
        with self._lock:
            self.llm_fallback_total[outcome] = self.llm_fallback_total.get(outcome, 0) + 1

    def set_llm_fallback_available(self, available: bool) -> None:
        with self._lock:
            self.llm_fallback_available = available

    def set_llm_primary_paused(self, paused: bool) -> None:
        with self._lock:
            self.llm_primary_paused = paused

    def set_llm_budget_used(self, ratio: float) -> None:
        with self._lock:
            self.llm_budget_used_ratio = round(ratio, 6)

    def inc_llm_budget_refused(self, scope: str) -> None:
        with self._lock:
            self.llm_budget_refused_total[scope] = self.llm_budget_refused_total.get(scope, 0) + 1

    def observe_extraction(self, seconds: float, outcome: str, peak_memory_bytes: int = 0) -> None:
        with self._lock:
            self.extraction_peak_memory_bytes = max(
                self.extraction_peak_memory_bytes, peak_memory_bytes
            )
            self.extraction_latency.observe(seconds)
            self.extractions_total[outcome] = self.extractions_total.get(outcome, 0) + 1
        self.observe_operation("extraction", seconds, outcome=outcome)

    def record_transport_unavailable(self, released: int) -> None:
        with self._lock:
            self.transport_unavailable_total += 1
            self.transport_released_events_total += max(0, released)
            self.transport_available = False

    def record_transport_available(self) -> None:
        with self._lock:
            self.transport_available = True

    def record_admission(self, backlog: int | None, *, deferred: bool) -> None:
        with self._lock:
            self.indexing_backlog = backlog
            if deferred:
                self.admission_deferrals_total += 1

    def inc_dead_letters_replayed(self, count: int = 1) -> None:
        with self._lock:
            self.dead_letters_replayed_total += count

    def set_consumer_lag(self, partition_lag: dict[str, int]) -> None:
        with self._lock:
            self.consumer_lag = dict(partition_lag)

    def observe_processing_latency(self, duration_seconds: float) -> None:
        with self._lock:
            self.processing_latency.observe(duration_seconds)

    def observe_embedding_latency(self, duration_seconds: float) -> None:
        with self._lock:
            self.embedding_latency.observe(duration_seconds)

    def observe_qdrant_upsert_latency(self, duration_seconds: float) -> None:
        with self._lock:
            self.qdrant_upsert_latency.observe(duration_seconds)

    def inc_auth_success(self, *, static_key: bool = False) -> None:
        with self._lock:
            self.api_auth_success_total += 1
            if static_key:
                self.api_auth_static_key_total += 1

    def inc_auth_failure(self, reason: str) -> None:
        """Count a rejected authentication by fixed reason code (never tenant/key data)."""
        with self._lock:
            self.api_auth_failures_total[reason] = self.api_auth_failures_total.get(reason, 0) + 1

    def observe_http_request(self, route: str, method: str, status: int, seconds: float) -> None:
        with self._lock:
            key = (route, method, status)
            self._http.counts[key] = self._http.counts.get(key, 0) + 1
            self._http.latency.setdefault(route, Histogram()).observe(seconds)

    def http_requests(self) -> HttpRequestStats:
        """Consistent copy of the HTTP request statistics."""
        with self._lock:
            return copy.deepcopy(self._http)

    def record_heartbeat(self, healthy: bool = True) -> None:
        with self._lock:
            self.worker_healthy = healthy
            self.last_heartbeat_at = datetime.now(UTC)

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of metrics."""
        with self._lock:
            return {
                "published_events_total": self.published_events_total,
                "consumed_events_total": self.consumed_events_total,
                "retries_total": self.retries_total,
                "dead_letters_total": self.dead_letters_total,
                "reconciliation_discrepancies_total": self.reconciliation_discrepancies_total,
                "reconciliation_repairs_compensated_total": (
                    self.reconciliation_repairs_compensated_total
                ),
                "retrieval_epoch_retries_total": self.retrieval_epoch_retries_total,
                "retrieval_consistency_failures_total": (self.retrieval_consistency_failures_total),
                "rerank_failures_total": self.rerank_failures_total,
                "transport_unavailable_total": self.transport_unavailable_total,
                "transport_released_events_total": self.transport_released_events_total,
                "transport_available": self.transport_available,
                "admission_deferrals_total": self.admission_deferrals_total,
                "indexing_backlog": self.indexing_backlog,
                "dead_letters_replayed_total": self.dead_letters_replayed_total,
                "consumer_lag": dict(self.consumer_lag),
                "total_consumer_lag": sum(self.consumer_lag.values()),
                "worker_healthy": self.worker_healthy,
                "last_heartbeat_at": (
                    self.last_heartbeat_at.isoformat() if self.last_heartbeat_at else None
                ),
                "processing_latency": self.processing_latency.to_dict(),
                "embedding_latency": self.embedding_latency.to_dict(),
                "qdrant_upsert_latency": self.qdrant_upsert_latency.to_dict(),
                "rerank_latency": self.rerank_latency.to_dict(),
                "extraction_latency": self.extraction_latency.to_dict(),
                "extractions_total": dict(self.extractions_total),
                "extraction_running": self.extraction_running,
                "extraction_waiting": self.extraction_waiting,
                "extraction_slots": self.extraction_slots,
                "extraction_memory_limit_bytes": self.extraction_memory_limit_bytes,
                "extraction_peak_memory_bytes": self.extraction_peak_memory_bytes,
                "uploads_rejected_total": dict(self.uploads_rejected_total),
                "llm_fallback_total": dict(self.llm_fallback_total),
                "llm_fallback_available": self.llm_fallback_available,
                "llm_primary_paused": self.llm_primary_paused,
                "llm_budget_used_ratio": self.llm_budget_used_ratio,
                "llm_budget_refused_total": dict(self.llm_budget_refused_total),
                "usage_flush_failures_total": self.usage_flush_failures_total,
                "usage_dropped_total": self.usage_dropped_total,
                "api_auth_success_total": self.api_auth_success_total,
                "api_auth_static_key_total": self.api_auth_static_key_total,
                "api_auth_failures_total": dict(self.api_auth_failures_total),
            }

    @staticmethod
    def monotonic() -> float:
        return time.monotonic()


class MetricsSnapshotLogger:
    """Emits a structured metrics snapshot at most once per interval (0 disables).

    Worker processes expose no HTTP endpoint, so their counters (dead letters, retries,
    lag, health) are otherwise invisible. The snapshot holds aggregate counters only:
    no tenant ids, document content or credentials.
    """

    def __init__(
        self,
        metrics: PipelineMetrics,
        *,
        role: str,
        interval_seconds: float,
        clock: Callable[[], float] = time.monotonic,
        logger: logging.Logger | None = None,
    ) -> None:
        self._metrics = metrics
        self._role = role
        self._interval = max(0.0, float(interval_seconds))
        self._clock = clock
        self._logger = logger or logging.getLogger("ragforge.metrics")
        self._last = clock()

    def maybe_log(self) -> bool:
        """Log a snapshot if the interval has elapsed since the last one."""
        if self._interval <= 0:
            return False
        now = self._clock()
        if now - self._last < self._interval:
            return False
        self._last = now
        self._logger.info(
            "pipeline_metrics role=%s snapshot=%s",
            self._role,
            json.dumps(self._metrics.snapshot(), sort_keys=True, default=str),
        )
        return True
