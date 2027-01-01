"""Usage statistics, request ids, access logs and diagnostics (M2.5)."""

import asyncio
import json
import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from ragforge.api.app import create_app
from ragforge.api.dependencies import get_usage_store
from ragforge.api.observability import render_prometheus
from ragforge.cli import build_parser
from ragforge.core.config import Settings
from ragforge.core.context import (
    OperationContext,
    current_context,
    new_correlation_id,
    operation_context,
    request_id_from,
)
from ragforge.core.logging import JsonFormatter
from ragforge.core.metrics import PipelineMetrics
from ragforge.core.pricing import LLMPrice, LLMPrices
from ragforge.domain.exceptions import LLMRateLimitError, PersistenceError
from ragforge.domain.models import GenerationRequest, GenerationResponse, LLMUsage
from ragforge.domain.usage import (
    LATENCY_BUCKETS,
    OPERATIONS,
    TenantPipelineStatus,
    UsageCounters,
    UsageKey,
    UsageReportRow,
    bucket_percentile,
)
from ragforge.ports.llm import BaseLLMProvider
from ragforge.ports.usage import BaseUsageStore
from ragforge.services.diagnostics import diagnose_backlog
from ragforge.services.llm_router import LLMRouter
from ragforge.services.usage import UsageRecorder

TENANT_A = UUID(int=0xA)
TENANT_B = UUID(int=0xB)
NOW = datetime(2026, 12, 25, 10, 42, tzinfo=UTC)


class MemoryStore(BaseUsageStore):
    def __init__(self) -> None:
        self.rows: dict[UsageKey, UsageCounters] = {}
        self.error: Exception | None = None
        self.compactions: list[tuple[datetime, datetime]] = []
        self.reports: list[tuple[UUID, dict[str, Any]]] = []
        self.report_rows = [UsageReportRow(UsageCounters(count=1), operation="query")]

    async def add(self, counters: Mapping[UsageKey, UsageCounters]) -> None:
        if self.error is not None:
            raise self.error
        for key, value in counters.items():
            self.rows.setdefault(key, UsageCounters()).add(value)

    async def report(
        self,
        tenant_id: UUID,
        start: datetime,
        end: datetime,
        *,
        group_by: Sequence[str] = ("operation",),
        interval: str | None = None,
        operation: str | None = None,
        limit: int = 1000,
    ) -> list[UsageReportRow]:
        self.reports.append(
            (tenant_id, {"start": start, "end": end, "group_by": group_by, "interval": interval})
        )
        return self.report_rows[:limit]

    async def cost_since(self, start: datetime, tenant_id: UUID | None) -> int:
        return 0

    async def compact(self, hourly_before: datetime, daily_before: datetime) -> tuple[int, int]:
        self.compactions.append((hourly_before, daily_before))
        return 0, 0

    async def pipeline(self, tenant_id: UUID) -> TenantPipelineStatus:
        self.reports.append((tenant_id, {}))
        return TenantPipelineStatus(1, 2, 2, 9, 0, 0, 0, 0.0, 0, 2, 9, NOW)


def recorder(store: BaseUsageStore, **options: Any) -> tuple[UsageRecorder, PipelineMetrics]:
    metrics = PipelineMetrics()
    return UsageRecorder(store, metrics, clock=lambda: NOW, **options), metrics


def as_tenant(tenant: UUID | None, key: str = "k1") -> Any:
    return operation_context(OperationContext("request-1", tenant, key, "query"))


# --- counters -------------------------------------------------------------------------------


def test_percentiles_come_from_the_histogram_and_never_exceed_the_maximum() -> None:
    counters = UsageCounters()
    for _ in range(95):
        counters.observe(0.03)
    for _ in range(5):
        counters.observe(200.0)
    p50 = bucket_percentile(counters.latency_buckets, 50, counters.latency_max_seconds)
    p99 = bucket_percentile(counters.latency_buckets, 99, counters.latency_max_seconds)
    assert p50 is not None and 0.025 <= p50 <= 0.05
    assert p99 is not None and 120 <= p99 <= 200
    assert bucket_percentile([0] * LATENCY_BUCKETS, 50, 0.0) is None
    single = UsageCounters()
    single.observe(0.3)
    assert bucket_percentile(single.latency_buckets, 99, 0.3) == pytest.approx(0.3, abs=0.01)


def test_unknown_prices_are_counted_and_not_guessed() -> None:
    prices = LLMPrices({"openai/GPT-6-luna": LLMPrice(input=0.10, output=0.50)})
    assert prices.cost_nano_usd("openai", "gpt-6-luna", 1_000_000, 1_000_000) == 600_000_000
    assert prices.cost_nano_usd("openai", "another", 1, 1) is None
    counters = UsageCounters()
    counters.observe(1.0, input_tokens=5, cost_nano_usd=None)
    assert (counters.unpriced, counters.cost_nano_usd) == (1, 0)


# --- recorder -------------------------------------------------------------------------------


async def test_work_is_counted_for_its_own_tenant_only() -> None:
    store = MemoryStore()
    usage, metrics = recorder(store)

    async def work(tenant: UUID, times: int) -> None:
        with as_tenant(tenant):
            for _ in range(times):
                metrics.observe_operation("query", 0.1, input_tokens=10)
                await asyncio.sleep(0)

    await asyncio.gather(work(TENANT_A, 3), work(TENANT_B, 5))
    metrics.observe_operation("query", 0.1)  # nobody's: visible in the metrics only
    with as_tenant(None):
        metrics.observe_operation("query", 0.1)

    assert await usage.flush() == 2
    assert {key.tenant_id: value.count for key, value in store.rows.items()} == {
        TENANT_A: 3,
        TENANT_B: 5,
    }
    assert {key.bucket_start for key in store.rows} == {NOW.replace(minute=0)}
    assert metrics.operations()["query", "ok", "", ""].count == 10
    assert await usage.flush() == 0


async def test_a_database_outage_delays_statistics_and_does_not_lose_them() -> None:
    store = MemoryStore()
    usage, metrics = recorder(store)
    store.error = PersistenceError("down")
    with as_tenant(TENANT_A):
        metrics.observe_operation("query", 0.1)
        assert await usage.flush() == 0
        metrics.observe_operation("query", 0.2)
    assert metrics.usage_flush_failures_total == 1
    store.error = None
    assert await usage.flush() == 1
    (counters,) = store.rows.values()
    assert counters.count == 2 and counters.latency_seconds == pytest.approx(0.3)


async def test_memory_is_bounded_and_lost_counts_are_visible() -> None:
    usage, metrics = recorder(MemoryStore(), max_pending=2)
    for key in ("a", "b", "c", "a"):
        with as_tenant(TENANT_A, key):
            metrics.observe_operation("query", 0.1)
    assert usage.pending_rows == 2
    assert metrics.usage_dropped_total == 1


async def test_retention_runs_once_an_hour_with_the_configured_days() -> None:
    store = MemoryStore()
    usage, _ = recorder(
        store, hourly_retention=timedelta(days=2), daily_retention=timedelta(days=9)
    )
    await usage.compact_if_due()
    await usage.compact_if_due()
    assert store.compactions == [(NOW - timedelta(days=2), NOW - timedelta(days=9))]


async def test_closing_writes_the_rest() -> None:
    store = MemoryStore()
    usage, metrics = recorder(store)
    usage.start(60)
    with as_tenant(TENANT_A):
        metrics.observe_operation("query", 0.1)
    await usage.close()
    assert len(store.rows) == 1


def test_statistics_never_break_the_work() -> None:
    metrics = PipelineMetrics()

    def broken(_: Any) -> None:
        raise RuntimeError("bug")

    metrics.set_usage_listener(broken)
    metrics.observe_operation("query", 0.1)
    assert metrics.operations()["query", "ok", "", ""].count == 1


# --- model calls ----------------------------------------------------------------------------


class FakeModel(BaseLLMProvider):
    def __init__(self, name: str, error: Exception | None = None, usage: bool = True) -> None:
        self._name, self._error, self._usage = name, error, usage
        self.model = "m1"

    @property
    def provider_name(self) -> str:
        return self._name

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        if self._error is not None:
            raise self._error
        usage = LLMUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110)
        return GenerationResponse(
            text="x", provider=self._name, model="m1", usage=usage if self._usage else None
        )


async def test_every_model_call_is_measured_including_the_failed_one() -> None:
    metrics = PipelineMetrics()
    router = LLMRouter(
        FakeModel("groq", LLMRateLimitError("slow down", provider="groq")),
        FakeModel("openai"),
        metrics=metrics,
        prices=LLMPrices({"openai/m1": LLMPrice(input=1, output=2)}),
    )
    await router.generate(GenerationRequest(prompt="q"))
    await router.generate(GenerationRequest(prompt="q", metadata={"purpose": "claim_check"}))
    operations = metrics.operations()
    assert operations["generation", "rate_limited", "groq", "m1"].unpriced == 0
    answered = operations["generation", "ok", "openai", "m1"]
    assert (answered.input_tokens, answered.output_tokens) == (100, 10)
    assert answered.cost_nano_usd == 120_000
    assert operations["verification", "ok", "openai", "m1"].count == 1


async def test_a_reply_without_token_counts_is_reported_as_unpriced() -> None:
    metrics = PipelineMetrics()
    router = LLMRouter(FakeModel("groq", usage=False), metrics=metrics)
    await router.generate(GenerationRequest(prompt="q"))
    assert metrics.operations()["generation", "ok", "groq", "m1"].unpriced == 1


def test_prometheus_output_names_no_tenant_or_key() -> None:
    metrics = PipelineMetrics()
    with as_tenant(TENANT_A, "secretkeyid"):
        metrics.observe_operation(
            "generation", 1.5, provider="groq", model="m1", input_tokens=7, cost_nano_usd=5
        )
    text = render_prometheus(metrics, None)
    assert 'ragforge_operations_total{operation="generation",outcome="ok"} 1' in text
    assert 'ragforge_model_input_tokens_total{provider="groq",model="m1"} 7' in text
    assert 'ragforge_operation_duration_seconds_bucket{operation="generation",le="2.5"} 1' in text
    assert str(TENANT_A) not in text and "secretkeyid" not in text and "tenant" not in text


# --- request ids and logs -------------------------------------------------------------------


@pytest.mark.parametrize("value", ["short", "a" * 65, "with space 1", "line\nbreak1", "", None])
def test_unsafe_request_ids_are_replaced(value: str | None) -> None:
    assert request_id_from(value) != value
    UUID(request_id_from(value))


def test_a_request_id_becomes_the_correlation_id_of_its_work() -> None:
    given = str(uuid4())
    with operation_context(OperationContext(given)):
        assert new_correlation_id() == UUID(given)
    with operation_context(OperationContext("my-request-7")):
        assert new_correlation_id() == new_correlation_id()
    assert new_correlation_id() != new_correlation_id()
    assert current_context() is None


def _settings(**options: Any) -> Settings:
    return Settings(
        _env_file=None,
        env="development",
        embedding_provider="deterministic",
        tenant_api_keys={str(TENANT_A): "key-a", str(TENANT_B): "key-b"},
        **options,
    )


def _client(store: MemoryStore, **options: Any) -> TestClient:
    app = create_app(_settings(**options))
    app.dependency_overrides[get_usage_store] = lambda: store
    return TestClient(app)


def test_responses_carry_the_request_id() -> None:
    client = _client(MemoryStore())
    given = client.get("/health", headers={"X-Request-ID": "trace-12345"})
    assert given.headers["x-request-id"] == "trace-12345"
    replaced = client.get("/health", headers={"X-Request-ID": "no spaces allowed"})
    UUID(replaced.headers["x-request-id"])


def test_log_lines_of_a_request_can_be_found_and_hold_no_secret(
    caplog: pytest.LogCaptureFixture,
) -> None:
    lines: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(JsonFormatter("ragforge", "test").format(record))

    access = logging.getLogger("ragforge.access")
    handler = Capture()
    access.addHandler(handler)
    access.setLevel(logging.INFO)
    try:
        client = _client(MemoryStore())
        client.get("/api/v1/usage", headers={"X-API-Key": "key-a", "X-Request-ID": "trace-777"})
        client.get("/health")
    finally:
        access.removeHandler(handler)
    (line,) = [json.loads(text) for text in lines]
    assert line["request_id"] == "trace-777"
    assert "/usage status=200" in line["message"]
    assert str(TENANT_A) in line["message"] and "key-a" not in line["message"]


# --- API ------------------------------------------------------------------------------------


def test_usage_belongs_to_the_tenant_of_the_key() -> None:
    store = MemoryStore()
    client = _client(store)
    url = f"/api/v1/usage?tenant_id={TENANT_B}&days=2&group_by=key_id&group_by=scope&interval=day"
    response = client.get(url, headers={"X-API-Key": "key-a"})
    assert response.status_code == 200
    assert response.json()["tenant_id"] == str(TENANT_A)
    tenant, query = store.reports[0]
    assert tenant == TENANT_A
    assert query["group_by"] == ["key_id", "scope"] and query["interval"] == "day"
    assert timedelta(days=1) <= query["end"] - query["start"] < timedelta(days=2)
    pipeline = client.get("/api/v1/usage/pipeline", headers={"X-API-Key": "key-b"})
    assert pipeline.json()["chunks"] == 9
    assert store.reports[-1][0] == TENANT_B


def test_usage_needs_a_key_even_in_development() -> None:
    client = TestClient(create_app(Settings(_env_file=None, embedding_provider="deterministic")))
    client.app.dependency_overrides[get_usage_store] = MemoryStore  # type: ignore[attr-defined]
    assert client.get("/api/v1/usage").status_code == 401
    assert client.get("/api/v1/usage/pipeline").status_code == 401


@pytest.mark.parametrize("query", ["days=0", "days=401", "group_by=tenant_id", "operation=x"])
def test_invalid_usage_queries_are_refused(query: str) -> None:
    client = _client(MemoryStore())
    response = client.get(f"/api/v1/usage?{query}", headers={"X-API-Key": "key-a"})
    assert response.status_code == 422


def test_long_reports_say_that_they_are_cut() -> None:
    store = MemoryStore()
    store.report_rows = [UsageReportRow(UsageCounters(count=1), key_id=str(n)) for n in range(1200)]
    body = _client(store).get("/api/v1/usage", headers={"X-API-Key": "key-a"}).json()
    assert body["truncated"] is True and len(body["rows"]) == 1000


# --- operator tools -------------------------------------------------------------------------


def _backlog(**values: float) -> dict[str, float]:
    names = (
        "outbox_pending outbox_processing outbox_dead_letter outbox_oldest_pending_seconds "
        "outbox_expired_leases jobs_unfinished jobs_oldest_unfinished_seconds jobs_failed "
        "migrations_open"
    ).split()
    return dict.fromkeys(names, 0) | values


@pytest.mark.parametrize(
    ("backlog", "check"),
    [
        (_backlog(outbox_oldest_pending_seconds=1000, jobs_oldest_unfinished_seconds=1000),
         "publisher"),
        (_backlog(jobs_oldest_unfinished_seconds=1000), "indexing"),
        (_backlog(outbox_dead_letter=1), "dead_letters"),
    ],
)  # fmt: skip
def test_diagnosis_names_the_part_that_stands_still(backlog: dict[str, float], check: str) -> None:
    errors = [f.check for f in diagnose_backlog(backlog, 900) if f.level == "error"]
    assert errors == [check]


def test_an_idle_pipeline_is_healthy() -> None:
    assert [f.level for f in diagnose_backlog(_backlog(), 900)] == ["ok"]


def test_usage_commands_parse() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["usage", "report", "--tenant-id", str(TENANT_A), "--by", "key_id", "--operation", "query"]
    )
    assert args.tenant_id == TENANT_A and args.by == ["key_id"]
    assert parser.parse_args(["ops", "diagnose"]).max_age_seconds == 900
    assert set(OPERATIONS) >= {"query", "ingest", "generation", "indexing", "embedding"}


def test_the_runtime_role_may_apply_the_retention() -> None:
    """Without DELETE on this table, retention fails and the table grows for ever."""
    root = Path(__file__).parents[2]
    grant = "GRANT DELETE ON usage_rollups TO ragforge_app"
    migrations = root / "src/ragforge/adapters/postgres/migrations/versions"
    assert grant in (root / "deploy/postgres/roles.sql").read_text(encoding="utf-8")
    assert grant in (migrations / "20261225_0009_m2_5_usage_rollups.py").read_text(encoding="utf-8")
