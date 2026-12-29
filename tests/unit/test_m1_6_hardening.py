"""Offline tests for M1.6 production hardening.

Covers the serving-epoch (ABA) check, retrieval consistency metrics, retry
reconstruction decisions, readiness reporting and periodic metrics logging. The
database-level guards and the live interleavings are in the M1.6 integration suite.
"""

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from qdrant_client import AsyncQdrantClient

from ragforge.adapters.embeddings import DeterministicEmbeddingProvider
from ragforge.adapters.fusion import ReciprocalRankFusion
from ragforge.adapters.vector_stores.qdrant import QdrantVectorStore
from ragforge.api.app import create_app
from ragforge.api.dependencies import get_uow_factory, get_vector_store, reset_dependencies
from ragforge.core.config import Settings
from ragforge.core.metrics import MetricsSnapshotLogger, PipelineMetrics
from ragforge.domain.enums import DocumentVersionStatus, SearchStrategy
from ragforge.domain.exceptions import RetrievalConsistencyError
from ragforge.domain.models import DocumentVersionRecord, TenantContext, TenantScope
from ragforge.ports.embedding_spaces import EmbeddingSpaceRuntime
from ragforge.services.embedding_migration import EmbeddingMigrationService
from ragforge.services.retrieval import TENANT_EPOCH_MAX_ATTEMPTS, RetrievalService
from tests.unit.test_m1_5_embedding_spaces import (
    _ExplodingProvider,
    _ScopeAuthority,
    _seeded_space_store,
    _space,
    _StaticRegistry,
)

MIGRATION_0005 = (
    Path(__file__).resolve().parents[2]
    / "src/ragforge/adapters/postgres/migrations/versions/20261221_0005_m1_6_integrity_guards.py"
)


def _scope(tenant: UUID, col: UUID, cg: int, space: Any, epoch: int) -> TenantScope:
    return TenantScope(
        tenant_id=tenant,
        collection_id=col,
        collection_generation=cg,
        vector_dimension=space.dimension,
        embedding_space=space,
        serving_epoch=epoch,
    )


# --------------------------------------------------------------------------------------
# Serving epoch (objective D)
# --------------------------------------------------------------------------------------


def test_aba_switch_with_identical_generation_and_space_is_a_different_epoch() -> None:
    """Activation then rollback restores generation and space but not the epoch."""
    tenant, col, space = uuid4(), uuid4(), _space(dimension=8)
    before = _scope(tenant, col, 1, space, epoch=4)
    after_aba = _scope(tenant, col, 1, space, epoch=6)
    assert not RetrievalService._same_serving_epoch(before, after_aba)
    assert RetrievalService._same_serving_epoch(before, _scope(tenant, col, 1, space, epoch=4))


def test_tenant_scope_rejects_negative_epoch() -> None:
    space = _space(dimension=8)
    with pytest.raises(ValueError):
        _scope(uuid4(), uuid4(), 1, space, epoch=-1)


async def _epoch_service(
    epochs: list[int], metrics: PipelineMetrics
) -> tuple[RetrievalService, _ScopeAuthority, TenantContext]:
    client = AsyncQdrantClient(location=":memory:")
    tenant, col, space = uuid4(), uuid4(), _space(dimension=8)
    store = await _seeded_space_store(client, space, tenant, col, cg=1)
    authority = _ScopeAuthority([_scope(tenant, col, 1, space, epoch=e) for e in epochs])
    service = RetrievalService(
        embedding_provider=_ExplodingProvider(),
        vector_store=store,
        fusion=ReciprocalRankFusion(),
        chunk_authority=authority,
        space_registry=_StaticRegistry(
            {space.id: EmbeddingSpaceRuntime(space, DeterministicEmbeddingProvider(8), store)}
        ),
        metrics=metrics,
    )
    return service, authority, TenantContext(tenant_id=tenant, collection_id=col)


@pytest.mark.parametrize("strategy", [SearchStrategy.DENSE, SearchStrategy.HYBRID])
async def test_aba_switch_during_a_query_forces_a_re_run(strategy: SearchStrategy) -> None:
    """Regression (ABA): generation 1 -> 2 -> 1 while a query ran on generation 1.

    Generation and space compare equal before and after, so the M1.5 check accepted the
    results although they were produced across two serving switches.
    """
    metrics = PipelineMetrics()
    service, authority, ctx = await _epoch_service([3, 5, 5], metrics)
    results = await service.retrieve("doc", top_k=3, search_strategy=strategy, tenant=ctx)
    assert results
    assert authority.resolutions == 3  # one discarded run, one validated run
    snap = metrics.snapshot()
    assert snap["retrieval_epoch_retries_total"] == 1
    assert snap["retrieval_consistency_failures_total"] == 0


async def test_unstable_epoch_fails_closed_and_is_counted() -> None:
    metrics = PipelineMetrics()
    epochs = list(range(1, TENANT_EPOCH_MAX_ATTEMPTS + 3))
    service, _authority, ctx = await _epoch_service(epochs, metrics)
    with pytest.raises(RetrievalConsistencyError):
        await service.retrieve("doc", top_k=3, tenant=ctx)
    snap = metrics.snapshot()
    assert snap["retrieval_epoch_retries_total"] == TENANT_EPOCH_MAX_ATTEMPTS
    assert snap["retrieval_consistency_failures_total"] == 1


# --------------------------------------------------------------------------------------
# Retry reconstruction decisions (objective C)
# --------------------------------------------------------------------------------------


def _version(status: DocumentVersionStatus, content_hash: str = "h1") -> DocumentVersionRecord:
    return DocumentVersionRecord(
        tenant_id=uuid4(),
        collection_id=uuid4(),
        document_id=uuid4(),
        generation=1,
        content_hash=content_hash,
        indexing_fingerprint="fp",
        status=status,
    )


S = DocumentVersionStatus


@pytest.mark.parametrize(
    ("standby", "serving", "expected"),
    [
        (None, _version(S.ACTIVE), True),  # never staged (e.g. pinned ingestion)
        (None, _version(S.STAGED), True),  # serving content still in flight
        (_version(S.FAILED), _version(S.ACTIVE), True),
        (_version(S.SUPERSEDED), _version(S.ACTIVE), True),
        (_version(S.ACTIVE, "old"), _version(S.ACTIVE, "new"), True),  # diverged copy
        (_version(S.ACTIVE), _version(S.ACTIVE), False),  # complete
        (_version(S.STAGED), _version(S.ACTIVE), False),  # in flight: re-drive instead
        (_version(S.STAGED, "old"), _version(S.ACTIVE, "new"), False),
        (None, None, False),  # nothing to carry over
        (None, _version(S.SUPERSEDED), False),
        (_version(S.FAILED), _version(S.FAILED), False),
    ],
)
def test_needs_reconstruction(
    standby: DocumentVersionRecord | None,
    serving: DocumentVersionRecord | None,
    expected: bool,
) -> None:
    assert EmbeddingMigrationService._needs_reconstruction(standby, serving) is expected


# --------------------------------------------------------------------------------------
# Readiness and metrics (objective E)
# --------------------------------------------------------------------------------------


class _DownStore(QdrantVectorStore):
    def __init__(self) -> None:
        super().__init__(
            client=AsyncQdrantClient(location=":memory:"), collection_name="x", dimension=8
        )

    async def ping(self) -> None:
        raise ConnectionError("http://secret-host:6333 refused (api-key=hunter2)")


class _BrokenUoW:
    async def __aenter__(self) -> "_BrokenUoW":
        raise OSError("connection to postgresql://user:pw@db-host/x refused")

    async def __aexit__(self, *exc: object) -> None:
        return None


async def _ready(app: Any) -> tuple[int, dict[str, Any]]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health/ready")
    return response.status_code, response.json()


def _app(*, database: bool, store: Callable[[], QdrantVectorStore], uow: Any = None) -> Any:
    reset_dependencies()
    settings = Settings(
        env="test",
        database_url="postgresql+asyncpg://u:p@127.0.0.1:1/x" if database else None,
    )
    app = create_app(settings=settings)
    app.dependency_overrides[get_vector_store] = store
    if uow is not None:
        app.dependency_overrides[get_uow_factory] = lambda: uow
    return app


async def test_many_readiness_questions_cost_one_check(monkeypatch: pytest.MonkeyPatch) -> None:
    from ragforge.api.routes import health

    class Counting(QdrantVectorStore):
        pings = 0

        async def ping(self) -> None:
            Counting.pings += 1
            await asyncio.sleep(0.05)

    store = Counting(
        client=AsyncQdrantClient(location=":memory:"), collection_name="r", dimension=8
    )
    app = _app(database=False, store=lambda: store)
    answers = await asyncio.gather(*(_ready(app) for _ in range(50)))
    assert {status for status, _ in answers} == {200}
    assert Counting.pings == 1  # anybody may ask, without a key
    monkeypatch.setattr(health, "READINESS_CACHE_SECONDS", 0.0)
    await _ready(app)
    assert Counting.pings == 2


async def test_readiness_ok_when_dependencies_answer() -> None:
    memory_store = QdrantVectorStore(
        client=AsyncQdrantClient(location=":memory:"), collection_name="r", dimension=8
    )
    status, body = await _ready(_app(database=False, store=lambda: memory_store))
    assert status == 200
    assert body == {
        "status": "ready",
        "service": "ragforge",
        "checks": {"postgres": "not_configured", "qdrant": "ok"},
        "features": {"uploads": "enabled", "llm_fallback": body["features"]["llm_fallback"]},
    }


async def test_readiness_503_without_leaking_error_details(
    caplog: pytest.LogCaptureFixture,
) -> None:
    down = _DownStore()
    app = _app(database=True, store=lambda: down, uow=_BrokenUoW)
    with caplog.at_level(logging.WARNING):
        status, body = await _ready(app)
    assert status == 503
    assert body["status"] == "not_ready"
    assert body["checks"] == {"postgres": "unavailable", "qdrant": "unavailable"}
    for text in (str(body), caplog.text):
        for secret in ("secret-host", "hunter2", "pw@", "db-host"):
            assert secret not in text


async def test_liveness_is_unchanged_and_dependency_free() -> None:
    app = _app(database=True, store=_DownStore, uow=_BrokenUoW)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "service": "ragforge"}


def test_processes_without_a_heartbeat_do_not_report_a_healthy_worker() -> None:
    snap = PipelineMetrics().snapshot()
    assert snap["worker_healthy"] is None and snap["last_heartbeat_at"] is None


def test_metrics_snapshot_logger_respects_interval(caplog: pytest.LogCaptureFixture) -> None:
    now = [100.0]
    metrics = PipelineMetrics()
    metrics.inc_dead_letters(2)
    reporter = MetricsSnapshotLogger(
        metrics, role="indexing_worker", interval_seconds=60, clock=lambda: now[0]
    )
    with caplog.at_level(logging.INFO, logger="ragforge.metrics"):
        assert reporter.maybe_log() is False  # interval not yet elapsed
        now[0] += 60
        assert reporter.maybe_log() is True
        assert reporter.maybe_log() is False
        now[0] += 59.9
        assert reporter.maybe_log() is False
        now[0] += 0.1
        assert reporter.maybe_log() is True
    records = [r for r in caplog.records if r.name == "ragforge.metrics"]
    assert len(records) == 2
    assert "role=indexing_worker" in records[0].getMessage()
    assert '"dead_letters_total": 2' in records[0].getMessage()


def test_metrics_snapshot_logger_disabled_with_zero_interval() -> None:
    now = [0.0]
    reporter = MetricsSnapshotLogger(
        PipelineMetrics(), role="outbox_publisher", interval_seconds=0, clock=lambda: now[0]
    )
    now[0] += 10_000
    assert reporter.maybe_log() is False


# --------------------------------------------------------------------------------------
# Migration 0005 (objective B): static checks; behaviour is tested live
# --------------------------------------------------------------------------------------


def test_migration_0005_guards_every_immutable_column_and_is_reversible() -> None:
    source = MIGRATION_0005.read_text(encoding="utf-8")
    for column in (
        "provider",
        "model",
        "model_revision",
        "dimension",
        "distance",
        "fingerprint",
        "qdrant_collection",
    ):
        assert f"NEW.{column} IS DISTINCT FROM OLD.{column}" in source, column
    for name in (
        "trg_collections_serving_epoch",
        "trg_embedding_spaces_guard",
        "trg_generation_bindings_guard",
        "trg_embedding_migrations_guard",
    ):
        assert source.count(name) == 2, name  # created in upgrade, dropped in downgrade
    assert 'drop_column("collections", "serving_epoch")' in source


MIGRATION_0006 = MIGRATION_0005.with_name("20261221_0006_m1_6_delete_insert_guards.py")


def test_migration_0006_closes_delete_and_insert_paths_and_is_reversible() -> None:
    source = MIGRATION_0006.read_text(encoding="utf-8")
    for name in (
        "trg_generation_bindings_delete_guard",
        "trg_embedding_migrations_delete_guard",
        "trg_embedding_migrations_insert_guard",
    ):
        assert source.count(name) == 2, name  # created in upgrade, dropped in downgrade
    assert "BEFORE DELETE" in source and "BEFORE INSERT" in source
    # Deletes are allowed only once the parent collection is gone (its ON DELETE CASCADE).
    assert "c.tenant_id = OLD.tenant_id AND c.id = OLD.collection_id" in source


async def test_retry_rejects_a_negative_reconstruction_cap() -> None:
    service = EmbeddingMigrationService(lambda: None, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await service.retry(uuid4(), max_reconstructions=-1)
