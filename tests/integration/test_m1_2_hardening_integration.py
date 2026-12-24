"""Live PostgreSQL + Qdrant regressions for the M1.2 hardening pass.

The outbox is drained through the real ``OutboxPublisher`` into an in-process collector
and fed to real ``DistributedIndexingWorker`` instances, so every test exercises real
PostgreSQL locking/transactions and real Qdrant writes. Kafka transport semantics are
covered by the existing M1.2 live suite and offline consumer tests.
"""

import asyncio
import hashlib
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from qdrant_client import AsyncQdrantClient
from sqlalchemy import text

from ragforge.adapters.embeddings import DeterministicEmbeddingProvider
from ragforge.adapters.postgres import (
    PostgresUnitOfWork,
    check_postgres_health,
    create_postgres_engine,
    create_session_factory,
    get_collection,
)
from ragforge.adapters.vector_stores.qdrant import QdrantVectorStore
from ragforge.domain.enums import (
    DocumentVersionStatus,
    IndexingJobStatus,
    OutboxEventStatus,
)
from ragforge.domain.exceptions import (
    DocumentNotFoundError,
    TenantScopeError,
    VectorStoreError,
)
from ragforge.domain.models import EventEnvelope
from ragforge.ports.messaging import BaseEventConsumer, BaseEventPublisher, ConsumedEvent
from ragforge.services.distributed_ingestion import DistributedIngestionService
from ragforge.services.indexing_worker import DistributedIndexingWorker
from ragforge.services.outbox_publisher import OutboxPublisher
from ragforge.services.reconciliation import QdrantReconciliationService

pytestmark = pytest.mark.integration

DIM = 16
TOPIC = "it.hardening.events"


def _pg_url() -> str:
    return (
        os.environ.get("RAGFORGE_TEST_DATABASE_URL")
        or os.environ.get("RAGFORGE_DATABASE_URL")
        or "postgresql+asyncpg://postgres:postgres@localhost:5433/ragforge"
    )


def _qdrant_url() -> str:
    return (
        os.environ.get("RAGFORGE_TEST_QDRANT_URL")
        or os.environ.get("RAGFORGE_QDRANT_URL")
        or "http://localhost:6333"
    )


class _Collector(BaseEventPublisher):
    def __init__(self) -> None:
        self.events: list[EventEnvelope] = []

    async def start(self) -> None:
        return None

    async def publish(self, topic: str, event: EventEnvelope) -> None:
        if topic == TOPIC:
            self.events.append(event)

    async def stop(self) -> None:
        return None


class _ListConsumer(BaseEventConsumer):
    def __init__(self) -> None:
        self.batches: list[list[ConsumedEvent]] = []
        self.committed: list[ConsumedEvent] = []
        self._offset = 0

    def feed(self, envs: Sequence[EventEnvelope]) -> None:
        batch = []
        for env in envs:
            batch.append(ConsumedEvent(envelope=env, topic=TOPIC, partition=0, offset=self._offset))
            self._offset += 1
        self.batches.append(batch)

    async def start(self) -> None:
        return None

    async def poll_batch(self, timeout_ms: int = 500, max_records: int = 32) -> list[ConsumedEvent]:
        return self.batches.pop(0) if self.batches else []

    async def commit(self, events: Sequence[ConsumedEvent]) -> None:
        self.committed.extend(events)

    async def consumer_lag(self) -> dict[str, int]:
        return {}

    async def stop(self) -> None:
        return None


class _Env:
    """Per-test harness: real PG session factory, real Qdrant collection, helpers."""

    def __init__(self, session_factory: Any, store: QdrantVectorStore, run_id: str) -> None:
        self.session_factory = session_factory
        self.store = store
        self.run_id = run_id
        self.embedder = DeterministicEmbeddingProvider(dimension=DIM)
        self.ingest = DistributedIngestionService(self.uow)

    def uow(self) -> PostgresUnitOfWork:
        return PostgresUnitOfWork(self.session_factory)

    def worker(
        self,
        consumer: _ListConsumer | None = None,
        *,
        uow_factory: Any = None,
        store: Any = None,
        **kwargs: Any,
    ) -> tuple[DistributedIndexingWorker, _ListConsumer]:
        cons = consumer or _ListConsumer()
        worker = DistributedIndexingWorker(
            uow_factory or self.uow,
            cons,
            self.embedder,
            store or self.store,
            retry_base_seconds=0.01,
            retry_max_seconds=0.02,
            **kwargs,
        )
        return worker, cons

    async def publish(self, tenant_id: UUID) -> list[EventEnvelope]:
        collector = _Collector()
        outbox = OutboxPublisher(self.uow, collector, topic=TOPIC, worker_id=f"pub-{uuid4()}")
        while await outbox.publish_once():
            pass
        return [e for e in collector.events if e.tenant_id == tenant_id]

    async def deliver(self, envs: Sequence[EventEnvelope], worker: Any = None) -> None:
        w, cons = worker or self.worker()
        cons.feed(envs)
        await w.process_once()
        assert len(cons.committed) >= len(envs)

    async def publish_and_deliver(self, tenant_id: UUID) -> list[EventEnvelope]:
        envs = await self.publish(tenant_id)
        if envs:
            await self.deliver(envs)
        return envs

    async def ingest_doc(
        self, tenant_id: UUID, collection_id: UUID, path: str, content: str, **kw: Any
    ) -> Any:
        return await self.ingest.ingest_text_document(
            tenant_id=tenant_id,
            collection_id=collection_id,
            canonical_source_path=path,
            content=content,
            auto_provision=True,
            tenant_slug=f"h-{self.run_id}-{str(tenant_id)[:8]}",
            collection_name=f"c-{self.run_id}",
            embedding_model=f"deterministic-{DIM}",
            vector_dimension=DIM,
            **kw,
        )

    async def points(self, tenant_id: UUID, collection_id: UUID) -> list[dict[str, Any]]:
        ids = await self.store.list_point_identities(
            tenant_id=tenant_id, collection_id=collection_id
        )
        return [payload for _, payload in ids]


@pytest.fixture
async def env() -> Any:
    db_url = _pg_url()
    engine = create_postgres_engine(database_url=db_url)
    try:
        if not await check_postgres_health(engine):
            pytest.skip(f"PostgreSQL unavailable at {db_url}")
    except Exception as exc:
        await engine.dispose()
        pytest.skip(f"PostgreSQL unavailable at {db_url}: {exc}")
    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    await asyncio.to_thread(command.upgrade, cfg, "head")

    client = AsyncQdrantClient(url=_qdrant_url(), check_compatibility=False, timeout=5.0)
    try:
        await client.get_collections()
    except Exception as exc:
        await client.close()
        await engine.dispose()
        pytest.skip(f"Qdrant unavailable: {exc}")

    run_id = uuid4().hex[:8]
    col_name = f"it_hardening_{run_id}"
    store = QdrantVectorStore(client=client, collection_name=col_name, dimension=DIM)
    await store.init_collection()
    harness = _Env(create_session_factory(engine), store, run_id)
    try:
        yield harness
    finally:
        # Leave nothing claimable behind for suites that count published events.
        collector = _Collector()
        drain = OutboxPublisher(harness.uow, collector, topic=TOPIC, worker_id="cleanup")
        while await drain.publish_once():
            pass
        await client.delete_collection(col_name)
        await store.close()
        await engine.dispose()


def _sha(text_value: str) -> str:
    return hashlib.sha256(text_value.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------
# 1. Generation consistency under concurrent activation
# --------------------------------------------------------------------------------------


class _PausingVersions:
    """Proxy pausing the FIRST version activation write until released."""

    def __init__(self, inner: Any, decided: asyncio.Event, release: asyncio.Event) -> None:
        self._inner = inner
        self._decided = decided
        self._release = release

    async def mark_status(self, *args: Any, **kwargs: Any) -> bool:
        if not self._decided.is_set():
            self._decided.set()
            await self._release.wait()
        return bool(await self._inner.mark_status(*args, **kwargs))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


@pytest.mark.asyncio
async def test_concurrent_activation_never_regresses_document_generation(env: _Env) -> None:
    """Zombie worker (older dg) decided to activate, then a newer dg races it.

    Without serialization the newer generation commits and purges older points, then the
    zombie commits and points the document at those purged vectors.
    """
    tid, cid = uuid4(), uuid4()
    await env.ingest_doc(tid, cid, "docs/race.md", "race generation one")
    await env.publish_and_deliver(tid)
    r2 = await env.ingest_doc(tid, cid, "docs/race.md", "race generation two")
    r3 = await env.ingest_doc(tid, cid, "docs/race.md", "race generation three")
    envs = {e.generation: e for e in await env.publish(tid)}
    assert set(envs) == {2, 3}

    decided, release = asyncio.Event(), asyncio.Event()

    class _PausingUoW(PostgresUnitOfWork):
        @property
        def versions(self) -> Any:
            return _PausingVersions(super().versions, decided, release)

    zombie = env.worker(uow_factory=lambda: _PausingUoW(env.session_factory))
    owner = env.worker()

    zombie_task = asyncio.create_task(env.deliver([envs[2]], zombie))
    await asyncio.wait_for(decided.wait(), timeout=10)
    owner_task = asyncio.create_task(env.deliver([envs[3]], owner))
    await asyncio.sleep(1.5)
    assert not owner_task.done(), "newer activation must wait for the in-flight one"
    release.set()
    await asyncio.wait_for(asyncio.gather(zombie_task, owner_task), timeout=20)

    async with env.uow() as uow:
        doc = await uow.documents.get_by_id(tid, cid, r3.document_id)
        v2 = await uow.versions.get_by_id(tid, r2.version_id)  # type: ignore[arg-type]
        v3 = await uow.versions.get_by_id(tid, r3.version_id)  # type: ignore[arg-type]
    assert doc is not None and doc.active_generation == 3
    assert doc.current_version_id == r3.version_id
    assert v3 is not None and v3.status == DocumentVersionStatus.ACTIVE
    assert v2 is not None and v2.status == DocumentVersionStatus.SUPERSEDED
    pts = await env.points(tid, cid)
    assert pts and {p["document_generation"] for p in pts} == {3}


# --------------------------------------------------------------------------------------
# 2. Collection migration: readiness gate and lost-update prevention
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_finalize_refuses_until_target_generation_is_indexed(env: _Env) -> None:
    tid, cid = uuid4(), uuid4()
    await env.ingest_doc(tid, cid, "docs/m.md", "migration readiness content")
    await env.publish_and_deliver(tid)
    await env.ingest.start_collection_migration(
        tenant_id=tid,
        collection_id=cid,
        target_embedding_provider="deterministic",
        target_embedding_model=f"deterministic-{DIM}",
        target_vector_dimension=DIM,
    )

    # Target-epoch vectors do not exist yet: promoting now would serve nothing.
    assert not await env.ingest.finalize_collection_migration(
        tenant_id=tid, collection_id=cid, expected_generation=1, target_generation=2
    )
    async with env.uow() as uow:
        col = await get_collection(uow.session, tenant_id=tid, collection_id=cid)
    assert col is not None and col.status == "migrating" and col.active_generation == 1
    assert {p["collection_generation"] for p in await env.points(tid, cid)} == {1}

    await env.publish_and_deliver(tid)
    assert await env.ingest.finalize_collection_migration(
        tenant_id=tid, collection_id=cid, expected_generation=1, target_generation=2
    )
    await env.publish_and_deliver(tid)  # stale-epoch cleanup
    pts = await env.points(tid, cid)
    assert pts and {p["collection_generation"] for p in pts} == {2}


@pytest.mark.asyncio
async def test_migration_carries_in_flight_updates_and_unactivated_documents(env: _Env) -> None:
    tid, cid = uuid4(), uuid4()
    a1 = await env.ingest_doc(tid, cid, "docs/a.md", "alpha original body")
    await env.publish_and_deliver(tid)
    # Update to A and first version of B are committed but NOT yet indexed.
    await env.ingest_doc(tid, cid, "docs/a.md", "alpha updated body")
    b1 = await env.ingest_doc(tid, cid, "docs/b.md", "beta first body")

    receipts = await env.ingest.start_collection_migration(
        tenant_id=tid,
        collection_id=cid,
        target_embedding_provider="deterministic",
        target_embedding_model=f"deterministic-{DIM}",
        target_vector_dimension=DIM,
    )
    assert {r.document_id for r in receipts} == {a1.document_id, b1.document_id}

    await env.publish_and_deliver(tid)
    assert await env.ingest.finalize_collection_migration(
        tenant_id=tid, collection_id=cid, expected_generation=1, target_generation=2
    )
    await env.publish_and_deliver(tid)

    async with env.uow() as uow:
        doc_a = await uow.documents.get_by_id(tid, cid, a1.document_id)
        doc_b = await uow.documents.get_by_id(tid, cid, b1.document_id)
        assert doc_a is not None and doc_b is not None
        ver_a = await uow.versions.get_by_id(tid, doc_a.current_version_id)  # type: ignore[arg-type]
        ver_b = await uow.versions.get_by_id(tid, doc_b.current_version_id)  # type: ignore[arg-type]
    assert ver_a is not None and ver_a.collection_generation == 2
    assert ver_a.content_hash == _sha("alpha updated body")
    assert ver_b is not None and ver_b.collection_generation == 2
    contents = {p["content"] for p in await env.points(tid, cid)}
    assert "alpha updated body" in contents and "beta first body" in contents
    assert "alpha original body" not in contents


# --------------------------------------------------------------------------------------
# 3. Outbox: a publisher crash on the final attempt is surfaced, not stranded
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_outbox_final_attempt_crash_is_dead_lettered_and_replayable(env: _Env) -> None:
    tid, cid = uuid4(), uuid4()
    receipt = await env.ingest_doc(tid, cid, "docs/crash.md", "publisher crash content")
    async with env.uow() as uow:
        await uow.session.execute(
            text(
                "UPDATE outbox_events SET status='processing', attempts=max_attempts, "
                "locked_by='crashed-publisher', locked_until=now() - interval '1 minute' "
                "WHERE event_id = :eid"
            ),
            {"eid": receipt.event_id},
        )
        await uow.commit()

    assert await env.publish(tid) == []
    async with env.uow() as uow:
        rec = await uow.outbox.get_by_id(tid, receipt.event_id)  # type: ignore[arg-type]
    assert rec is not None and rec.status == OutboxEventStatus.DEAD_LETTER
    assert rec.last_error

    assert await env.ingest.replay_dead_letter(tid, receipt.event_id)  # type: ignore[arg-type]
    replayed = await env.publish(tid)
    assert [e.event_id for e in replayed] == [receipt.event_id]


# --------------------------------------------------------------------------------------
# 4. Worker terminal failure is durably dead-lettered in PostgreSQL and replayable
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_worker_terminal_failure_dead_letters_outbox_row_and_replays(env: _Env) -> None:
    tid, cid = uuid4(), uuid4()
    receipt = await env.ingest_doc(tid, cid, "docs/dlq.md", "dead letter replay content")
    envs = await env.publish(tid)

    failing, cons = env.worker(max_retries=2)  # no Kafka DLQ publisher configured
    with patch.object(
        env.store, "upsert_version_points", side_effect=VectorStoreError("qdrant outage")
    ):
        cons.feed(envs)
        assert await failing.process_once() == 1
    assert [c.envelope.event_id for c in cons.committed] == [receipt.event_id]

    async with env.uow() as uow:
        rec = await uow.outbox.get_by_id(tid, receipt.event_id)  # type: ignore[arg-type]
        job = await uow.jobs.get_by_id(tid, receipt.job_id)  # type: ignore[arg-type]
    assert rec is not None and rec.status == OutboxEventStatus.DEAD_LETTER
    assert "qdrant outage" in (rec.last_error or "")
    assert job is not None and job.status == IndexingJobStatus.FAILED

    assert await env.ingest.replay_dead_letter(tid, receipt.event_id)  # type: ignore[arg-type]
    await env.publish_and_deliver(tid)
    async with env.uow() as uow:
        doc = await uow.documents.get_by_id(tid, cid, receipt.document_id)
    assert doc is not None and doc.active_generation == receipt.document_generation
    assert [p["content"] for p in await env.points(tid, cid)] == ["dead letter replay content"]


# --------------------------------------------------------------------------------------
# 5. Delete -> re-ingest -> delete cycles
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_repeated_delete_after_reingest_is_safe_and_purges_all_points(env: _Env) -> None:
    tid, cid = uuid4(), uuid4()
    first = await env.ingest_doc(tid, cid, "docs/del.md", "delete cycle original")
    await env.publish_and_deliver(tid)

    d1 = await env.ingest.delete_document(
        tenant_id=tid, collection_id=cid, document_id=first.document_id
    )
    await env.ingest_doc(tid, cid, "docs/del.md", "delete cycle revived")
    d2 = await env.ingest.delete_document(
        tenant_id=tid, collection_id=cid, document_id=first.document_id
    )
    assert d2.event_id is not None and d2.event_id != d1.event_id
    assert d2.document_generation == 2  # covers the staged, never-activated revival
    d3 = await env.ingest.delete_document(
        tenant_id=tid, collection_id=cid, document_id=first.document_id
    )
    assert d3.status == "deleted" and d3.event_id is None

    await env.publish_and_deliver(tid)
    assert await env.points(tid, cid) == []


# --------------------------------------------------------------------------------------
# 6. Reconciliation never deletes vectors of documents that appear mid-scan
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reconciliation_repair_preserves_documents_activated_during_scan(
    env: _Env,
) -> None:
    tid, cid = uuid4(), uuid4()
    await env.ingest_doc(tid, cid, "docs/r1.md", "reconcile existing doc")
    await env.publish_and_deliver(tid)

    original_scroll = env.store.list_point_identities
    activated: list[UUID] = []

    async def _scroll_while_worker_runs(**kwargs: Any) -> Any:
        if not activated:
            r = await env.ingest_doc(tid, cid, "docs/r2.md", "reconcile concurrent doc")
            await env.publish_and_deliver(tid)
            activated.append(r.document_id)
        return await original_scroll(**kwargs)

    recon = QdrantReconciliationService(env.uow, env.store, embedding_provider=env.embedder)
    with patch.object(env.store, "list_point_identities", side_effect=_scroll_while_worker_runs):
        report = await recon.reconcile_collection(tid, cid, repair=True)

    assert report.orphaned_point_ids == [] and report.repaired_deleted == 0
    contents = {p["content"] for p in await env.points(tid, cid)}
    assert contents == {"reconcile existing doc", "reconcile concurrent doc"}


# --------------------------------------------------------------------------------------
# 7. Multi-tenant isolation at the service/repository layer
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cross_tenant_access_is_isolated(env: _Env) -> None:
    tenant_a, tenant_b, col_a = uuid4(), uuid4(), uuid4()
    rec = await env.ingest_doc(tenant_a, col_a, "docs/secret.md", "tenant a secret")

    # Tenant B cannot hijack tenant A's collection id via auto-provisioning.
    with pytest.raises(TenantScopeError):
        await env.ingest_doc(tenant_b, col_a, "docs/x.md", "tenant b payload")

    assert await env.ingest.get_job_status(tenant_b, rec.job_id) is None  # type: ignore[arg-type]
    with pytest.raises(DocumentNotFoundError):
        await env.ingest.delete_document(
            tenant_id=tenant_b, collection_id=col_a, document_id=rec.document_id
        )

    async with env.uow() as uow:
        await uow.session.execute(
            text("UPDATE outbox_events SET status='dead_letter' WHERE event_id = :eid"),
            {"eid": rec.event_id},
        )
        await uow.commit()
    assert not await env.ingest.replay_dead_letter(tenant_b, rec.event_id)  # type: ignore[arg-type]
    async with env.uow() as uow:
        still = await uow.outbox.get_by_id(tenant_a, rec.event_id)  # type: ignore[arg-type]
        doc = await uow.documents.get_by_id(tenant_a, col_a, rec.document_id)
    assert still is not None and still.status == OutboxEventStatus.DEAD_LETTER
    assert doc is not None and doc.deleted_at is None
    assert await env.ingest.replay_dead_letter(tenant_a, rec.event_id)  # type: ignore[arg-type]
