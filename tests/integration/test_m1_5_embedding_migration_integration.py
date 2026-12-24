"""Live PostgreSQL + Qdrant tests for M1.5 versioned embedding spaces and migrations.

Every test uses real PostgreSQL transactions/locks and real Qdrant indexes. Spaces get
per-run index names so runs never share vectors. Events flow through the real
``OutboxPublisher`` into real ``DistributedIndexingWorker`` instances (Kafka transport is
covered by the M1.2 live suite), as in the M1.2 hardening harness.

The source space is 16-dimensional and the target 24-dimensional, so any vector routed
to the wrong index is rejected by Qdrant itself, not only by our own checks.
"""

import asyncio
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.parse import urlsplit, urlunsplit
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from qdrant_client import AsyncQdrantClient, models
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from ragforge.adapters.embedding_space_registry import QdrantEmbeddingSpaceRegistry
from ragforge.adapters.embeddings import DeterministicEmbeddingProvider
from ragforge.adapters.embeddings.factory import register_embedding_provider
from ragforge.adapters.fusion import ReciprocalRankFusion
from ragforge.adapters.postgres import PostgresTenantChunkAuthority, get_collection
from ragforge.adapters.vector_stores.qdrant import QdrantVectorStore
from ragforge.domain.enums import (
    EmbeddingDistance,
    EmbeddingMigrationStatus,
    EmbeddingSpaceStatus,
    SearchStrategy,
)
from ragforge.domain.exceptions import (
    EmbeddingMigrationConflictError,
    EmbeddingMigrationNotReadyError,
    EmbeddingMigrationStateError,
    EmbeddingSpaceCompatibilityError,
    EmbeddingSpaceStateError,
    TenantScopeError,
    VectorStoreError,
)
from ragforge.domain.models import (
    CollectionRecord,
    EmbeddingMigrationRecord,
    EmbeddingSpaceRecord,
    EmbeddingSpaceSpec,
    EventEnvelope,
    TenantContext,
)
from ragforge.ports.embeddings import BaseEmbeddingProvider
from ragforge.services.distributed_ingestion import (
    DistributedIngestionService,
    EmbeddingSpaceProvisioning,
)
from ragforge.services.embedding_migration import EmbeddingMigrationService
from ragforge.services.indexing_worker import DistributedIndexingWorker
from ragforge.services.outbox_publisher import OutboxPublisher
from ragforge.services.reconciliation import QdrantReconciliationService
from ragforge.services.retrieval import RetrievalService
from tests.integration import test_m1_2_hardening_integration as harness
from tests.integration.test_m1_2_hardening_integration import (
    TOPIC,
    _Collector,
    _Env,
    _ListConsumer,
    _pg_url,
    _qdrant_url,
)

# Real PostgreSQL (migrated to head) + Qdrant availability checks.
env = harness.env

pytestmark = pytest.mark.integration

SRC_DIM = 16
TGT_DIM = 24
STRATEGIES = (SearchStrategy.DENSE, SearchStrategy.SPARSE, SearchStrategy.HYBRID)
REPO_ROOT = Path(__file__).resolve().parents[2]


class _FailingProvider(BaseEmbeddingProvider):
    def __init__(self, dimension: int) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        raise VectorStoreError("embedding provider unavailable")

    async def embed_query(self, query: str) -> list[float]:
        raise VectorStoreError("embedding provider unavailable")


class _M:
    """Migration harness on top of the M1.2 PostgreSQL/Qdrant environment."""

    def __init__(self, base: _Env, client: AsyncQdrantClient) -> None:
        self.base = base
        self.client = client
        self.run = uuid4().hex[:8]
        self.registry = QdrantEmbeddingSpaceRegistry(client)
        self.svc = EmbeddingMigrationService(base.uow, self.registry)
        self.indexes: list[str] = []
        self.src: EmbeddingSpaceRecord
        self.tgt: EmbeddingSpaceRecord
        self.ingest: DistributedIngestionService

    async def setup(self) -> None:
        self.src = await self.space(SRC_DIM, "src")
        self.tgt = await self.space(TGT_DIM, "tgt")
        self.ingest = DistributedIngestionService(
            self.base.uow,
            provisioning_space=EmbeddingSpaceProvisioning(
                spec=self.src.spec, qdrant_collection=self.src.qdrant_collection, name=self.src.name
            ),
        )

    async def space(
        self,
        dim: int,
        label: str,
        distance: EmbeddingDistance = EmbeddingDistance.COSINE,
    ) -> EmbeddingSpaceRecord:
        index = f"it_m15_{label}_{self.run}"
        self.indexes.append(index)
        return await self.svc.register_space(
            EmbeddingSpaceSpec(
                provider="deterministic",
                model=f"deterministic-v{DeterministicEmbeddingProvider.PROVIDER_VERSION}",
                dimension=dim,
                distance=distance,
            ),
            name=f"it-m15-{label}-{self.run}",
            qdrant_collection=index,
        )

    async def store(self, space: EmbeddingSpaceRecord) -> QdrantVectorStore:
        return (await self.registry.runtime(space)).store

    def worker(
        self, registry: Any = None, **kwargs: Any
    ) -> tuple[DistributedIndexingWorker, _ListConsumer]:
        return self.base.worker(space_registry=registry or self.registry, **kwargs)

    async def ingest_doc(self, tenant: UUID, col: UUID, path: str, content: str) -> Any:
        return await self.ingest.ingest_text_document(
            tenant_id=tenant,
            collection_id=col,
            canonical_source_path=path,
            content=content,
            auto_provision=True,
            tenant_slug=f"m15-{self.run}-{str(tenant)[:8]}",
            collection_name=f"c-{self.run}-{str(col)[:8]}",
            embedding_model=self.src.spec.model,
            vector_dimension=SRC_DIM,
        )

    async def publish(self, tenant: UUID) -> list[EventEnvelope]:
        return await self.base.publish(tenant)

    async def pump(self, tenant: UUID, *, registry: Any = None, rounds: int = 8) -> int:
        """Publish and deliver until the tenant's outbox is drained."""
        delivered = 0
        for _ in range(rounds):
            envs = await self.publish(tenant)
            if not envs:
                return delivered
            await self.base.deliver(envs, self.worker(registry))
            delivered += len(envs)
        return delivered

    async def pump_tenants(self, *tenants: UUID, rounds: int = 8) -> None:
        """Like ``pump`` for several tenants at once.

        The harness publisher drains the WHOLE outbox and returns one tenant's events, so
        pumping tenants one after the other would publish (and drop) the others' events.
        """
        wanted = set(tenants)
        for _ in range(rounds):
            collector = _Collector()
            outbox = OutboxPublisher(
                self.base.uow, collector, topic=TOPIC, worker_id=f"pub-{uuid4()}"
            )
            while await outbox.publish_once():
                pass
            envs = [e for e in collector.events if e.tenant_id in wanted]
            if not envs:
                return
            await self.base.deliver(envs, self.worker())

    async def collection(self, tenant: UUID, col: UUID) -> CollectionRecord:
        async with self.base.uow() as uow:
            record = await get_collection(uow.session, tenant_id=tenant, collection_id=col)
            await uow.commit()
        assert record is not None
        return record

    async def count(self, space: EmbeddingSpaceRecord, tenant: UUID, col: UUID, cg: int) -> int:
        return await (await self.store(space)).count_points(
            tenant_id=tenant, collection_id=col, collection_generation=cg
        )

    async def doc_ids_in(
        self, space: EmbeddingSpaceRecord, tenant: UUID, col: UUID, cg: int
    ) -> set[str]:
        points = await (await self.store(space)).list_point_identities(
            tenant_id=tenant, collection_id=col
        )
        return {str(p["document_id"]) for _, p in points if int(p["collection_generation"]) == cg}

    def retrieval(self, registry: Any = None) -> RetrievalService:
        return RetrievalService(
            embedding_provider=self.base.embedder,
            vector_store=self.base.store,
            fusion=ReciprocalRankFusion(),
            chunk_authority=PostgresTenantChunkAuthority(self.base.uow),
            space_registry=registry or self.registry,
        )

    async def search(
        self, tenant: UUID, col: UUID, query: str, strategy: SearchStrategy, top_k: int = 50
    ) -> list[Any]:
        return await self.retrieval().retrieve(
            query,
            top_k=top_k,
            search_strategy=strategy,
            tenant=TenantContext(tenant_id=tenant, collection_id=col),
        )

    async def seed(self, tenant: UUID, col: UUID, n: int = 3) -> list[Any]:
        receipts = [
            await self.ingest_doc(
                tenant, col, f"d/doc{i}.md", f"orbital lattice item{i} {self.run}"
            )
            for i in range(n)
        ]
        await self.pump(tenant)
        return receipts

    async def start(self, tenant: UUID, col: UUID, target: Any = None) -> Any:
        return await self.svc.start(
            tenant_id=tenant,
            collection_id=col,
            target_space_ref=(target or self.tgt).name,
            requested_by="it",
        )


@pytest.fixture
async def m(env: _Env) -> Any:
    client = AsyncQdrantClient(url=_qdrant_url(), check_compatibility=False, timeout=10.0)
    h = _M(env, client)
    await h.setup()
    try:
        yield h
    finally:
        drain = OutboxPublisher(env.uow, _Collector(), topic=TOPIC, worker_id="m15-cleanup")
        while await drain.publish_once():
            pass
        for index in h.indexes:
            if await client.collection_exists(index):
                await client.delete_collection(index)
        await client.close()


async def _docs_found(m: _M, tenant: UUID, col: UUID, query: str) -> dict[SearchStrategy, set]:
    return {
        s: {str(r.chunk.document_id) for r in await m.search(tenant, col, query, s)}
        for s in STRATEGIES
    }


# --------------------------------------------------------------------------------------
# Full lifecycle
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_full_migration_serves_continuously_and_retires_cleanly(m: _M) -> None:
    tenant, col = uuid4(), uuid4()
    receipts = await m.seed(tenant, col, n=4)
    doc_ids = {str(r.document_id) for r in receipts}
    record = await m.collection(tenant, col)
    assert record.embedding_space_id == m.src.id
    assert await m.doc_ids_in(m.src, tenant, col, 1) == doc_ids

    before = await _docs_found(m, tenant, col, "orbital lattice")
    assert all(found == doc_ids for found in before.values())

    migration = await m.start(tenant, col)
    assert migration.target_generation == 2
    assert migration.status == EmbeddingMigrationStatus.RUNNING

    # Building: still served from the source space; the target is not yet complete.
    assert (await _docs_found(m, tenant, col, "orbital lattice")) == before
    with pytest.raises(EmbeddingMigrationNotReadyError):
        await m.svc.activate(migration.id)
    progress = await m.svc.progress(migration.id)
    assert progress["pending_documents"] == 4 and progress["live_documents"] == 4

    await m.pump(tenant)
    verification = await m.svc.verify(migration.id)
    assert verification.complete, verification.summary()
    assert await m.doc_ids_in(m.tgt, tenant, col, 2) == doc_ids
    assert (await m.svc.progress(migration.id))["percent_ready"] == 100.0

    activated = await m.svc.activate(migration.id)
    assert activated.status == EmbeddingMigrationStatus.ACTIVATED
    record = await m.collection(tenant, col)
    assert (record.active_generation, record.embedding_space_id) == (2, m.tgt.id)
    assert record.vector_dimension == TGT_DIM
    # Served from the 24-d index now; the 16-d source is retained for rollback.
    assert (await _docs_found(m, tenant, col, "orbital lattice")) == before
    assert await m.count(m.src, tenant, col, 1) == verification.expected_points

    with pytest.raises(EmbeddingSpaceStateError):
        await m.svc.retire_space(m.src.name)  # still referenced by the open migration

    completed = await m.svc.retire(migration.id)
    assert completed.status == EmbeddingMigrationStatus.COMPLETED
    assert completed.cleanup_completed_at is not None
    assert await m.count(m.src, tenant, col, 1) == 0
    assert await m.count(m.tgt, tenant, col, 2) == verification.expected_points
    assert (await m.collection(tenant, col)).status == "active"
    assert (await _docs_found(m, tenant, col, "orbital lattice")) == before

    # Idempotent / resumable.
    assert (await m.svc.retire(migration.id)).cleanup_completed_at == completed.cleanup_completed_at

    # Nothing references the source any more: it can be retired and its index dropped.
    retired = await m.svc.retire_space(m.src.name)
    assert retired.status == EmbeddingSpaceStatus.RETIRED
    assert not await m.client.collection_exists(m.src.qdrant_collection)
    with pytest.raises(EmbeddingSpaceStateError):
        await m.registry.runtime(retired)
    with pytest.raises(EmbeddingSpaceStateError):
        await m.start(tenant, col, target=retired)


@pytest.mark.asyncio
async def test_migration_handles_concurrent_ingest_update_delete_and_lossless_rollback(
    m: _M,
) -> None:
    tenant, col = uuid4(), uuid4()
    receipts = await m.seed(tenant, col, n=3)
    keep, update, gone = (str(r.document_id) for r in receipts)
    migration = await m.start(tenant, col)

    # Changes while the target is being built are dual-written to both generations.
    added = await m.ingest_doc(tenant, col, "d/new.md", f"orbital lattice fresh {m.run}")
    await m.ingest_doc(tenant, col, "d/doc1.md", f"orbital lattice rewritten {m.run}")
    await m.ingest.delete_document(
        tenant_id=tenant, collection_id=col, document_id=receipts[2].document_id
    )
    await m.pump(tenant)

    expected = {keep, update, str(added.document_id)}
    assert await m.doc_ids_in(m.tgt, tenant, col, 2) == expected
    assert await m.doc_ids_in(m.src, tenant, col, 1) == expected
    assert (await m.svc.verify(migration.id)).complete

    await m.svc.activate(migration.id)
    found = await _docs_found(m, tenant, col, "orbital lattice")
    assert all(ids == expected for ids in found.values())
    assert gone not in found[SearchStrategy.DENSE]

    # After activation, the retained source keeps receiving writes...
    late = await m.ingest_doc(tenant, col, "d/late.md", f"orbital lattice late {m.run}")
    await m.pump(tenant)
    expected.add(str(late.document_id))
    assert await m.doc_ids_in(m.src, tenant, col, 1) == expected
    assert await m.doc_ids_in(m.tgt, tenant, col, 2) == expected

    # ... so rolling back loses nothing written in the meantime.
    rolled = await m.svc.rollback(migration.id)
    assert rolled.status == EmbeddingMigrationStatus.ROLLED_BACK
    record = await m.collection(tenant, col)
    assert (record.active_generation, record.embedding_space_id, record.status) == (
        1,
        m.src.id,
        "active",
    )
    found = await _docs_found(m, tenant, col, "orbital lattice")
    assert all(ids == expected for ids in found.values())

    # Retiring an aborted migration deletes only the abandoned target generation.
    aborted = await m.svc.retire(migration.id)
    assert aborted.status == EmbeddingMigrationStatus.ABORTED
    assert await m.count(m.tgt, tenant, col, 2) == 0
    assert await m.doc_ids_in(m.src, tenant, col, 1) == expected

    # Writes after the rollback go only to the serving source.
    after = await m.ingest_doc(tenant, col, "d/after.md", f"orbital lattice after {m.run}")
    await m.pump(tenant)
    assert str(after.document_id) in await m.doc_ids_in(m.src, tenant, col, 1)
    assert await m.count(m.tgt, tenant, col, 2) == 0

    # A new migration after an aborted one gets a fresh generation (never reused).
    again = await m.start(tenant, col)
    assert again.target_generation == 3


@pytest.mark.asyncio
async def test_rollback_while_running_cancels_without_touching_serving(m: _M) -> None:
    tenant, col = uuid4(), uuid4()
    receipts = await m.seed(tenant, col, n=2)
    migration = await m.start(tenant, col)
    late_events = await m.publish(tenant)  # published, not yet consumed
    assert late_events
    rolled = await m.svc.rollback(migration.id)
    assert rolled.status == EmbeddingMigrationStatus.ROLLED_BACK
    assert rolled.activated_at is None
    record = await m.collection(tenant, col)
    assert (record.active_generation, record.status) == (1, "active")
    assert "migration" not in record.metadata
    with pytest.raises(EmbeddingMigrationStateError):
        await m.svc.activate(migration.id)
    with pytest.raises(EmbeddingMigrationStateError):
        await m.svc.rollback(migration.id)  # already rolled back
    # Build events delivered after the cancellation (and again, as duplicates) are
    # skipped: their versions were superseded, so the abandoned generation gets no points.
    await m.base.deliver(late_events, m.worker())
    await m.base.deliver(late_events, m.worker())
    assert await m.count(m.tgt, tenant, col, 2) == 0
    await m.svc.retire(migration.id)
    assert await m.count(m.tgt, tenant, col, 2) == 0
    found = await _docs_found(m, tenant, col, "orbital lattice")
    assert all(ids == {str(r.document_id) for r in receipts} for ids in found.values())


# --------------------------------------------------------------------------------------
# Failure handling: missing points, crashes, duplicates, provider failures
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_missing_target_points_block_activation_until_retry_repairs(m: _M) -> None:
    tenant, col = uuid4(), uuid4()
    await m.seed(tenant, col, n=3)
    migration = await m.start(tenant, col)
    await m.pump(tenant)
    assert (await m.svc.verify(migration.id)).complete

    # Lose one target point (partial write / external deletion).
    points = await (await m.store(m.tgt)).list_point_identities(tenant_id=tenant, collection_id=col)
    victim = points[0][0]
    await m.client.delete(
        m.tgt.qdrant_collection,
        points_selector=models.PointIdsList(points=[str(victim)]),
        wait=True,
    )
    verification = await m.svc.verify(migration.id)
    assert not verification.complete and verification.missing_points == 1
    with pytest.raises(EmbeddingMigrationNotReadyError):
        await m.svc.activate(migration.id)
    assert (await m.collection(tenant, col)).active_generation == 1

    outcome = await m.svc.retry(migration.id)
    assert outcome["requeued"] == 1
    # A second retry while the first is still queued does not double-enqueue.
    assert (await m.svc.retry(migration.id))["in_flight"] == 1
    await m.pump(tenant)
    assert (await m.svc.verify(migration.id)).complete
    assert (await m.svc.activate(migration.id)).status == EmbeddingMigrationStatus.ACTIVATED


async def _crashing_registry(m: _M) -> QdrantEmbeddingSpaceRegistry:
    """Separate registry whose target index crashes the worker after a partial write."""
    registry = QdrantEmbeddingSpaceRegistry(m.client)
    store = (await registry.runtime(m.tgt)).store
    real_upsert = store.upsert_version_points

    async def partial_then_crash(chunks: Any, vectors: Any) -> list[UUID]:
        half = max(1, len(chunks) // 2)
        await real_upsert(chunks[:half], vectors[:half])
        raise asyncio.CancelledError("worker killed mid-upsert")

    store.upsert_version_points = partial_then_crash  # type: ignore[method-assign]
    return registry


@pytest.mark.asyncio
async def test_worker_crash_mid_upsert_then_redelivery_and_duplicates_converge(m: _M) -> None:
    tenant, col = uuid4(), uuid4()
    await m.seed(tenant, col, n=2)
    migration = await m.start(tenant, col)
    envs = await m.publish(tenant)
    assert envs

    crashing, consumer = m.worker(registry=await _crashing_registry(m))
    consumer.feed(envs)
    with pytest.raises(asyncio.CancelledError):
        await crashing.process_once()
    assert consumer.committed == []  # nothing acknowledged: the broker redelivers
    assert not (await m.svc.verify(migration.id)).complete

    # Redelivery to a healthy worker, then the same batch again (duplicate delivery).
    await m.base.deliver(envs, m.worker())
    first = await m.svc.verify(migration.id)
    assert first.complete
    await m.base.deliver(envs, m.worker())
    second = await m.svc.verify(migration.id)
    assert second.complete and second.expected_points == first.expected_points
    assert await m.count(m.tgt, tenant, col, 2) == first.expected_points
    await m.svc.activate(migration.id)


@pytest.mark.asyncio
async def test_provider_failure_dead_letters_then_retry_completes(m: _M) -> None:
    tenant, col = uuid4(), uuid4()
    await m.seed(tenant, col, n=2)
    migration = await m.start(tenant, col)

    broken = QdrantEmbeddingSpaceRegistry(
        m.client,
        provider_factory=lambda spec: (
            _FailingProvider(spec.dimension)
            if spec.dimension == TGT_DIM
            else DeterministicEmbeddingProvider(dimension=spec.dimension)
        ),
    )
    envs = await m.publish(tenant)
    worker, consumer = m.worker(registry=broken, max_retries=1)
    consumer.feed(envs)
    await worker.process_once()
    assert len(consumer.committed) == len(envs)  # dead-lettered, not stuck

    progress = await m.svc.progress(migration.id)
    assert progress["dead_lettered_events"] == len(envs)
    assert progress["pending_documents"] == 2
    with pytest.raises(EmbeddingMigrationNotReadyError):
        await m.svc.activate(migration.id)
    assert (await m.collection(tenant, col)).active_generation == 1

    outcome = await m.svc.retry(migration.id)
    assert outcome["replayed"] == len(envs)
    await m.pump(tenant)
    assert (await m.svc.progress(migration.id))["dead_lettered_events"] == 0
    assert (await m.svc.activate(migration.id)).status == EmbeddingMigrationStatus.ACTIVATED


# --------------------------------------------------------------------------------------
# Concurrency, compatibility, tenant isolation, reconciliation
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_starts_admit_exactly_one_migration(m: _M) -> None:
    tenant, col = uuid4(), uuid4()
    await m.seed(tenant, col, n=2)
    other = await m.space(32, "alt")
    results = await asyncio.gather(
        m.start(tenant, col), m.start(tenant, col, target=other), return_exceptions=True
    )
    started = [r for r in results if not isinstance(r, BaseException)]
    failed = [r for r in results if isinstance(r, BaseException)]
    assert len(started) == 1 and len(failed) == 1
    assert isinstance(failed[0], EmbeddingMigrationConflictError | EmbeddingMigrationStateError)
    open_ = [x for x in await m.svc.list_migrations(collection_id=col) if x.is_open]
    assert [x.id for x in open_] == [started[0].id]


@pytest.mark.asyncio
async def test_retire_space_cannot_miss_a_concurrently_starting_migration(m: _M) -> None:
    """Regression: retire_space counted references before taking any row lock.

    An in-flight ``start`` (simulated: FOR SHARE on the target space row, migration row
    inserted, not yet committed) must block the retirement, which then sees the migration.
    """
    tenant, col = uuid4(), uuid4()
    await m.seed(tenant, col, n=1)
    async with m.base.uow() as uow:
        locked = await uow.embedding_spaces.get(m.tgt.id, lock="share")
        assert locked is not None and locked.status == EmbeddingSpaceStatus.ACTIVE
        retire = asyncio.create_task(m.svc.retire_space(m.tgt.name))
        await asyncio.sleep(1.0)
        assert not retire.done(), "retire_space did not wait for the in-flight start"
        now = datetime.now(UTC)
        await uow.embedding_migrations.insert(
            EmbeddingMigrationRecord(
                id=uuid4(),
                tenant_id=tenant,
                collection_id=col,
                source_space_id=m.src.id,
                target_space_id=m.tgt.id,
                source_generation=1,
                target_generation=2,
                status=EmbeddingMigrationStatus.RUNNING,
                requested_by="it",
                created_at=now,
                updated_at=now,
            )
        )
        await uow.commit()
    with pytest.raises(EmbeddingSpaceStateError, match="still in use"):
        await retire
    assert (await m.svc.get_space(m.tgt.id)).status == EmbeddingSpaceStatus.ACTIVE
    assert await m.client.collection_exists(m.tgt.qdrant_collection)


@pytest.mark.asyncio
async def test_incompatible_spaces_and_indexes_are_refused(m: _M) -> None:
    # Same index name as an existing space but another geometry: never mixed.
    with pytest.raises(EmbeddingSpaceCompatibilityError):
        await m.svc.register_space(
            EmbeddingSpaceSpec(
                provider="deterministic", model=m.src.spec.model, dimension=SRC_DIM + 1
            ),
            name=f"it-m15-clash-{m.run}",
            qdrant_collection=m.src.qdrant_collection,
        )
    with pytest.raises(EmbeddingSpaceCompatibilityError):
        await m.svc.register_space(
            EmbeddingSpaceSpec(
                provider="deterministic",
                model=m.src.spec.model,
                dimension=SRC_DIM,
                distance=EmbeddingDistance.DOT,
            ),
            name=f"it-m15-clash2-{m.run}",
            qdrant_collection=m.src.qdrant_collection,
        )
    assert {s.name for s in await m.svc.list_spaces()} >= {m.src.name, m.tgt.name}
    assert f"it-m15-clash-{m.run}" not in {s.name for s in await m.svc.list_spaces()}

    tenant, col = uuid4(), uuid4()
    await m.seed(tenant, col, n=1)
    with pytest.raises(EmbeddingMigrationStateError):
        await m.start(tenant, col, target=m.src)  # already served by it

    # Ingestion configured with a spec that does not match the registered space refuses.
    mismatched = DistributedIngestionService(
        m.base.uow,
        provisioning_space=EmbeddingSpaceProvisioning(
            spec=EmbeddingSpaceSpec(provider="deterministic", model="other", dimension=SRC_DIM),
            qdrant_collection=m.src.qdrant_collection,
            name=m.src.name,
        ),
    )
    with pytest.raises(EmbeddingSpaceCompatibilityError):
        await mismatched.ingest_text_document(
            tenant_id=uuid4(),
            collection_id=uuid4(),
            canonical_source_path="x.md",
            content="x",
            auto_provision=True,
            tenant_slug=f"m15-mis-{m.run}",
            collection_name="mis",
            vector_dimension=SRC_DIM,
        )


@pytest.mark.asyncio
async def test_tenants_sharing_space_indexes_stay_isolated_through_migration(m: _M) -> None:
    ta, tb, col_a, col_b = uuid4(), uuid4(), uuid4(), uuid4()
    docs_a = {str(r.document_id) for r in await m.seed(ta, col_a, n=2)}
    docs_b = {str(r.document_id) for r in await m.seed(tb, col_b, n=3)}
    mig_a = await m.start(ta, col_a)
    mig_b = await m.start(tb, col_b)
    await m.pump_tenants(ta, tb)
    assert (await m.svc.verify(mig_a.id)).complete
    assert (await m.svc.verify(mig_b.id)).complete
    assert await m.doc_ids_in(m.tgt, tb, col_b, mig_b.target_generation) == docs_b
    await m.svc.activate(mig_a.id)

    # Tenant A served from the target index, tenant B still from the source index:
    # each only ever sees its own documents.
    for strategy in STRATEGIES:
        a = {str(r.chunk.document_id) for r in await m.search(ta, col_a, "orbital", strategy)}
        b = {str(r.chunk.document_id) for r in await m.search(tb, col_b, "orbital", strategy)}
        assert a == docs_a and b == docs_b
        with pytest.raises(TenantScopeError):
            await m.retrieval().retrieve(
                "orbital",
                search_strategy=strategy,
                tenant=TenantContext(tenant_id=ta, collection_id=col_b),
            )

    # Retiring A's migration deletes only A's source generation, never B's points.
    await m.svc.retire(mig_a.id)
    assert await m.count(m.src, ta, col_a, 1) == 0
    assert await m.doc_ids_in(m.src, tb, col_b, 1) == docs_b
    assert await m.doc_ids_in(m.tgt, tb, col_b, mig_b.target_generation) == docs_b

    # B rolls back: only B's target generation is removed from the shared target index.
    await m.svc.rollback(mig_b.id)
    await m.svc.retire(mig_b.id)
    assert await m.count(m.tgt, tb, col_b, mig_b.target_generation) == 0
    assert await m.doc_ids_in(m.tgt, ta, col_a, 2) == docs_a


@pytest.mark.asyncio
async def test_reconciliation_repairs_serving_space_and_spares_retained_generation(m: _M) -> None:
    tenant, col = uuid4(), uuid4()
    await m.seed(tenant, col, n=3)
    migration = await m.start(tenant, col)
    await m.pump(tenant)
    await m.svc.activate(migration.id)
    retained = await m.count(m.src, tenant, col, 1)
    assert retained > 0

    target_store = await m.store(m.tgt)
    points = await target_store.list_point_identities(tenant_id=tenant, collection_id=col)
    await m.client.delete(
        m.tgt.qdrant_collection,
        points_selector=models.PointIdsList(points=[str(points[0][0])]),
        wait=True,
    )
    reconciler = QdrantReconciliationService(
        m.base.uow,
        m.base.store,
        embedding_provider=m.base.embedder,
        space_registry=m.registry,
    )
    report = await reconciler.reconcile_collection(tenant, col, repair=True)
    assert report.active_collection_generation == 2
    assert len(report.missing_point_ids) == 1 and report.repaired_missing == 1
    assert report.orphaned_point_ids == [] and report.stale_point_ids == []
    assert (await m.svc.verify(migration.id)).complete  # verifies the retained source
    assert await m.count(m.src, tenant, col, 1) == retained
    assert len(
        await target_store.list_point_identities(tenant_id=tenant, collection_id=col)
    ) == len(points)


# --------------------------------------------------------------------------------------
# Adoption of pre-M1.5 collections and the Alembic migration
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_legacy_collection_is_adopted_only_when_its_vectors_are_verified(m: _M) -> None:
    """Pre-M1.5 path: unbound collection indexed into the legacy configured store."""
    tenant, col = uuid4(), uuid4()
    await m.base.ingest_doc(tenant, col, "legacy/a.md", "orbital lattice legacy a")
    await m.base.ingest_doc(tenant, col, "legacy/b.md", "orbital lattice legacy b")
    await m.base.publish_and_deliver(tenant)
    # Another (never adopted) legacy collection shares the same index.
    bystander = uuid4()
    await m.base.ingest_doc(bystander, uuid4(), "legacy/c.md", "orbital lattice bystander")
    await m.base.publish_and_deliver(bystander)
    record = await m.collection(tenant, col)
    assert record.embedding_space_id is None

    # A space whose index does not hold the vectors cannot be adopted.
    with pytest.raises(EmbeddingMigrationNotReadyError):
        await m.svc.adopt_collection(tenant_id=tenant, collection_id=col, space_ref=m.src.name)
    with pytest.raises(EmbeddingMigrationStateError):
        await m.start(tenant, col)  # unbound collections must be adopted first

    legacy = await m.svc.register_space(
        EmbeddingSpaceSpec(
            provider="deterministic",
            model=f"deterministic-v{DeterministicEmbeddingProvider.PROVIDER_VERSION}",
            dimension=SRC_DIM,
        ),
        name=f"it-m15-legacy-{m.run}",
        qdrant_collection=m.base.store.collection_name,
    )
    verification = await m.svc.adopt_collection(
        tenant_id=tenant, collection_id=col, space_ref=legacy.name
    )
    assert verification.complete
    assert (await m.collection(tenant, col)).embedding_space_id == legacy.id
    with pytest.raises(EmbeddingMigrationStateError):
        await m.svc.adopt_collection(tenant_id=tenant, collection_id=col, space_ref=legacy.name)

    # Once adopted it migrates like any other collection.
    migration = await m.start(tenant, col)
    await m.pump(tenant)
    await m.svc.activate(migration.id)
    found = await _docs_found(m, tenant, col, "orbital lattice legacy")
    assert all(len(ids) == 2 for ids in found.values())
    # Retiring removes only this collection's old generation from the shared legacy
    # index; the index still holds the bystander's points, so retiring it is refused.
    await m.svc.retire(migration.id)
    assert await m.count(legacy, tenant, col, 1) == 0
    assert await m.base.store.count_points(tenant_id=bystander) > 0
    with pytest.raises(EmbeddingSpaceStateError, match="still holds"):
        await m.svc.retire_space(legacy.name)
    assert await m.client.collection_exists(m.base.store.collection_name)


class _Impostor(DeterministicEmbeddingProvider):
    """Same dimension, different "model": vectors differ from the stored ones."""

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return await super().embed_texts([f"impostor::{t}" for t in texts])


@pytest.mark.asyncio
async def test_adoption_refuses_a_space_whose_model_did_not_write_the_vectors(m: _M) -> None:
    """Every point exists in the index, but it was written by another model."""
    index = f"it_m15_legacy2_{m.run}"
    m.indexes.append(index)
    legacy_store = QdrantVectorStore(client=m.client, collection_name=index, dimension=SRC_DIM)
    await legacy_store.init_collection()
    tenant, col = uuid4(), uuid4()
    await m.base.ingest_doc(tenant, col, "legacy/a.md", "orbital lattice legacy a")
    await m.base.ingest_doc(tenant, col, "legacy/b.md", "orbital lattice legacy b")
    await m.base.deliver(await m.publish(tenant), m.base.worker(store=legacy_store))
    assert await legacy_store.count_points(tenant_id=tenant) > 0

    provider_name = f"it-impostor-{m.run}"
    register_embedding_provider(provider_name, lambda spec, _o: _Impostor(dimension=spec.dimension))
    impostor = await m.svc.register_space(
        EmbeddingSpaceSpec(provider=provider_name, model="impostor", dimension=SRC_DIM),
        name=f"it-m15-impostor-{m.run}",
        qdrant_collection=index,
    )
    with pytest.raises(EmbeddingSpaceCompatibilityError, match="not produced"):
        await m.svc.adopt_collection(tenant_id=tenant, collection_id=col, space_ref=impostor.name)
    record = await m.collection(tenant, col)
    assert record.embedding_space_id is None and record.status == "active"


def _with_database(url: str, name: str) -> str:
    parts = urlsplit(url)
    return urlunsplit(parts._replace(path=f"/{name}"))


@pytest.mark.asyncio
async def test_migration_0004_upgrade_downgrade_preserves_existing_data(env: _Env) -> None:
    base = _pg_url()
    scratch = f"ragforge_m15_migtest_{uuid4().hex[:10]}"
    admin = create_async_engine(_with_database(base, "postgres"), isolation_level="AUTOCOMMIT")
    scratch_url = _with_database(base, scratch)
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", scratch_url)
    new_tables = {"embedding_spaces", "collection_generation_spaces", "embedding_migrations"}
    try:
        async with admin.connect() as conn:
            await conn.execute(text(f'CREATE DATABASE "{scratch}"'))
        await asyncio.to_thread(command.upgrade, cfg, "20261214_0003")
        engine = create_async_engine(scratch_url)

        async def tables() -> set[str]:
            async with engine.connect() as conn:
                rows = await conn.execute(
                    text("SELECT tablename FROM pg_tables WHERE schemaname='public'")
                )
                return {r[0] for r in rows}

        async def columns() -> set[str]:
            async with engine.connect() as conn:
                rows = await conn.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_name='collections'"
                    )
                )
                return {r[0] for r in rows}

        tid, cid = uuid4(), uuid4()
        async with engine.begin() as conn:
            await conn.execute(
                text("INSERT INTO tenants (id, slug, name) VALUES (:i, :s, 'pre-m15')"),
                {"i": tid, "s": f"pre-{tid.hex[:8]}"},
            )
            await conn.execute(
                text(
                    "INSERT INTO collections (id, tenant_id, name, qdrant_collection, "
                    "embedding_provider, embedding_model, vector_dimension) "
                    "VALUES (:c, :t, 'legacy', 'ragforge_chunks', 'deterministic', 'm', 16)"
                ),
                {"c": cid, "t": tid},
            )
        assert not new_tables & await tables()

        await asyncio.to_thread(command.upgrade, cfg, "head")
        assert new_tables <= await tables()
        assert "embedding_space_id" in await columns()
        async with engine.begin() as conn:
            # Existing collections are untouched (no backfill): they stay unbound.
            row = (
                await conn.execute(
                    text(
                        "SELECT embedding_space_id, qdrant_collection FROM collections WHERE id=:c"
                    ),
                    {"c": cid},
                )
            ).one()
            assert row == (None, "ragforge_chunks")
            # Constraints from the migration are live.
            with pytest.raises(Exception):  # noqa: B017 - any constraint error
                async with conn.begin_nested():
                    await conn.execute(
                        text(
                            "INSERT INTO embedding_spaces (id, name, provider, model, "
                            "model_revision, dimension, distance, fingerprint, "
                            "qdrant_collection, status) VALUES (:i, 'bad', 'p', 'm', '', 0, "
                            "'manhattan', 'NOT-HEX', 'q', 'active')"
                        ),
                        {"i": uuid4()},
                    )

        # An open embedding migration makes a data-keeping downgrade unservable for
        # pre-M1.5 code: refused (transactional DDL, nothing dropped) ...
        src_id, tgt_id = uuid4(), uuid4()
        async with engine.begin() as conn:
            for sid, dim in ((src_id, 16), (tgt_id, 24)):
                await conn.execute(
                    text(
                        "INSERT INTO embedding_spaces (id, name, provider, model, dimension, "
                        "distance, fingerprint, qdrant_collection) VALUES (:i, :n, "
                        "'deterministic', 'deterministic-v1', :d, 'cosine', :f, :q)"
                    ),
                    {"i": sid, "n": f"s{dim}", "d": dim, "f": f"{dim:064x}", "q": f"idx{dim}"},
                )
            await conn.execute(
                text(
                    "INSERT INTO embedding_migrations (id, tenant_id, collection_id, "
                    "source_space_id, target_space_id, source_generation, target_generation, "
                    "status, requested_by) VALUES (:i, :t, :c, :s, :g, 1, 2, 'running', 'it')"
                ),
                {"i": uuid4(), "t": tid, "c": cid, "s": src_id, "g": tgt_id},
            )
        with pytest.raises(Exception, match="Refusing to downgrade"):  # noqa: B017
            await asyncio.to_thread(command.downgrade, cfg, "20261214_0003")
        assert new_tables <= await tables()
        assert "embedding_space_id" in await columns()

        # ... unless the operator explicitly accepts it.
        with patch.dict(os.environ, {"RAGFORGE_ALLOW_LOSSY_EMBEDDING_DOWNGRADE": "1"}):
            await asyncio.to_thread(command.downgrade, cfg, "20261214_0003")
        assert not new_tables & await tables()
        assert "embedding_space_id" not in await columns()
        async with engine.connect() as conn:
            assert (
                await conn.execute(text("SELECT count(*) FROM collections WHERE id=:c"), {"c": cid})
            ).scalar() == 1

        await asyncio.to_thread(command.upgrade, cfg, "head")  # re-upgrade is clean
        assert new_tables <= await tables()
        await engine.dispose()
    finally:
        async with admin.connect() as conn:
            await conn.execute(text(f'DROP DATABASE IF EXISTS "{scratch}" WITH (FORCE)'))
        await admin.dispose()
