"""Offline unit tests for M1.2 distributed event-driven indexing pipeline components."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from qdrant_client import AsyncQdrantClient

from ragforge.adapters.embeddings import DeterministicEmbeddingProvider
from ragforge.adapters.vector_stores.qdrant import QdrantVectorStore, generate_qdrant_point_id
from ragforge.api.app import create_app
from ragforge.api.dependencies import (
    get_distributed_ingestion_service,
    get_embedding_provider,
    reset_dependencies,
)
from ragforge.cli import build_parser
from ragforge.core.config import Settings
from ragforge.core.metrics import PipelineMetrics
from ragforge.domain.enums import (
    DocumentLifecycleStatus,
    DocumentVersionStatus,
    IndexingJobStatus,
    IndexingJobType,
    MimeType,
    OutboxEventStatus,
    OutboxEventType,
)
from ragforge.domain.exceptions import VectorStoreError
from ragforge.domain.models import (
    ChunkMetadata,
    CollectionRecord,
    EventEnvelope,
    IndexingJobRecord,
    OutboxEventRecord,
    StoredChunkRecord,
    StoredDocumentRecord,
)
from ragforge.ports.messaging import BaseEventConsumer, BaseEventPublisher, ConsumedEvent
from ragforge.services.distributed_ingestion import DistributedIngestReceipt
from ragforge.services.indexing_worker import DistributedIndexingWorker
from ragforge.services.outbox_publisher import OutboxPublisher, compute_backoff_seconds
from ragforge.services.reconciliation import QdrantReconciliationService


def _make_collection(
    tenant_id: UUID,
    collection_id: UUID,
    *,
    active_generation: int = 1,
    status: str = "active",
    dim: int = 8,
) -> CollectionRecord:
    return CollectionRecord(
        id=collection_id,
        tenant_id=tenant_id,
        name="ragforge_chunks",
        qdrant_collection="ragforge_chunks",
        embedding_provider="deterministic",
        embedding_model="deterministic-8",
        vector_dimension=dim,
        active_generation=active_generation,
        status=status,
    )


async def _noop_lock(_session: object, **_kwargs: object) -> None:
    return None


class _FakeOutboxRepo:
    def __init__(self, rows: list[OutboxEventRecord] | None = None) -> None:
        self.rows: dict[UUID, OutboxEventRecord] = {r.envelope.event_id: r for r in (rows or [])}
        self.completed: list[UUID] = []
        self.retried: list[tuple[UUID, str]] = []
        self.dead_lettered: list[tuple[UUID, str]] = []
        self.fail_renew = False
        self.fail_complete = False
        self.fail_consumer_dead_letter = False
        self.consumer_dead_lettered: list[UUID] = []

    async def claim_pending(
        self,
        *,
        worker_id: str,
        limit: int,
        lease_until: datetime,
        now: datetime,
        fair: bool = False,
    ) -> list[OutboxEventRecord]:
        claimed: list[OutboxEventRecord] = []
        for rec in self.rows.values():
            if len(claimed) >= limit:
                break
            if rec.status == OutboxEventStatus.PENDING:
                rec.status = OutboxEventStatus.PROCESSING
                rec.attempts += 1
                rec.locked_by = worker_id
                rec.locked_until = lease_until
                claimed.append(rec)
        return claimed

    async def release_claims(
        self,
        event_ids: list[UUID],
        worker_id: str,
        error_message: str,
        next_attempt_at: datetime,
    ) -> int:
        released = 0
        for event_id in event_ids:
            rec = self.rows.get(event_id)
            if rec is None or rec.locked_by != worker_id:
                continue
            if rec.status != OutboxEventStatus.PROCESSING:
                continue
            rec.status = OutboxEventStatus.PENDING
            rec.attempts = max(0, rec.attempts - 1)
            rec.last_error = error_message
            rec.locked_by = None
            released += 1
        return released

    async def renew_lease(self, event_id: UUID, worker_id: str, new_lease_until: datetime) -> bool:
        if self.fail_renew:
            return False
        rec = self.rows.get(event_id)
        if rec is None or rec.locked_by != worker_id:
            return False
        rec.locked_until = new_lease_until
        return True

    async def mark_completed(self, event_id: UUID, worker_id: str, processed_at: datetime) -> bool:
        if self.fail_complete:
            return False
        rec = self.rows.get(event_id)
        if rec is None or rec.locked_by != worker_id:
            return False
        rec.status = OutboxEventStatus.COMPLETED
        rec.processed_at = processed_at
        self.completed.append(event_id)
        return True

    async def schedule_retry(
        self,
        event_id: UUID,
        worker_id: str,
        error_message: str,
        next_attempt_at: datetime,
    ) -> bool:
        rec = self.rows.get(event_id)
        if rec is None:
            return False
        rec.status = OutboxEventStatus.PENDING
        rec.last_error = error_message
        rec.next_attempt_at = next_attempt_at
        rec.locked_by = None
        self.retried.append((event_id, error_message))
        return True

    async def mark_dead_letter(
        self,
        event_id: UUID,
        worker_id: str,
        error_message: str,
        processed_at: datetime,
    ) -> bool:
        rec = self.rows.get(event_id)
        if rec is None:
            return False
        rec.status = OutboxEventStatus.DEAD_LETTER
        rec.last_error = error_message
        rec.processed_at = processed_at
        self.dead_lettered.append((event_id, error_message))
        return True

    async def mark_consumer_dead_letter(
        self,
        tenant_id: UUID,
        event_id: UUID,
        error_message: str,
        failed_at: datetime,
    ) -> bool:
        if self.fail_consumer_dead_letter:
            raise RuntimeError("simulated PostgreSQL outage")
        rec = self.rows.get(event_id)
        if rec is None or rec.envelope.tenant_id != tenant_id:
            return False
        if rec.status == OutboxEventStatus.COMPLETED:
            rec.status = OutboxEventStatus.DEAD_LETTER
            rec.last_error = error_message
            self.consumer_dead_lettered.append(event_id)
        return True


class _FakeJobRepo:
    def __init__(self) -> None:
        self.jobs: dict[UUID, IndexingJobRecord] = {}
        self.completed_ids: list[UUID] = []
        self.failed_ids: list[tuple[UUID, str]] = []

    async def get_by_id(self, tenant_id: UUID, job_id: UUID) -> IndexingJobRecord | None:
        job = self.jobs.get(job_id)
        if job and job.tenant_id == tenant_id:
            return job
        return None

    async def mark_completed(
        self,
        job_id: UUID,
        *,
        worker_id: str,
        stats: dict[str, object],
        completed_at: datetime,
    ) -> bool:
        self.completed_ids.append(job_id)
        job = self.jobs.get(job_id)
        if job:
            job.status = IndexingJobStatus.COMPLETED
        return True

    async def mark_failed(
        self,
        job_id: UUID,
        *,
        worker_id: str,
        error_message: str,
        completed_at: datetime,
    ) -> bool:
        self.failed_ids.append((job_id, error_message))
        job = self.jobs.get(job_id)
        if job:
            job.status = IndexingJobStatus.FAILED
            job.error_message = error_message
        return True


class _FakeDocRepo:
    def __init__(self) -> None:
        self.docs: dict[UUID, StoredDocumentRecord] = {}

    async def get_by_id(
        self, tenant_id: UUID, collection_id: UUID, doc_id: UUID
    ) -> StoredDocumentRecord | None:
        doc = self.docs.get(doc_id)
        if doc and doc.tenant_id == tenant_id and doc.collection_id == collection_id:
            return doc
        return None

    async def list_active(self, tenant_id: UUID, collection_id: UUID) -> list[StoredDocumentRecord]:
        return [
            d
            for d in self.docs.values()
            if d.tenant_id == tenant_id
            and d.collection_id == collection_id
            and d.deleted_at is None
            and d.status == DocumentLifecycleStatus.ACTIVE
        ]

    async def mark_status(
        self,
        tenant_id: UUID,
        collection_id: UUID,
        doc_id: UUID,
        status: DocumentLifecycleStatus,
        *,
        active_generation: int | None = None,
        current_version_id: UUID | None = None,
    ) -> bool:
        doc = self.docs.get(doc_id)
        if doc is None:
            return False
        doc.status = status
        if active_generation is not None:
            doc.active_generation = active_generation
        if current_version_id is not None:
            doc.current_version_id = current_version_id
        return True


class _FakeVersionRepo:
    def __init__(self) -> None:
        self.versions: dict[UUID, SimpleNamespace] = {}

    async def get_by_id(self, tenant_id: UUID, version_id: UUID) -> SimpleNamespace | None:
        v = self.versions.get(version_id)
        if v and v.tenant_id == tenant_id:
            return v
        return None

    async def mark_status(
        self,
        tenant_id: UUID,
        version_id: UUID,
        status: DocumentVersionStatus,
        *,
        activated_at: datetime | None = None,
    ) -> bool:
        v = self.versions.get(version_id)
        if v is None:
            return False
        v.status = status
        v.activated_at = activated_at
        return True

    async def supersede_prior_versions(
        self,
        tenant_id: UUID,
        document_id: UUID,
        active_generation: int,
        *,
        collection_generation: int | None = None,
    ) -> int:
        changed = 0
        for v in self.versions.values():
            if v.document_id == document_id and v.generation < active_generation:
                if (
                    collection_generation is not None
                    and getattr(v, "collection_generation", 1) != collection_generation
                ):
                    continue
                v.status = DocumentVersionStatus.SUPERSEDED
                changed += 1
        return changed


class _FakeChunkRepo:
    def __init__(self) -> None:
        self.chunks_by_version: dict[UUID, list[StoredChunkRecord]] = {}

    async def list_by_version(self, tenant_id: UUID, version_id: UUID) -> list[StoredChunkRecord]:
        return list(self.chunks_by_version.get(version_id, []))


class _FakeUoW:
    def __init__(
        self,
        *,
        outbox: _FakeOutboxRepo | None = None,
        documents: _FakeDocRepo | None = None,
        versions: _FakeVersionRepo | None = None,
        chunks: _FakeChunkRepo | None = None,
        jobs: _FakeJobRepo | None = None,
    ) -> None:
        self.outbox = outbox or _FakeOutboxRepo()
        self.documents = documents or _FakeDocRepo()
        self.versions = versions or _FakeVersionRepo()
        self.chunks = chunks or _FakeChunkRepo()
        self.jobs = jobs or _FakeJobRepo()
        self.session = object()
        self.committed = False

    async def __aenter__(self) -> "_FakeUoW":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def commit(self) -> None:
        self.committed = True

    async def rollback(self) -> None:
        return None


class _FakePublisher(BaseEventPublisher):
    def __init__(self, *, fail_topics: set[str] | None = None) -> None:
        self.published: list[tuple[str, EventEnvelope]] = []
        self.fail_topics = fail_topics or set()
        self.started = False
        self.stopped = False

    async def start(self) -> None:
        self.started = True

    async def publish(self, topic: str, event: EventEnvelope) -> None:
        if topic in self.fail_topics or "*" in self.fail_topics:
            raise RuntimeError("simulated Kafka broker outage")
        self.published.append((topic, event))

    async def stop(self) -> None:
        self.stopped = True


class _FakeConsumer(BaseEventConsumer):
    def __init__(self, batches: list[list[ConsumedEvent]] | None = None) -> None:
        self.batches = list(batches or [])
        self.committed: list[ConsumedEvent] = []
        self.started = False
        self.stopped = False

    async def start(self) -> None:
        self.started = True

    async def poll_batch(self, timeout_ms: int = 500, max_records: int = 32) -> list[ConsumedEvent]:
        if not self.batches:
            return []
        return self.batches.pop(0)

    async def commit(self, events: list[ConsumedEvent]) -> None:  # type: ignore[override]
        self.committed.extend(events)

    async def consumer_lag(self) -> dict[str, int]:
        return {"ragforge.indexing.events.v1:0": len(self.batches)}

    async def stop(self) -> None:
        self.stopped = True


class TestDomainMetricsAndVectorStore:
    def test_event_envelope_collection_generation_validation(self) -> None:
        tid, cid, aid = uuid4(), uuid4(), uuid4()
        env = EventEnvelope(
            event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
            aggregate_type="document",
            aggregate_id=aid,
            tenant_id=tid,
            collection_id=cid,
            collection_generation=2,
            generation=4,
            idempotency_key=f"k:{aid}",
        )
        assert env.collection_generation == 2
        assert env.partition_key == f"{tid}:{cid}:{aid}"
        with pytest.raises(ValidationError):
            EventEnvelope(
                event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
                aggregate_type="document",
                aggregate_id=aid,
                tenant_id=tid,
                collection_id=cid,
                collection_generation=0,
                generation=1,
                idempotency_key="bad",
            )

    def test_pipeline_metrics_snapshot(self) -> None:
        m = PipelineMetrics()
        m.inc_published(3)
        m.inc_consumed(2)
        m.inc_retries()
        m.inc_dead_letters()
        m.inc_reconciliation_discrepancies(4)
        m.set_consumer_lag({"topic:0": 5})
        m.record_heartbeat(healthy=True)
        m.observe_processing_latency(0.12)
        m.observe_embedding_latency(0.05)
        m.observe_qdrant_upsert_latency(0.03)
        snap = m.snapshot()
        assert snap["published_events_total"] == 3
        assert snap["consumed_events_total"] == 2
        assert snap["retries_total"] == 1
        assert snap["dead_letters_total"] == 1
        assert snap["reconciliation_discrepancies_total"] == 4
        assert snap["consumer_lag"] == {"topic:0": 5}
        assert snap["worker_healthy"] is True
        assert snap["processing_latency"]["count"] == 1

    @pytest.mark.asyncio
    async def test_qdrant_generation_fencing_and_search_without_vectors(self) -> None:
        client = AsyncQdrantClient(":memory:")
        store = QdrantVectorStore(client=client, collection_name="unit_col", dimension=8)
        embedder = DeterministicEmbeddingProvider(dimension=8)
        try:
            await store.init_collection()
            tid, cid, doc_id, v1, v2 = uuid4(), uuid4(), uuid4(), uuid4(), uuid4()
            c1 = StoredChunkRecord(
                id=uuid4(),
                tenant_id=tid,
                collection_id=cid,
                document_id=doc_id,
                version_id=v1,
                collection_generation=1,
                generation=1,
                chunk_index=0,
                content="Old generation alpha text.",
                content_hash="h1",
                metadata=ChunkMetadata(section_header="v1"),
            )
            c2 = StoredChunkRecord(
                id=uuid4(),
                tenant_id=tid,
                collection_id=cid,
                document_id=doc_id,
                version_id=v2,
                collection_generation=1,
                generation=2,
                chunk_index=0,
                content="New generation beta text.",
                content_hash="h2",
                metadata=ChunkMetadata(section_header="v2"),
            )
            vecs = await embedder.embed_texts([c1.content, c2.content])
            p1 = await store.upsert_version_points([c1], [vecs[0]])
            p2 = await store.upsert_version_points([c2], [vecs[1]])
            assert p1 == [
                generate_qdrant_point_id(
                    tenant_id=tid,
                    collection_id=cid,
                    document_id=doc_id,
                    collection_generation=1,
                    document_generation=1,
                    chunk_id=c1.id,
                )
            ]
            assert await store.verify_points_exist(p1 + p2) is True

            # Search defaults to with_vectors=False
            hits = await store.search_tenant_generation(
                vecs[1],
                tenant_id=tid,
                collection_id=cid,
                collection_generation=1,
                top_k=5,
            )
            assert hits
            assert all(h.chunk.dense_vector is None for h in hits)

            # Tenant points are invisible to the legacy (unscoped) document lookup ...
            assert await store.get_by_document_id(doc_id) == []
            # ... and only reachable through their tenant+collection partition, which
            # preserves stored vectors.
            assert (
                await store.get_by_document_id(doc_id, tenant_id=tid, collection_id=uuid4()) == []
            )
            doc_chunks = await store.get_by_document_id(doc_id, tenant_id=tid, collection_id=cid)
            assert len(doc_chunks) == 2
            assert all(
                ch.dense_vector is not None and len(ch.dense_vector) == 8 for ch in doc_chunks
            )

            # Delete stale dg < 2 -> deletes p1 while leaving p2 intact
            await store.delete_stale_document_generations(
                tenant_id=tid,
                collection_id=cid,
                document_id=doc_id,
                collection_generation=1,
                min_active_document_generation=2,
            )
            assert await store.verify_points_exist(p1) is False
            assert await store.verify_points_exist(p2) is True

            # Upsert cg=2 point, then delete stale collection generations < 2
            c3 = c2.model_copy(
                update={
                    "id": uuid4(),
                    "collection_generation": 2,
                    "generation": 1,
                    "version_id": uuid4(),
                }
            )
            p3 = await store.upsert_version_points([c3], [vecs[1]])
            await store.delete_stale_collection_generations(
                tenant_id=tid, collection_id=cid, active_collection_generation=2
            )
            assert await store.verify_points_exist(p2) is False
            assert await store.verify_points_exist(p3) is True
        finally:
            await store.close()


class TestOutboxPublisherUnit:
    def test_backoff_bounds(self) -> None:
        for attempt in range(1, 7):
            delay = compute_backoff_seconds(attempt, base_seconds=1.0, max_seconds=5.0)
            assert 0.05 <= delay <= 5.0

    @pytest.mark.asyncio
    async def test_publish_retry_dead_letter_and_lease_loss(self) -> None:
        tid, cid, doc_id = uuid4(), uuid4(), uuid4()
        env = EventEnvelope(
            event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
            aggregate_type="document",
            aggregate_id=doc_id,
            tenant_id=tid,
            collection_id=cid,
            collection_generation=1,
            generation=1,
            idempotency_key=f"doc:{doc_id}:1",
        )
        rec = OutboxEventRecord(envelope=env, attempts=0, max_attempts=2)
        outbox_repo = _FakeOutboxRepo([rec])
        uow = _FakeUoW(outbox=outbox_repo)

        # Transient Kafka failure schedules retry (attempts=1 < max_attempts=2)
        failing_pub = _FakePublisher(fail_topics={"*"})
        metrics = PipelineMetrics()
        pub_svc = OutboxPublisher(lambda: uow, failing_pub, metrics=metrics)  # type: ignore[arg-type]
        await failing_pub.start()
        assert await pub_svc.publish_once() == 0
        assert len(outbox_repo.retried) == 1
        assert metrics.snapshot()["retries_total"] == 1

        # Second failure hits max_attempts=2 -> dead_letter + best-effort DLQ
        assert await pub_svc.publish_once() == 0
        assert len(outbox_repo.dead_lettered) == 1
        assert metrics.snapshot()["dead_letters_total"] == 1

        # Happy path marks completed after broker ack
        rec2 = OutboxEventRecord(
            envelope=env.model_copy(update={"event_id": uuid4(), "idempotency_key": "k2"}),
            attempts=0,
            max_attempts=3,
        )
        repo2 = _FakeOutboxRepo([rec2])
        ok_pub = _FakePublisher()
        pub_ok_svc = OutboxPublisher(
            lambda: _FakeUoW(outbox=repo2),  # type: ignore[arg-type]
            ok_pub,
            metrics=metrics,
        )
        await ok_pub.start()
        assert await pub_ok_svc.publish_once() == 1
        assert repo2.completed == [rec2.envelope.event_id]

        # Graceful stop test via run()
        stop_ev = asyncio.Event()
        stop_ev.set()
        await pub_ok_svc.run(stop_event=stop_ev)
        assert ok_pub.stopped is True

    @pytest.mark.asyncio
    async def test_multi_item_batch_lease_renewal_renews_remaining_records(self) -> None:
        tid, cid = uuid4(), uuid4()
        evs = [
            OutboxEventRecord(
                envelope=EventEnvelope(
                    event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
                    aggregate_type="document",
                    aggregate_id=uuid4(),
                    tenant_id=tid,
                    collection_id=cid,
                    collection_generation=1,
                    generation=i,
                    idempotency_key=f"batch-lease:{i}",
                ),
                attempts=0,
                max_attempts=3,
            )
            for i in range(1, 4)
        ]
        repo = _FakeOutboxRepo(evs)
        renew_calls: list[UUID] = []
        orig_renew = repo.renew_lease

        async def _spy_renew(event_id: UUID, worker_id: str, new_lease_until: datetime) -> bool:
            renew_calls.append(event_id)
            return await orig_renew(event_id, worker_id, new_lease_until)

        repo.renew_lease = _spy_renew  # type: ignore[method-assign]
        pub = _FakePublisher()
        await pub.start()
        # Tiny lease_seconds (0.2s) makes renew_threshold hit immediately on item #0,
        # verifying all remaining claimed records (items #0, #1, #2) are renewed together.
        svc = OutboxPublisher(
            lambda: _FakeUoW(outbox=repo),  # type: ignore[arg-type]
            pub,
            lease_seconds=0.2,
            metrics=PipelineMetrics(),
        )
        assert await svc.publish_once() == 3
        expected_ids = {r.envelope.event_id for r in evs}
        assert expected_ids.issubset(set(renew_calls))
        assert set(repo.completed) == expected_ids


class TestIndexingWorkerAndReconciliationUnit:
    @pytest.mark.asyncio
    async def test_worker_happy_path_concurrency_fence_and_dlq_retry(self) -> None:
        tid, cid, doc_id, v1, v2, job_id = uuid4(), uuid4(), uuid4(), uuid4(), uuid4(), uuid4()
        client = AsyncQdrantClient(":memory:")
        store = QdrantVectorStore(client=client, collection_name="worker_col", dimension=8)
        embedder = DeterministicEmbeddingProvider(dimension=8)
        await store.init_collection()

        docs = _FakeDocRepo()
        versions = _FakeVersionRepo()
        chunks_repo = _FakeChunkRepo()
        jobs = _FakeJobRepo()
        col = _make_collection(tid, cid, active_generation=1, dim=8)

        docs.docs[doc_id] = StoredDocumentRecord(
            id=doc_id,
            tenant_id=tid,
            collection_id=cid,
            canonical_source_path="docs/a.md",
            title="a.md",
            mime_type=MimeType.MARKDOWN,
            status=DocumentLifecycleStatus.UPDATING,
            active_generation=0,
        )
        versions.versions[v1] = SimpleNamespace(
            id=v1,
            tenant_id=tid,
            collection_id=cid,
            document_id=doc_id,
            collection_generation=1,
            generation=1,
            status=DocumentVersionStatus.STAGED,
        )
        c1 = StoredChunkRecord(
            id=uuid4(),
            tenant_id=tid,
            collection_id=cid,
            document_id=doc_id,
            version_id=v1,
            collection_generation=1,
            generation=1,
            chunk_index=0,
            content="Distributed worker test content.",
            content_hash="ch1",
        )
        chunks_repo.chunks_by_version[v1] = [c1]
        jobs.jobs[job_id] = IndexingJobRecord(
            id=job_id,
            tenant_id=tid,
            collection_id=cid,
            job_type=IndexingJobType.INDEX_PATH,
            status=IndexingJobStatus.PENDING,
        )
        uow = _FakeUoW(documents=docs, versions=versions, chunks=chunks_repo, jobs=jobs)

        env1 = EventEnvelope(
            event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
            aggregate_type="document",
            aggregate_id=doc_id,
            tenant_id=tid,
            collection_id=cid,
            collection_generation=1,
            generation=1,
            idempotency_key=f"ev:{v1}",
            payload={"version_id": str(v1), "job_id": str(job_id)},
        )
        # Newer stale-fenced event: dg=1 replayed after doc moved to active_generation=2
        env_stale = EventEnvelope(
            event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
            aggregate_type="document",
            aggregate_id=doc_id,
            tenant_id=tid,
            collection_id=cid,
            collection_generation=1,
            generation=1,
            idempotency_key=f"ev-stale:{v1}",
            payload={"version_id": str(v1)},
        )
        # Corrupt poison event without version_id
        env_bad = EventEnvelope(
            event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
            aggregate_type="document",
            aggregate_id=doc_id,
            tenant_id=tid,
            collection_id=cid,
            collection_generation=1,
            generation=2,
            idempotency_key=f"ev-bad:{v2}",
            payload={},
        )

        dlq_pub = _FakePublisher()
        metrics = PipelineMetrics()

        async def _fake_get_col(_session: object, **_kwargs: object) -> CollectionRecord:
            return col

        async def _fake_claim_job(
            _session: object, *, job_id: UUID, **_kwargs: object
        ) -> IndexingJobRecord | None:
            return jobs.jobs.get(job_id)

        try:
            with (
                patch(
                    "ragforge.services.indexing_worker.get_collection", side_effect=_fake_get_col
                ),
                patch(
                    "ragforge.services.indexing_worker.claim_job_by_id", side_effect=_fake_claim_job
                ),
                patch(
                    "ragforge.services.indexing_worker.acquire_document_lock",
                    side_effect=_noop_lock,
                ),
            ):
                ev_c1 = ConsumedEvent(
                    envelope=env1, topic="ragforge.indexing.events.v1", partition=0, offset=0
                )
                consumer = _FakeConsumer([[ev_c1]])
                worker = DistributedIndexingWorker(
                    lambda: uow,  # type: ignore[arg-type]
                    consumer,
                    embedder,
                    store,
                    dlq_publisher=dlq_pub,
                    metrics=metrics,
                    retry_base_seconds=0.01,
                    retry_max_seconds=0.05,
                )
                assert await worker.process_once() == 1
                assert consumer.committed == [ev_c1]
                assert docs.docs[doc_id].status == DocumentLifecycleStatus.ACTIVE
                assert docs.docs[doc_id].active_generation == 1
                assert versions.versions[v1].status == DocumentVersionStatus.ACTIVE
                assert job_id in jobs.completed_ids

                # Simulate doc advancing to dg=2 then stale dg=1 arriving -> safely skipped
                docs.docs[doc_id].active_generation = 2
                docs.docs[doc_id].current_version_id = v2
                ev_c_stale = ConsumedEvent(
                    envelope=env_stale,
                    topic="ragforge.indexing.events.v1",
                    partition=0,
                    offset=1,
                )
                ev_c_bad = ConsumedEvent(
                    envelope=env_bad,
                    topic="ragforge.indexing.events.v1",
                    partition=0,
                    offset=2,
                )
                consumer.batches.append([ev_c_stale, ev_c_bad])
                assert await worker.process_once() == 2
                assert docs.docs[doc_id].active_generation == 2
                assert any(
                    e.causation_id == env_bad.event_id
                    and e.payload["failed_event_id"] == str(env_bad.event_id)
                    and e.event_type == "upsert_version_chunks.dlq"
                    for _, e in dlq_pub.published
                )
                assert metrics.snapshot()["dead_letters_total"] == 1

                # Transient VectorStore error retries up to max_retries then routes to DLQ + commits
                with patch.object(
                    store, "upsert_version_points", side_effect=VectorStoreError("qdrant blip")
                ):
                    docs.docs[doc_id].active_generation = 0
                    versions.versions[v2] = SimpleNamespace(
                        id=v2,
                        tenant_id=tid,
                        collection_id=cid,
                        document_id=doc_id,
                        collection_generation=1,
                        generation=2,
                        status=DocumentVersionStatus.STAGED,
                    )
                    chunks_repo.chunks_by_version[v2] = [
                        c1.model_copy(update={"id": uuid4(), "version_id": v2, "generation": 2})
                    ]
                    ev_retry_dlq = ConsumedEvent(
                        envelope=EventEnvelope(
                            event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
                            aggregate_type="document",
                            aggregate_id=doc_id,
                            tenant_id=tid,
                            collection_id=cid,
                            collection_generation=1,
                            generation=2,
                            idempotency_key="retry-dlq",
                            payload={"version_id": str(v2)},
                        ),
                        topic="ragforge.indexing.events.v1",
                        partition=0,
                        offset=3,
                    )
                    consumer.batches.append([ev_retry_dlq])
                    await worker.process_once()
                    assert ev_retry_dlq in consumer.committed
                    assert metrics.snapshot()["dead_letters_total"] == 2
        finally:
            await store.close()

    @pytest.mark.asyncio
    async def test_reconciliation_detects_missing_stale_orphaned_and_preserves_staged(self) -> None:
        client = AsyncQdrantClient(":memory:")
        store = QdrantVectorStore(client=client, collection_name="recon_col", dimension=8)
        embedder = DeterministicEmbeddingProvider(dimension=8)
        await store.init_collection()

        tid, cid, doc_id, v2 = uuid4(), uuid4(), uuid4(), uuid4()
        col = _make_collection(tid, cid, active_generation=2, dim=8)
        docs = _FakeDocRepo()
        docs.docs[doc_id] = StoredDocumentRecord(
            id=doc_id,
            tenant_id=tid,
            collection_id=cid,
            canonical_source_path="docs/r.md",
            title="r.md",
            mime_type=MimeType.MARKDOWN,
            status=DocumentLifecycleStatus.ACTIVE,
            active_generation=2,
            current_version_id=v2,
        )
        expected_chunk = StoredChunkRecord(
            id=uuid4(),
            tenant_id=tid,
            collection_id=cid,
            document_id=doc_id,
            version_id=v2,
            collection_generation=2,
            generation=2,
            chunk_index=0,
            content="Expected authoritative chunk.",
            content_hash="hexp",
        )
        stale_chunk = expected_chunk.model_copy(
            update={"id": uuid4(), "collection_generation": 1, "generation": 1}
        )
        orphan_chunk = expected_chunk.model_copy(update={"id": uuid4(), "document_id": uuid4()})
        staged_future_chunk = expected_chunk.model_copy(
            update={"id": uuid4(), "collection_generation": 3, "generation": 1}
        )
        vecs = await embedder.embed_texts(
            [stale_chunk.content, orphan_chunk.content, staged_future_chunk.content]
        )
        stale_pts = await store.upsert_version_points([stale_chunk], [vecs[0]])
        orphan_pts = await store.upsert_version_points([orphan_chunk], [vecs[1]])
        staged_pts = await store.upsert_version_points([staged_future_chunk], [vecs[2]])

        uow = _FakeUoW(documents=docs)
        metrics = PipelineMetrics()

        async def _fake_col(_session: object, **_kwargs: object) -> CollectionRecord:
            return col

        async def _fake_chunks(_session: object, **_kwargs: object) -> list[StoredChunkRecord]:
            return [expected_chunk]

        async def _fake_statuses(
            _session: object, **_kwargs: object
        ) -> dict[UUID, DocumentVersionStatus]:
            return {v2: DocumentVersionStatus.ACTIVE}

        try:
            with (
                patch("ragforge.services.reconciliation.get_collection", side_effect=_fake_col),
                patch(
                    "ragforge.services.reconciliation.list_collection_active_chunks",
                    side_effect=_fake_chunks,
                ),
                patch(
                    "ragforge.services.reconciliation.get_version_statuses",
                    side_effect=_fake_statuses,
                ),
            ):
                svc = QdrantReconciliationService(
                    lambda: uow,  # type: ignore[arg-type]
                    store,
                    embedding_provider=embedder,
                    metrics=metrics,
                )
                report = await svc.reconcile_collection(tid, cid, repair=False)
                assert len(report.missing_point_ids) == 1
                assert report.stale_point_ids == stale_pts
                assert report.orphaned_point_ids == orphan_pts

                repaired = await svc.reconcile_collection(tid, cid, repair=True)
                assert repaired.repaired_missing == 1
                assert repaired.repaired_deleted == 2
                # Staged cg=3 point preserved untouched; stale/orphan deleted; missing restored
                assert await store.verify_points_exist(report.missing_point_ids) is True
                assert await store.verify_points_exist(stale_pts + orphan_pts) is False
                assert await store.verify_points_exist(staged_pts) is True
        finally:
            await store.close()


class TestDistributedApiAndCliWiring:
    def test_api_ingest_202_job_status_replay_and_metrics(self) -> None:
        reset_dependencies()
        tid, cid, job_id, doc_id, ver_id, ev_id, corr_id = (
            uuid4(),
            uuid4(),
            uuid4(),
            uuid4(),
            uuid4(),
            uuid4(),
            uuid4(),
        )

        expected_job_id = job_id
        expected_ev_id = ev_id

        class _StubIngestionService:
            async def ingest_text_document(self, **kwargs: object) -> DistributedIngestReceipt:
                return DistributedIngestReceipt(
                    job_id=expected_job_id,
                    document_id=doc_id,
                    version_id=ver_id,
                    collection_generation=1,
                    document_generation=1,
                    event_id=expected_ev_id,
                    correlation_id=corr_id,
                    status="pending",
                    chunk_count=2,
                )

            async def delete_document(self, **kwargs: object) -> DistributedIngestReceipt:
                return DistributedIngestReceipt(
                    job_id=expected_job_id,
                    document_id=doc_id,
                    version_id=ver_id,
                    collection_generation=1,
                    document_generation=1,
                    event_id=expected_ev_id,
                    correlation_id=corr_id,
                    status="deleting",
                    chunk_count=0,
                )

            async def get_job_status(
                self, tenant_id: UUID, job_id: UUID
            ) -> IndexingJobRecord | None:
                if job_id != expected_job_id:
                    return None
                return IndexingJobRecord(
                    id=expected_job_id,
                    tenant_id=tenant_id,
                    collection_id=cid,
                    job_type=IndexingJobType.INDEX_PATH,
                    status=IndexingJobStatus.COMPLETED,
                    target_path="docs/demo.md",
                    attempts=1,
                    max_attempts=3,
                    stats={"chunks": 2},
                    created_at=datetime.now(UTC) - timedelta(seconds=1),
                )

            async def replay_dead_letter(self, tenant_id: UUID, event_id: UUID) -> bool:
                return event_id == expected_ev_id

        app = create_app(Settings())
        app.dependency_overrides[get_distributed_ingestion_service] = lambda: (
            _StubIngestionService()
        )
        app.dependency_overrides[get_embedding_provider] = lambda: DeterministicEmbeddingProvider(
            dimension=64
        )

        with TestClient(app) as client:
            res = client.post(
                "/api/v1/ingest",
                json={
                    "tenant_slug": "acme",
                    "source_path": "docs/demo.md",
                    "content": "PostgreSQL + Kafka + Qdrant pipeline test.",
                },
            )
            assert res.status_code == 202
            body = res.json()
            assert body["job_id"] == str(job_id)
            assert body["chunk_count"] == 2

            job_ok = client.get(f"/api/v1/jobs/{job_id}", params={"tenant_id": str(tid)})
            assert job_ok.status_code == 200
            assert job_ok.json()["status"] == "completed"
            assert job_ok.json()["error_message"] is None

            job_miss = client.get(f"/api/v1/jobs/{uuid4()}", params={"tenant_id": str(tid)})
            assert job_miss.status_code == 404

            del_res = client.delete(
                f"/api/v1/ingest/documents/{doc_id}",
                params={"tenant_id": str(tid), "collection_id": str(cid)},
            )
            assert del_res.status_code == 202

            rep_ok = client.post(
                f"/api/v1/outbox/{ev_id}/replay",
                params={"tenant_id": str(tid)},
            )
            assert rep_ok.status_code == 200

            metrics_res = client.get("/metrics")
            assert metrics_res.status_code == 200
            assert "published_events_total" in metrics_res.json()

    def test_cli_distributed_and_worker_subcommand_parsing(self) -> None:
        parser = build_parser()
        idx_args = parser.parse_args(["index", "docs/", "--distributed", "--tenant-slug", "acme"])
        assert idx_args.distributed is True
        assert idx_args.tenant_slug == "acme"

        outbox_args = parser.parse_args(["worker", "outbox", "--once", "--worker-id", "ob1"])
        assert outbox_args.command == "worker"
        assert outbox_args.worker_target == "outbox"
        assert outbox_args.once is True

        idx_w_args = parser.parse_args(["worker", "indexing", "--once", "--collection", "c1"])
        assert idx_w_args.worker_target == "indexing"
        assert idx_w_args.once is True

        rec_args = parser.parse_args(["reconcile", "--tenant-slug", "acme", "--repair", "--json"])
        assert rec_args.command == "reconcile"
        assert rec_args.repair is True
        assert rec_args.json is True

    @pytest.mark.asyncio
    async def test_audit_regressions_delayed_delete_nonretryable_job_and_migration_staging(
        self,
    ) -> None:
        """Regression checks for CF-001/HF-001/HF-003 audit findings."""
        client = AsyncQdrantClient(":memory:")
        store = QdrantVectorStore(client=client, collection_name="audit_reg_col", dimension=8)
        embedder = DeterministicEmbeddingProvider(dimension=8)
        await store.init_collection()

        tid, cid, doc_id, v1, v2 = uuid4(), uuid4(), uuid4(), uuid4(), uuid4()
        bad_job_id = uuid4()
        skip_job_id = uuid4()
        docs = _FakeDocRepo()
        versions = _FakeVersionRepo()
        chunks_repo = _FakeChunkRepo()
        jobs = _FakeJobRepo()
        col = _make_collection(tid, cid, active_generation=1, dim=8)

        docs.docs[doc_id] = StoredDocumentRecord(
            id=doc_id,
            tenant_id=tid,
            collection_id=cid,
            canonical_source_path="docs/audit.md",
            title="audit.md",
            mime_type=MimeType.MARKDOWN,
            status=DocumentLifecycleStatus.ACTIVE,
            active_generation=1,
            current_version_id=v1,
        )
        versions.versions[v1] = SimpleNamespace(
            id=v1,
            tenant_id=tid,
            collection_id=cid,
            document_id=doc_id,
            collection_generation=1,
            generation=1,
            status=DocumentVersionStatus.ACTIVE,
        )
        versions.versions[v2] = SimpleNamespace(
            id=v2,
            tenant_id=tid,
            collection_id=cid,
            document_id=doc_id,
            collection_generation=2,
            generation=2,
            status=DocumentVersionStatus.STAGED,
        )
        live_chunk = StoredChunkRecord(
            id=uuid4(),
            tenant_id=tid,
            collection_id=cid,
            document_id=doc_id,
            version_id=v1,
            collection_generation=1,
            generation=1,
            chunk_index=0,
            content="Live document chunk.",
            content_hash="hlive",
        )
        mig_chunk = live_chunk.model_copy(
            update={"id": uuid4(), "version_id": v2, "collection_generation": 2, "generation": 2}
        )
        chunks_repo.chunks_by_version[v2] = [mig_chunk]
        live_vecs = await embedder.embed_texts([live_chunk.content])
        live_pts = await store.upsert_version_points([live_chunk], live_vecs)

        jobs.jobs[bad_job_id] = IndexingJobRecord(
            id=bad_job_id,
            tenant_id=tid,
            collection_id=cid,
            job_type=IndexingJobType.INDEX_PATH,
            status=IndexingJobStatus.PENDING,
        )
        jobs.jobs[skip_job_id] = IndexingJobRecord(
            id=skip_job_id,
            tenant_id=tid,
            collection_id=cid,
            job_type=IndexingJobType.INDEX_PATH,
            status=IndexingJobStatus.PENDING,
        )

        # 1) Delayed DELETE_DOCUMENT (dg=0) after document re-ingested active must NOT delete live
        del_ev = EventEnvelope(
            event_type=OutboxEventType.DELETE_DOCUMENT,
            aggregate_type="document",
            aggregate_id=doc_id,
            tenant_id=tid,
            collection_id=cid,
            collection_generation=1,
            generation=0,
            idempotency_key="delayed-del-0",
        )
        # 2) NonRetryable event marks linked job FAILED + routes to DLQ
        bad_ev = EventEnvelope(
            event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
            aggregate_type="document",
            aggregate_id=doc_id,
            tenant_id=tid,
            collection_id=cid,
            collection_generation=1,
            generation=2,
            idempotency_key="bad-with-job",
            payload={"job_id": str(bad_job_id)},
        )
        # 3) Skipped stale cg=0/old version event completes linked job cleanly
        stale_col = col.model_copy(update={"active_generation": 2})
        stale_ev = EventEnvelope(
            event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
            aggregate_type="document",
            aggregate_id=doc_id,
            tenant_id=tid,
            collection_id=cid,
            collection_generation=1,
            generation=1,
            idempotency_key="stale-with-job",
            payload={"version_id": str(v1), "job_id": str(skip_job_id)},
        )
        # 4) Staging cg=2 while live col is active_generation=1 does NOT mark live v1 SUPERSEDED
        mig_ev = EventEnvelope(
            event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
            aggregate_type="document",
            aggregate_id=doc_id,
            tenant_id=tid,
            collection_id=cid,
            collection_generation=2,
            generation=2,
            idempotency_key="stage-cg2",
            payload={"version_id": str(v2)},
        )

        uow = _FakeUoW(documents=docs, versions=versions, chunks=chunks_repo, jobs=jobs)
        dlq_pub = _FakePublisher()
        consumer = _FakeConsumer(
            [
                [
                    ConsumedEvent(envelope=del_ev, topic="t", partition=0, offset=0),
                    ConsumedEvent(envelope=bad_ev, topic="t", partition=0, offset=1),
                    ConsumedEvent(envelope=mig_ev, topic="t", partition=0, offset=2),
                ]
            ]
        )

        async def _fake_col(_session: object, **_kwargs: object) -> CollectionRecord:
            return col

        async def _fake_claim(
            _session: object, *, job_id: UUID, **_kwargs: object
        ) -> IndexingJobRecord | None:
            return jobs.jobs.get(job_id)

        try:
            with (
                patch("ragforge.services.indexing_worker.get_collection", side_effect=_fake_col),
                patch("ragforge.services.indexing_worker.claim_job_by_id", side_effect=_fake_claim),
                patch(
                    "ragforge.services.indexing_worker.acquire_document_lock",
                    side_effect=_noop_lock,
                ),
            ):
                worker = DistributedIndexingWorker(
                    lambda: uow,  # type: ignore[arg-type]
                    consumer,
                    embedder,
                    store,
                    dlq_publisher=dlq_pub,
                )
                assert await worker.process_once() == 3
                # Live point preserved despite delayed delete(dg=0)
                assert await store.verify_points_exist(live_pts) is True
                # NonRetryable marked job FAILED
                assert any(jid == bad_job_id for jid, _ in jobs.failed_ids)
                # Staging cg=2 kept cg=1 v1 ACTIVE (not SUPERSEDED!)
                assert versions.versions[v1].status == DocumentVersionStatus.ACTIVE
                assert versions.versions[v2].status == DocumentVersionStatus.ACTIVE

            # Stale collection_generation skip marks linked job COMPLETED instead of PENDING
            async def _fake_col_v2(_session: object, **_kwargs: object) -> CollectionRecord:
                return stale_col

            with (
                patch("ragforge.services.indexing_worker.get_collection", side_effect=_fake_col_v2),
                patch("ragforge.services.indexing_worker.claim_job_by_id", side_effect=_fake_claim),
            ):
                consumer.batches.append(
                    [ConsumedEvent(envelope=stale_ev, topic="t", partition=0, offset=3)]
                )
                assert await worker.process_once() == 1
                assert skip_job_id in jobs.completed_ids
        finally:
            await store.close()

    def test_api_job_status_sanitizes_internal_error_message(self) -> None:
        reset_dependencies()
        tid, cid, job_id = uuid4(), uuid4(), uuid4()

        class _FailJobStub:
            async def get_job_status(
                self, tenant_id: UUID, job_id: UUID
            ) -> IndexingJobRecord | None:
                return IndexingJobRecord(
                    id=job_id,
                    tenant_id=tenant_id,
                    collection_id=cid,
                    job_type=IndexingJobType.INDEX_PATH,
                    status=IndexingJobStatus.FAILED,
                    target_path="docs/x.md",
                    attempts=3,
                    max_attempts=3,
                    error_message="ConnectionError: http://postgres:password@db-host:5432 failed",
                    created_at=datetime.now(UTC),
                )

        app = create_app(Settings())
        app.dependency_overrides[get_distributed_ingestion_service] = lambda: _FailJobStub()
        with TestClient(app) as client:
            res = client.get(f"/api/v1/jobs/{job_id}", params={"tenant_id": str(tid)})
            assert res.status_code == 200
            msg = res.json()["error_message"]
            assert msg is not None
            assert "password" not in msg
            assert "db-host" not in msg
            assert "5432" not in msg
