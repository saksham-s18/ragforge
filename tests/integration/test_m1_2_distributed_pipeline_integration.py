"""Live integration tests for RAGForge M1.2 (PostgreSQL 16 + Kafka + FastEmbed + Qdrant)."""

import asyncio
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from qdrant_client import AsyncQdrantClient

from ragforge.adapters.embeddings import DeterministicEmbeddingProvider, FastEmbedProvider
from ragforge.adapters.kafka import (
    KafkaEventConsumer,
    KafkaEventPublisher,
    ensure_kafka_topics,
)
from ragforge.adapters.postgres import (
    PostgresUnitOfWork,
    check_postgres_health,
    create_postgres_engine,
    create_session_factory,
)
from ragforge.adapters.vector_stores.qdrant import QdrantVectorStore, generate_qdrant_point_id
from ragforge.core.config import Settings
from ragforge.core.metrics import PipelineMetrics
from ragforge.domain.enums import (
    DocumentLifecycleStatus,
    IndexingJobStatus,
    MimeType,
    OutboxEventStatus,
)
from ragforge.ports.messaging import BaseEventPublisher
from ragforge.services.distributed_ingestion import DistributedIngestionService
from ragforge.services.indexing_worker import DistributedIndexingWorker
from ragforge.services.outbox_publisher import OutboxPublisher
from ragforge.services.reconciliation import QdrantReconciliationService

pytestmark = pytest.mark.integration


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


def _kafka_bootstrap() -> str:
    return (
        os.environ.get("RAGFORGE_TEST_KAFKA_BOOTSTRAP_SERVERS")
        or os.environ.get("RAGFORGE_KAFKA_BOOTSTRAP_SERVERS")
        or "localhost:19092"
    )


async def _ensure_pg_ready(db_url: str) -> None:
    engine = create_postgres_engine(database_url=db_url)
    try:
        healthy = await check_postgres_health(engine)
        if not healthy:
            pytest.skip(f"PostgreSQL unavailable at {db_url}")
    except Exception as exc:
        pytest.skip(f"PostgreSQL unavailable at {db_url}: {exc}")
    finally:
        await engine.dispose()

    repo_root = Path(__file__).resolve().parents[2]
    cfg = Config(str(repo_root / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    await asyncio.to_thread(command.downgrade, cfg, "base")
    await asyncio.to_thread(command.upgrade, cfg, "head")


async def _ensure_qdrant_ready(qdrant_url: str) -> AsyncQdrantClient:
    client = AsyncQdrantClient(url=qdrant_url, check_compatibility=False, timeout=5.0)
    try:
        await client.get_collections()
        return client
    except Exception as exc:
        await client.close()
        pytest.skip(f"Qdrant unavailable at {qdrant_url}: {exc}")
        raise


async def _ensure_kafka_ready(bootstrap: str, topics: list[str]) -> None:
    try:
        await ensure_kafka_topics(
            bootstrap,
            topics,
            num_partitions=2,
            replication_factor=1,
            client_id=f"ragforge-it-{uuid4().hex[:6]}",
        )
    except Exception as exc:
        pytest.skip(f"Kafka unavailable at {bootstrap}: {exc}")


async def _drain_outbox_to_kafka(
    outbox: OutboxPublisher,
    publisher: KafkaEventPublisher,
    *,
    max_rounds: int = 10,
) -> int:
    total = 0
    await publisher.start()
    try:
        for _ in range(max_rounds):
            published = await outbox.publish_once()
            total += published
            if published == 0:
                break
        return total
    finally:
        await publisher.stop()


async def _drain_worker_from_kafka(
    worker: DistributedIndexingWorker,
    consumer: KafkaEventConsumer,
    dlq_pub: KafkaEventPublisher,
    *,
    expected_min: int = 1,
    timeout_seconds: float = 15.0,
) -> int:
    total = 0
    await consumer.start()
    await dlq_pub.start()
    deadline = asyncio.get_running_loop().time() + timeout_seconds
    try:
        while asyncio.get_running_loop().time() < deadline:
            handled = await worker.process_once()
            total += handled
            if total >= expected_min:
                # One extra short poll check to catch immediate queued items cleanly
                extra = await worker.process_once()
                total += extra
                if extra == 0:
                    break
        return total
    finally:
        await consumer.stop()
        await dlq_pub.stop()


@pytest.mark.asyncio
async def test_m1_2_end_to_end_postgres_kafka_fastembed_qdrant_searchability() -> None:
    """E2E live test: PG ACID ingest -> Outbox -> Kafka -> FastEmbed 384d -> Qdrant query."""
    db_url = _pg_url()
    qdrant_url = _qdrant_url()
    kafka_bootstrap = _kafka_bootstrap()
    run_id = uuid4().hex[:8]
    topic = f"ragforge.it.events.{run_id}"
    dlq_topic = f"ragforge.it.dlq.{run_id}"
    col_name = f"it_m1_2_fastembed_{run_id}"

    await _ensure_pg_ready(db_url)
    qdrant_client = await _ensure_qdrant_ready(qdrant_url)
    await _ensure_kafka_ready(kafka_bootstrap, [topic, dlq_topic])

    engine = create_postgres_engine(Settings(database_url=db_url))
    session_factory = create_session_factory(engine)
    uow_factory = lambda: PostgresUnitOfWork(session_factory)  # noqa: E731
    embedder = FastEmbedProvider(model_name="BAAI/bge-small-en-v1.5", batch_size=16)
    assert embedder.dimension == 384

    store = QdrantVectorStore(client=qdrant_client, collection_name=col_name, dimension=384)
    metrics = PipelineMetrics()

    try:
        await store.init_collection()
        tenant_id = uuid4()
        collection_id = uuid4()
        ingest = DistributedIngestionService(uow_factory)

        r1 = await ingest.ingest_text_document(
            tenant_id=tenant_id,
            collection_id=collection_id,
            canonical_source_path="docs/postgres_outbox.md",
            content=(
                "PostgreSQL transactional outbox guarantees durable asynchronous indexing events "
                "using FOR UPDATE SKIP LOCKED and Kafka topic delivery."
            ),
            title="PostgreSQL Outbox",
            mime_type=MimeType.MARKDOWN,
            auto_provision=True,
            tenant_slug=f"t-{run_id}",
            collection_name=col_name,
            embedding_provider_name="fastembed",
            embedding_model=embedder.model_name,
            vector_dimension=384,
        )
        r2 = await ingest.ingest_text_document(
            tenant_id=tenant_id,
            collection_id=collection_id,
            canonical_source_path="docs/culinary_guide.md",
            content=(
                "Artisanal sourdough fermentation relies on lactobacillus cultures, hydration "
                "ratios, and stone hearth baking temperatures."
            ),
            title="Sourdough Guide",
            mime_type=MimeType.MARKDOWN,
            auto_provision=True,
            tenant_slug=f"t-{run_id}",
            collection_name=col_name,
            embedding_provider_name="fastembed",
            embedding_model=embedder.model_name,
            vector_dimension=384,
        )
        assert r1.job_id is not None and r2.job_id is not None

        # Before outbox runs, Qdrant contains 0 points for this tenant
        assert await store.list_point_identities(tenant_id=tenant_id) == []

        kafka_pub = KafkaEventPublisher(kafka_bootstrap, client_id=f"it-pub-{run_id}")
        outbox_pub = OutboxPublisher(
            uow_factory,
            kafka_pub,
            topic=topic,
            dlq_topic=dlq_topic,
            metrics=metrics,
        )
        published = await _drain_outbox_to_kafka(outbox_pub, kafka_pub)
        assert published == 2

        kafka_con = KafkaEventConsumer(
            kafka_bootstrap,
            topics=[topic],
            group_id=f"it-grp-{run_id}",
            client_id=f"it-con-{run_id}",
        )
        dlq_pub = KafkaEventPublisher(kafka_bootstrap, client_id=f"it-dlq-{run_id}")
        worker = DistributedIndexingWorker(
            uow_factory,
            kafka_con,
            embedder,
            store,
            dlq_publisher=dlq_pub,
            dlq_topic=dlq_topic,
            metrics=metrics,
        )
        handled = await _drain_worker_from_kafka(worker, kafka_con, dlq_pub, expected_min=2)
        assert handled >= 2

        # Verify PG job and document statuses became COMPLETED / ACTIVE
        async with uow_factory() as uow:
            j1 = await uow.jobs.get_by_id(tenant_id, r1.job_id)
            j2 = await uow.jobs.get_by_id(tenant_id, r2.job_id)
            d1 = await uow.documents.get_by_id(tenant_id, collection_id, r1.document_id)
            assert j1 is not None and j1.status == IndexingJobStatus.COMPLETED
            assert j2 is not None and j2.status == IndexingJobStatus.COMPLETED
            assert d1 is not None and d1.status == DocumentLifecycleStatus.ACTIVE
            assert d1.active_generation == 1

        # Verify live Qdrant semantic searchability & with_vectors=False
        q_vec = (await embedder.embed_texts(["How does PostgreSQL transactional outbox work?"]))[0]
        hits = await store.search_tenant_generation(
            q_vec,
            tenant_id=tenant_id,
            collection_id=collection_id,
            collection_generation=1,
            top_k=2,
        )
        assert len(hits) == 2
        assert hits[0].chunk.document_id == r1.document_id
        assert hits[0].chunk.dense_vector is None

        # Cross-tenant isolation check: foreign tenant gets 0 hits
        other_hits = await store.search_tenant_generation(
            q_vec,
            tenant_id=uuid4(),
            collection_id=collection_id,
            collection_generation=1,
            top_k=5,
        )
        assert other_hits == []

        snap = metrics.snapshot()
        print(f"\n[LIVE M1.2 METRICS] {snap}")
        assert snap["published_events_total"] == 2
        assert snap["consumed_events_total"] >= 2
        assert snap["embedding_latency"]["count"] >= 2
        assert snap["qdrant_upsert_latency"]["count"] >= 2
    finally:
        await qdrant_client.delete_collection(col_name)
        await store.close()
        await engine.dispose()


@pytest.mark.asyncio
async def test_m1_2_duplicate_delivery_lease_expiry_dlq_replay_and_shutdown() -> None:
    """Verify idempotent duplicate handling, lease reclamation, DLQ replay, and graceful stop."""
    db_url = _pg_url()
    qdrant_url = _qdrant_url()
    kafka_bootstrap = _kafka_bootstrap()
    run_id = uuid4().hex[:8]
    topic = f"ragforge.it.dup.{run_id}"
    dlq_topic = f"ragforge.it.dupdlq.{run_id}"
    col_name = f"it_m1_2_resilience_{run_id}"

    await _ensure_pg_ready(db_url)
    qdrant_client = await _ensure_qdrant_ready(qdrant_url)
    await _ensure_kafka_ready(kafka_bootstrap, [topic, dlq_topic])

    engine = create_postgres_engine(Settings(database_url=db_url))
    session_factory = create_session_factory(engine)
    uow_factory = lambda: PostgresUnitOfWork(session_factory)  # noqa: E731
    embedder = DeterministicEmbeddingProvider(dimension=16)
    store = QdrantVectorStore(client=qdrant_client, collection_name=col_name, dimension=16)

    try:
        await store.init_collection()
        tenant_id = uuid4()
        collection_id = uuid4()
        ingest = DistributedIngestionService(uow_factory)

        receipt = await ingest.ingest_text_document(
            tenant_id=tenant_id,
            collection_id=collection_id,
            canonical_source_path="docs/resilience.md",
            content="Idempotent crash replay and dead-letter recovery test document.",
            auto_provision=True,
            tenant_slug=f"tr-{run_id}",
            collection_name=col_name,
            vector_dimension=16,
        )
        assert receipt.event_id is not None

        # 1) Lease expiration: claim with expired lease in PG, second worker reclaims cleanly
        async with uow_factory() as uow:
            await uow.outbox.claim_pending(
                worker_id="crashed-worker",
                limit=10,
                lease_until=datetime.now(UTC) - timedelta(seconds=5),
                now=datetime.now(UTC),
            )
            await uow.commit()

        # 2) Broker outage pushes event to dead_letter when max_attempts reached
        async with uow_factory() as uow:
            from sqlalchemy import update

            from ragforge.adapters.postgres.models import OutboxEventORM

            await uow.session.execute(
                update(OutboxEventORM)
                .where(OutboxEventORM.event_id == receipt.event_id)
                .values(max_attempts=2)
            )
            await uow.commit()

        class _DownPublisher(BaseEventPublisher):
            async def start(self) -> None:
                return None

            async def publish(self, t: str, event: object) -> None:
                raise RuntimeError("simulated Kafka unavailability")

            async def stop(self) -> None:
                return None

        dead_outbox = OutboxPublisher(
            uow_factory,
            _DownPublisher(),
            topic=topic,
            dlq_topic=dlq_topic,
            retry_base_seconds=0.05,
            retry_max_seconds=0.05,
        )
        assert await dead_outbox.publish_once() == 0
        async with uow_factory() as uow:
            ev = await uow.outbox.get_by_id(tenant_id, receipt.event_id)
            assert ev is not None and ev.status == OutboxEventStatus.DEAD_LETTER

        # 3) Manual dead-letter replay resets status to PENDING -> real Kafka publish succeeds
        assert await ingest.replay_dead_letter(tenant_id, receipt.event_id) is True
        kafka_pub = KafkaEventPublisher(kafka_bootstrap, client_id=f"it-rep-{run_id}")
        live_outbox = OutboxPublisher(uow_factory, kafka_pub, topic=topic, dlq_topic=dlq_topic)
        assert await _drain_outbox_to_kafka(live_outbox, kafka_pub) == 1

        # 4) Duplicate publication to Kafka -> worker processes both deliveries idempotently
        async with uow_factory() as uow:
            re_ev = await uow.outbox.get_by_id(tenant_id, receipt.event_id)
            assert re_ev is not None
        await kafka_pub.start()
        try:
            await kafka_pub.publish(topic, re_ev.envelope)
        finally:
            await kafka_pub.stop()

        # Simulate consumer #1 crash before commit (different group_id reads same offset 0 twice)
        c_a = KafkaEventConsumer(kafka_bootstrap, topics=[topic], group_id=f"it-crash-a-{run_id}")
        c_b = KafkaEventConsumer(kafka_bootstrap, topics=[topic], group_id=f"it-crash-b-{run_id}")
        dlq_pub = KafkaEventPublisher(kafka_bootstrap, client_id=f"it-dlq2-{run_id}")
        worker_a = DistributedIndexingWorker(
            uow_factory, c_a, embedder, store, dlq_publisher=dlq_pub, dlq_topic=dlq_topic
        )
        worker_b = DistributedIndexingWorker(
            uow_factory, c_b, embedder, store, dlq_publisher=dlq_pub, dlq_topic=dlq_topic
        )
        assert await _drain_worker_from_kafka(worker_a, c_a, dlq_pub, expected_min=2) >= 2
        assert await _drain_worker_from_kafka(worker_b, c_b, dlq_pub, expected_min=2) >= 2

        pts = await store.list_point_identities(tenant_id=tenant_id, collection_id=collection_id)
        assert len(pts) == 1

        # 5) Graceful stop verification for run(stop_event)
        stop_ev = asyncio.Event()
        stop_ev.set()
        await live_outbox.run(stop_event=stop_ev)
        await worker_a.run(stop_event=stop_ev)
    finally:
        await qdrant_client.delete_collection(col_name)
        await store.close()
        await engine.dispose()


@pytest.mark.asyncio
async def test_m1_2_collection_migration_stale_cleanup_and_reconciliation() -> None:
    """Verify doc update cleanup, collection cg=1->cg=2 migration, and live Qdrant repair."""
    db_url = _pg_url()
    qdrant_url = _qdrant_url()
    kafka_bootstrap = _kafka_bootstrap()
    run_id = uuid4().hex[:8]
    topic = f"ragforge.it.mig.{run_id}"
    dlq_topic = f"ragforge.it.migdlq.{run_id}"
    col_name = f"it_m1_2_mig_{run_id}"

    await _ensure_pg_ready(db_url)
    qdrant_client = await _ensure_qdrant_ready(qdrant_url)
    await _ensure_kafka_ready(kafka_bootstrap, [topic, dlq_topic])

    engine = create_postgres_engine(Settings(database_url=db_url))
    session_factory = create_session_factory(engine)
    uow_factory = lambda: PostgresUnitOfWork(session_factory)  # noqa: E731
    embedder = DeterministicEmbeddingProvider(dimension=16)
    store = QdrantVectorStore(client=qdrant_client, collection_name=col_name, dimension=16)

    try:
        await store.init_collection()
        tenant_id = uuid4()
        collection_id = uuid4()
        ingest = DistributedIngestionService(uow_factory)
        kafka_pub = KafkaEventPublisher(kafka_bootstrap, client_id=f"it-mpub-{run_id}")
        outbox = OutboxPublisher(uow_factory, kafka_pub, topic=topic, dlq_topic=dlq_topic)
        kafka_con = KafkaEventConsumer(
            kafka_bootstrap, topics=[topic], group_id=f"it-mgrp-{run_id}"
        )
        dlq_pub = KafkaEventPublisher(kafka_bootstrap, client_id=f"it-mdlq-{run_id}")
        worker = DistributedIndexingWorker(
            uow_factory, kafka_con, embedder, store, dlq_publisher=dlq_pub, dlq_topic=dlq_topic
        )

        # Ingest v1 (cg=1, dg=1) and v2 update (cg=1, dg=2)
        await ingest.ingest_text_document(
            tenant_id=tenant_id,
            collection_id=collection_id,
            canonical_source_path="docs/mig.md",
            content="Migration initial generation one.",
            auto_provision=True,
            tenant_slug=f"tm-{run_id}",
            collection_name=col_name,
            vector_dimension=16,
        )
        assert await _drain_outbox_to_kafka(outbox, kafka_pub) == 1
        assert await _drain_worker_from_kafka(worker, kafka_con, dlq_pub, expected_min=1) >= 1

        await ingest.ingest_text_document(
            tenant_id=tenant_id,
            collection_id=collection_id,
            canonical_source_path="docs/mig.md",
            content="Migration updated generation two.",
            auto_provision=False,
            vector_dimension=16,
        )
        assert await _drain_outbox_to_kafka(outbox, kafka_pub) == 1
        assert await _drain_worker_from_kafka(worker, kafka_con, dlq_pub, expected_min=1) >= 1

        # Stale dg=1 cleaned -> only dg=2 exists in Qdrant
        pts_after_v2 = await store.list_point_identities(
            tenant_id=tenant_id, collection_id=collection_id
        )
        assert len(pts_after_v2) == 1
        assert pts_after_v2[0][1]["collection_generation"] == 1
        assert pts_after_v2[0][1]["document_generation"] == 2

        # Verify concurrent updates to the same document serialize via acquire_document_lock
        con_a, con_b = await asyncio.gather(
            ingest.ingest_text_document(
                tenant_id=tenant_id,
                collection_id=collection_id,
                canonical_source_path="docs/concurrent.md",
                content="Concurrent update alpha.",
                vector_dimension=16,
            ),
            ingest.ingest_text_document(
                tenant_id=tenant_id,
                collection_id=collection_id,
                canonical_source_path="docs/concurrent.md",
                content="Concurrent update beta.",
                vector_dimension=16,
            ),
        )
        assert {con_a.document_generation, con_b.document_generation} == {1, 2}
        assert await _drain_outbox_to_kafka(outbox, kafka_pub) == 2
        assert await _drain_worker_from_kafka(worker, kafka_con, dlq_pub, expected_min=2) >= 2

        # Collection migration: cg=1 -> cg=2 automatically stages existing active docs
        mig_receipts = await ingest.start_collection_migration(
            tenant_id=tenant_id,
            collection_id=collection_id,
            target_embedding_provider="deterministic",
            target_embedding_model="deterministic-16",
            target_vector_dimension=16,
        )
        assert len(mig_receipts) == 2
        assert all(r.collection_generation == 2 and r.status == "staged" for r in mig_receipts)

        # Concurrent document update DURING migration stages BOTH cg=1 and cg=2 atomically
        concurrent_mig_receipt = await ingest.ingest_text_document(
            tenant_id=tenant_id,
            collection_id=collection_id,
            canonical_source_path="docs/mig.md",
            content="Concurrent update during migration epoch.",
            vector_dimension=16,
        )
        assert concurrent_mig_receipt.collection_generation == 1

        # Drain all outbox + worker events (cg=2 migration + cg=1 update + cg=2 auto-staged)
        await _drain_outbox_to_kafka(outbox, kafka_pub)
        await _drain_worker_from_kafka(worker, kafka_con, dlq_pub, expected_min=3)

        pts_dual_epoch = await store.list_point_identities(
            tenant_id=tenant_id, collection_id=collection_id
        )
        assert {pt[1]["collection_generation"] for pt in pts_dual_epoch} == {1, 2}

        # Cutover promotes cg=2 (including concurrent update content) & cleans cg=1
        assert (
            await ingest.finalize_collection_migration(
                tenant_id=tenant_id,
                collection_id=collection_id,
                expected_generation=1,
                target_generation=2,
            )
            is True
        )
        assert await _drain_outbox_to_kafka(outbox, kafka_pub) == 1
        assert await _drain_worker_from_kafka(worker, kafka_con, dlq_pub, expected_min=1) >= 1

        pts_after_mig = await store.list_point_identities(
            tenant_id=tenant_id, collection_id=collection_id
        )
        assert len(pts_after_mig) == 2
        assert all(pt[1]["collection_generation"] == 2 for pt in pts_after_mig)
        mig_point = next(
            pt for pt in pts_after_mig if "Concurrent update during migration" in pt[1]["content"]
        )

        # Live Qdrant reconciliation: delete real point + add orphan -> inspect & repair
        real_pid = mig_point[0]
        await store.delete_point_ids([real_pid])
        orphan_id = uuid4()
        orphan_doc_id = uuid4()
        qvec = (await embedder.embed_texts(["orphan drift"]))[0]
        from qdrant_client.models import PointStruct

        orphan_pid = generate_qdrant_point_id(
            tenant_id=tenant_id,
            collection_id=collection_id,
            document_id=orphan_doc_id,
            collection_generation=2,
            document_generation=1,
            chunk_id=orphan_id,
        )
        await qdrant_client.upsert(
            collection_name=col_name,
            points=[
                PointStruct(
                    id=str(orphan_pid),
                    vector=qvec,
                    payload={
                        "tenant_id": str(tenant_id),
                        "collection_id": str(collection_id),
                        "document_id": str(orphan_doc_id),
                        "chunk_id": str(orphan_id),
                        "collection_generation": 2,
                        "document_generation": 1,
                        "content": "Orphan chunk",
                    },
                )
            ],
        )

        recon = QdrantReconciliationService(uow_factory, store, embedding_provider=embedder)
        drift = await recon.reconcile_collection(tenant_id, collection_id, repair=False)
        assert drift.missing_point_ids == [real_pid]
        assert drift.orphaned_point_ids == [orphan_pid]

        repaired = await recon.reconcile_collection(tenant_id, collection_id, repair=True)
        assert repaired.repaired_missing == 1
        assert repaired.repaired_deleted == 1

        clean = await recon.reconcile_collection(tenant_id, collection_id, repair=False)
        assert clean.total_discrepancies == 0
    finally:
        await qdrant_client.delete_collection(col_name)
        await store.close()
        await engine.dispose()
