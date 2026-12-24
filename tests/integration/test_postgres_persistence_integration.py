import asyncio
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from alembic import command
from alembic.config import Config
from sqlalchemy import inspect as sa_inspect
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

from ragforge.adapters.postgres import (
    PostgresIntegrityError,
    PostgresUnitOfWork,
    check_postgres_health,
    create_postgres_engine,
    create_session_factory,
    ensure_tenant_and_collection,
)
from ragforge.core.config import Settings
from ragforge.domain.enums import (
    DocumentLifecycleStatus,
    DocumentVersionStatus,
    IndexingJobStatus,
    IndexingJobType,
    MimeType,
    OutboxEventType,
)
from ragforge.domain.models import (
    ChunkMetadata,
    DocumentVersionRecord,
    EventEnvelope,
    IndexingJobRecord,
    OutboxEventRecord,
    StoredChunkRecord,
    StoredDocumentRecord,
)

pytestmark = pytest.mark.integration

_DEFAULT_TEST_PG_URL = "postgresql+asyncpg://postgres:postgres@localhost:5432/ragforge"


def _resolve_test_db_url() -> str:
    return (
        os.environ.get("RAGFORGE_TEST_DATABASE_URL")
        or os.environ.get("RAGFORGE_DATABASE_URL")
        or _DEFAULT_TEST_PG_URL
    )


async def _ensure_migrated_clean_schema(db_url: str) -> AsyncEngine:
    repo_root = Path(__file__).resolve().parents[2]
    cfg = Config(str(repo_root / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)

    engine = create_postgres_engine(database_url=db_url, pool_size=5, max_overflow=5)
    try:
        if not await check_postgres_health(engine):
            pytest.skip("PostgreSQL health probe failed")
    except Exception as exc:
        await engine.dispose()
        pytest.skip(f"PostgreSQL 16 integration server unavailable: {exc}")

    # Run downgrade(base) -> upgrade(head) in worker threads because Alembic env uses asyncio.run
    await asyncio.to_thread(command.downgrade, cfg, "base")
    await asyncio.to_thread(command.upgrade, cfg, "head")
    return engine


@pytest_asyncio.fixture
async def pg_engine() -> AsyncEngine:  # type: ignore[misc]
    db_url = _resolve_test_db_url()
    engine = await _ensure_migrated_clean_schema(db_url)
    try:
        yield engine
    finally:
        await engine.dispose()


async def _seed_tenant_collection(
    engine: AsyncEngine,
    *,
    slug_suffix: str,
    collection_name: str,
) -> tuple[UUID, UUID]:
    tenant_id = uuid4()
    collection_id = uuid4()
    sf = create_session_factory(engine)
    async with sf() as session:
        await ensure_tenant_and_collection(
            session,
            tenant_id=tenant_id,
            tenant_slug=f"tenant-{slug_suffix}-{tenant_id.hex[:6]}",
            tenant_name=f"Tenant {slug_suffix}",
            collection_id=collection_id,
            collection_name=collection_name,
            qdrant_collection=f"qdrant_{slug_suffix}",
            embedding_provider="deterministic",
            embedding_model="deterministic-64",
            vector_dimension=64,
        )
        await session.commit()
    return tenant_id, collection_id


@pytest.mark.asyncio
async def test_alembic_upgrade_downgrade_and_schema_structure(pg_engine: AsyncEngine) -> None:
    """Verify Alembic head revision, downgrade(base), re-upgrade(head), and schema metadata."""
    db_url = _resolve_test_db_url()
    repo_root = Path(__file__).resolve().parents[2]
    cfg = Config(str(repo_root / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)

    async with pg_engine.connect() as conn:
        alembic_rev = (
            await conn.execute(text("SELECT version_num FROM alembic_version"))
        ).scalar_one()
        assert alembic_rev == "20261223_0008"

        table_names = await conn.run_sync(
            lambda sync_conn: set(sa_inspect(sync_conn).get_table_names())
        )
        assert {
            "alembic_version",
            "tenants",
            "collections",
            "documents",
            "document_versions",
            "chunks",
            "indexing_jobs",
            "outbox_events",
            "api_credentials",
            "api_credential_events",
            "embedding_spaces",
            "collection_generation_spaces",
            "embedding_migrations",
        }.issubset(table_names)
        assert "schema_migrations" not in table_names

    # Downgrade to base drops application tables cleanly, then re-upgrade restores head
    await asyncio.to_thread(command.downgrade, cfg, "base")
    async with pg_engine.connect() as conn:
        remaining = await conn.run_sync(
            lambda sync_conn: set(sa_inspect(sync_conn).get_table_names())
        )
        assert "documents" not in remaining
        assert "outbox_events" not in remaining
        assert "api_credentials" not in remaining
        assert "api_credential_events" not in remaining
        assert "embedding_spaces" not in remaining
        assert "collection_generation_spaces" not in remaining
        assert "embedding_migrations" not in remaining

    await asyncio.to_thread(command.upgrade, cfg, "head")
    assert await check_postgres_health(pg_engine) is True


@pytest.mark.asyncio
async def test_document_version_chunk_fts_and_tenant_isolation(pg_engine: AsyncEngine) -> None:
    """Verify full document/version/chunk CRUD, FTS TSVECTOR generation, and tenant isolation."""
    tenant_a, col_a = await _seed_tenant_collection(
        pg_engine, slug_suffix="a", collection_name="docs_a"
    )
    tenant_b, col_b = await _seed_tenant_collection(
        pg_engine, slug_suffix="b", collection_name="docs_b"
    )

    sf = create_session_factory(pg_engine)
    doc_id = uuid4()
    v1_id = uuid4()
    v2_id = uuid4()

    # Transaction 1: Create document + version 1 + chunks + outbox event
    async with PostgresUnitOfWork(sf) as uow:
        doc = StoredDocumentRecord(
            id=doc_id,
            tenant_id=tenant_a,
            collection_id=col_a,
            canonical_source_path="guides/postgres.md",
            title="postgres.md",
            mime_type=MimeType.MARKDOWN,
            metadata={"env": "prod", "tags": ["db", "pg16"]},
        )
        saved_doc = await uow.documents.upsert(doc)
        assert saved_doc.active_generation == 0

        v1 = await uow.versions.create(
            DocumentVersionRecord(
                id=v1_id,
                tenant_id=tenant_a,
                collection_id=col_a,
                document_id=doc_id,
                generation=1,
                content_hash="sha256:v1",
                indexing_fingerprint="fp:v1",
                chunk_count=2,
                status=DocumentVersionStatus.STAGED,
                metadata={"embedding_model": "BAAI/bge-small-en-v1.5"},
            )
        )
        assert v1.generation == 1

        c1 = StoredChunkRecord(
            tenant_id=tenant_a,
            collection_id=col_a,
            document_id=doc_id,
            version_id=v1_id,
            generation=1,
            chunk_index=0,
            content="PostgreSQL MVCC and transactional outbox ensure durable writes.",
            content_hash="ch:1",
            token_count=9,
            metadata=ChunkMetadata(
                page_number=1,
                section_header="Durability Architecture",
                start_char_idx=0,
                end_char_idx=62,
                extra={"lang": "en"},
            ),
        )
        c2 = StoredChunkRecord(
            tenant_id=tenant_a,
            collection_id=col_a,
            document_id=doc_id,
            version_id=v1_id,
            generation=1,
            chunk_index=1,
            content="Qdrant stores derived dense vectors without authoritative state.",
            content_hash="ch:2",
            token_count=8,
        )
        await uow.chunks.upsert_version_chunks([c1, c2])

        activated = await uow.versions.mark_status(
            tenant_a, v1_id, DocumentVersionStatus.ACTIVE, activated_at=datetime.now(UTC)
        )
        assert activated is True
        doc_updated = await uow.documents.mark_status(
            tenant_a,
            col_a,
            doc_id,
            DocumentLifecycleStatus.ACTIVE,
            active_generation=1,
            current_version_id=v1_id,
            expected_status=DocumentLifecycleStatus.ACTIVE,
        )
        assert doc_updated is True
        await uow.commit()

    # Verify PostgreSQL GENERATED ALWAYS AS search_tsv matches FTS query + tenant isolation
    async with pg_engine.connect() as conn:
        fts_hits = (
            (
                await conn.execute(
                    text(
                        "SELECT id FROM chunks WHERE tenant_id = :tid "
                        "AND search_tsv @@ plainto_tsquery('english', 'durability outbox')"
                    ),
                    {"tid": tenant_a},
                )
            )
            .scalars()
            .all()
        )
        assert len(fts_hits) == 1

    async with PostgresUnitOfWork(sf) as uow:
        # Tenant B cannot read, count, or soft-delete Tenant A's document/version/chunks
        assert await uow.documents.get_by_id(tenant_b, col_b, doc_id) is None
        assert await uow.documents.get_by_id(tenant_b, col_a, doc_id) is None
        assert await uow.versions.get_by_id(tenant_b, v1_id) is None
        assert await uow.chunks.list_by_version(tenant_b, v1_id) == []
        assert await uow.chunks.count_active(tenant_b, col_b) == 0
        assert await uow.documents.soft_delete(tenant_b, col_a, doc_id, datetime.now(UTC)) is False

        # Tenant A active chunk count matches v1 (2)
        assert await uow.chunks.count_active(tenant_a, col_a) == 2

        # Upgrade to generation 2, supersede gen 1, delete stale chunks
        await uow.versions.create(
            DocumentVersionRecord(
                id=v2_id,
                tenant_id=tenant_a,
                collection_id=col_a,
                document_id=doc_id,
                generation=2,
                content_hash="sha256:v2",
                indexing_fingerprint="fp:v2",
                chunk_count=1,
                status=DocumentVersionStatus.ACTIVE,
                activated_at=datetime.now(UTC),
            )
        )
        await uow.chunks.upsert_version_chunks(
            [
                StoredChunkRecord(
                    tenant_id=tenant_a,
                    collection_id=col_a,
                    document_id=doc_id,
                    version_id=v2_id,
                    generation=2,
                    chunk_index=0,
                    content="Generation 2 replacement text.",
                    content_hash="ch:v2_0",
                    token_count=4,
                )
            ]
        )
        assert (
            await uow.versions.supersede_prior_versions(tenant_a, doc_id, active_generation=2) == 1
        )
        assert (
            await uow.documents.mark_status(
                tenant_a,
                col_a,
                doc_id,
                DocumentLifecycleStatus.ACTIVE,
                active_generation=2,
                current_version_id=v2_id,
            )
            is True
        )
        assert await uow.chunks.delete_stale_generations(tenant_a, doc_id, active_generation=2) == 2
        assert await uow.chunks.count_active(tenant_a, col_a) == 1
        await uow.commit()

    # Cross-tenant composite FK violation must raise PostgresIntegrityError and roll back cleanly
    with pytest.raises(PostgresIntegrityError):
        async with PostgresUnitOfWork(sf) as uow:
            await uow.documents.upsert(
                StoredDocumentRecord(
                    tenant_id=tenant_b,
                    collection_id=col_a,  # belongs to tenant_a!
                    canonical_source_path="evil.md",
                    title="evil.md",
                    mime_type=MimeType.MARKDOWN,
                )
            )
            await uow.commit()


@pytest.mark.asyncio
async def test_unit_of_work_rollback_prevents_partial_persistence(pg_engine: AsyncEngine) -> None:
    """Verify Unit of Work rollback discards writes across documents, versions, and outbox."""
    tenant_id, col_id = await _seed_tenant_collection(
        pg_engine, slug_suffix="uow", collection_name="uow_col"
    )
    sf = create_session_factory(pg_engine)
    doc_id = uuid4()

    with pytest.raises(RuntimeError, match="abort tx"):
        async with PostgresUnitOfWork(sf) as uow:
            await uow.documents.upsert(
                StoredDocumentRecord(
                    id=doc_id,
                    tenant_id=tenant_id,
                    collection_id=col_id,
                    canonical_source_path="rollback.txt",
                    title="rollback.txt",
                    mime_type=MimeType.TXT,
                )
            )
            await uow.outbox.append(
                OutboxEventRecord(
                    envelope=EventEnvelope(
                        event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
                        aggregate_type="document",
                        aggregate_id=doc_id,
                        tenant_id=tenant_id,
                        collection_id=col_id,
                        generation=1,
                        idempotency_key=f"rb:{doc_id}:1",
                    )
                )
            )
            raise RuntimeError("abort tx")

    async with PostgresUnitOfWork(sf) as uow:
        assert await uow.documents.get_by_id(tenant_id, col_id, doc_id) is None
        claimed = await uow.outbox.claim_pending(
            "w1",
            limit=10,
            lease_until=datetime.now(UTC) + timedelta(seconds=30),
            now=datetime.now(UTC),
        )
        assert claimed == []


@pytest.mark.asyncio
async def test_concurrent_job_claims_and_lease_fencing(pg_engine: AsyncEngine) -> None:
    """Verify single-runner invariant, SKIP LOCKED concurrency, and stale-worker fencing."""
    tenant_a, col_a = await _seed_tenant_collection(
        pg_engine, slug_suffix="ja", collection_name="jobs_a"
    )
    tenant_b, col_b = await _seed_tenant_collection(
        pg_engine, slug_suffix="jb", collection_name="jobs_b"
    )
    sf = create_session_factory(pg_engine)

    job_a1 = IndexingJobRecord(
        tenant_id=tenant_a,
        collection_id=col_a,
        job_type=IndexingJobType.INDEX_PATH,
        idempotency_key="job-a1",
        target_path="/a1",
    )
    job_a2 = IndexingJobRecord(
        tenant_id=tenant_a,
        collection_id=col_a,
        job_type=IndexingJobType.INDEX_PATH,
        idempotency_key="job-a2",
        target_path="/a2",
    )
    job_b1 = IndexingJobRecord(
        tenant_id=tenant_b,
        collection_id=col_b,
        job_type=IndexingJobType.PRUNE,
        idempotency_key="job-b1",
    )

    async with PostgresUnitOfWork(sf) as uow:
        await uow.jobs.create(job_a1)
        await uow.jobs.create(job_a2)
        await uow.jobs.create(job_b1)
        await uow.commit()

    # Run 3 workers concurrently: col_a allows at most 1 RUNNING, col_b allows 1 RUNNING
    async def _claim(worker_name: str) -> IndexingJobRecord | None:
        now = datetime.now(UTC)
        async with PostgresUnitOfWork(sf) as uow:
            claimed = await uow.jobs.claim_next(
                worker_id=worker_name,
                lease_until=now + timedelta(seconds=60),
                now=now,
            )
            await uow.commit()
            return claimed

    claimed_jobs = [j for j in await asyncio.gather(_claim("w1"), _claim("w2"), _claim("w3")) if j]
    assert len(claimed_jobs) == 2
    claimed_collections = {j.collection_id for j in claimed_jobs}
    assert claimed_collections == {col_a, col_b}

    # Test lease expiration + stale worker fencing on col_a's job
    col_a_job = next(j for j in claimed_jobs if j.collection_id == col_a)
    stale_worker = col_a_job.locked_by
    assert stale_worker is not None

    # Force lease expiry via SQL timestamp and have a new worker claim it
    future_now = datetime.now(UTC) + timedelta(minutes=5)
    async with PostgresUnitOfWork(sf) as uow:
        reclaimed = await uow.jobs.claim_next(
            worker_id="worker-fresh",
            lease_until=future_now + timedelta(seconds=60),
            now=future_now,
        )
        await uow.commit()
    assert reclaimed is not None
    assert reclaimed.id == col_a_job.id
    assert reclaimed.locked_by == "worker-fresh"
    assert reclaimed.attempts == 2

    # Stale worker attempts to mark_completed or mark_failed -> MUST be rejected (False)
    async with PostgresUnitOfWork(sf) as uow:
        assert (
            await uow.jobs.mark_completed(
                col_a_job.id,
                worker_id=stale_worker,
                stats={"indexed": 1},
                completed_at=datetime.now(UTC),
            )
            is False
        )
        assert (
            await uow.jobs.mark_failed(
                col_a_job.id,
                worker_id=stale_worker,
                error_message="stale err",
                completed_at=datetime.now(UTC),
            )
            is False
        )
        # Current lease holder succeeds cleanly
        assert (
            await uow.jobs.mark_completed(
                col_a_job.id,
                worker_id="worker-fresh",
                stats={"indexed": 2},
                completed_at=future_now + timedelta(seconds=5),
            )
            is True
        )
        await uow.commit()


@pytest.mark.asyncio
async def test_outbox_concurrent_claims_retry_dead_letter_and_fencing(
    pg_engine: AsyncEngine,
) -> None:
    """Verify transactional outbox SKIP LOCKED claiming, lease fencing, retry, and dead-letter."""
    tenant_id, col_id = await _seed_tenant_collection(
        pg_engine, slug_suffix="ob", collection_name="outbox_col"
    )
    sf = create_session_factory(pg_engine)
    agg_id = uuid4()
    events = [
        OutboxEventRecord(
            envelope=EventEnvelope(
                event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
                aggregate_type="document",
                aggregate_id=agg_id,
                tenant_id=tenant_id,
                collection_id=col_id,
                generation=i,
                idempotency_key=f"ob:{agg_id}:{i}",
                payload={"gen": i, "meta": {"ok": True}},
            )
        )
        for i in range(1, 5)
    ]

    async with PostgresUnitOfWork(sf) as uow:
        for ev in events:
            saved = await uow.outbox.append(ev)
            assert saved.sequence_id is not None
        await uow.commit()

    now = datetime.now(UTC)
    lease = now + timedelta(seconds=30)

    async def _claim_batch(worker: str) -> list[OutboxEventRecord]:
        async with PostgresUnitOfWork(sf) as uow:
            batch = await uow.outbox.claim_pending(worker, limit=2, lease_until=lease, now=now)
            await uow.commit()
            return batch

    b1, b2 = await asyncio.gather(_claim_batch("ob-w1"), _claim_batch("ob-w2"))
    ids_1 = {e.envelope.event_id for e in b1}
    ids_2 = {e.envelope.event_id for e in b2}
    assert len(ids_1) == 2
    assert len(ids_2) == 2
    assert ids_1.isdisjoint(ids_2)

    target_ev = b1[0]
    other_ev = b1[1]

    # Wrong worker cannot mark_completed, schedule_retry, or mark_dead_letter
    async with PostgresUnitOfWork(sf) as uow:
        assert (
            await uow.outbox.mark_completed(
                target_ev.envelope.event_id,
                worker_id="ob-w2",
                processed_at=now + timedelta(seconds=1),
            )
            is False
        )
        assert (
            await uow.outbox.schedule_retry(
                target_ev.envelope.event_id,
                worker_id="ob-w2",
                error_message="wrong worker",
                next_attempt_at=now,
            )
            is False
        )
        # Valid worker schedules retry for target_ev and dead-letters other_ev
        assert (
            await uow.outbox.schedule_retry(
                target_ev.envelope.event_id,
                worker_id="ob-w1",
                error_message="transient qdrant timeout",
                next_attempt_at=now + timedelta(seconds=1),
            )
            is True
        )
        assert (
            await uow.outbox.mark_dead_letter(
                other_ev.envelope.event_id,
                worker_id="ob-w1",
                error_message="permanent failure",
                processed_at=now + timedelta(seconds=2),
            )
            is True
        )
        await uow.commit()

    # Retry time elapses -> target_ev can be reclaimed by ob-w2 and marked completed
    retry_now = now + timedelta(seconds=5)
    async with PostgresUnitOfWork(sf) as uow:
        reclaimed = await uow.outbox.claim_pending(
            "ob-w2",
            limit=5,
            lease_until=retry_now + timedelta(seconds=30),
            now=retry_now,
        )
        assert [e.envelope.event_id for e in reclaimed] == [target_ev.envelope.event_id]
        assert reclaimed[0].attempts == 2
        assert (
            await uow.outbox.mark_completed(
                target_ev.envelope.event_id,
                worker_id="ob-w2",
                processed_at=retry_now + timedelta(seconds=1),
            )
            is True
        )
        await uow.commit()

    settings = Settings(database_url=_resolve_test_db_url())
    assert settings.database_url is not None


@pytest.mark.asyncio
async def test_postgresql_uniqueness_and_single_running_job_constraints(
    pg_engine: AsyncEngine,
) -> None:
    """Verify unique constraints for document versions, outbox keys, and single running job."""
    tenant_id, col_id = await _seed_tenant_collection(
        pg_engine, slug_suffix="uniq", collection_name="uniq_col"
    )
    sf = create_session_factory(pg_engine)
    doc_id = uuid4()

    async with PostgresUnitOfWork(sf) as uow:
        await uow.documents.upsert(
            StoredDocumentRecord(
                id=doc_id,
                tenant_id=tenant_id,
                collection_id=col_id,
                canonical_source_path="docs/u.md",
                title="u.md",
                mime_type=MimeType.MARKDOWN,
            )
        )
        await uow.versions.create(
            DocumentVersionRecord(
                tenant_id=tenant_id,
                collection_id=col_id,
                document_id=doc_id,
                generation=1,
                content_hash="h1",
                indexing_fingerprint="fp1",
            )
        )
        await uow.outbox.append(
            OutboxEventRecord(
                envelope=EventEnvelope(
                    event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
                    aggregate_type="document",
                    aggregate_id=doc_id,
                    tenant_id=tenant_id,
                    collection_id=col_id,
                    generation=1,
                    idempotency_key="dup-key",
                )
            )
        )
        await uow.jobs.create(
            IndexingJobRecord(
                tenant_id=tenant_id,
                collection_id=col_id,
                job_type=IndexingJobType.INDEX_PATH,
                status=IndexingJobStatus.RUNNING,
                locked_by="w-owner",
                locked_until=datetime.now(UTC) + timedelta(seconds=60),
            )
        )
        await uow.commit()

    # Duplicate generation on same document rejected cleanly
    with pytest.raises(PostgresIntegrityError):
        async with PostgresUnitOfWork(sf) as uow:
            await uow.versions.create(
                DocumentVersionRecord(
                    tenant_id=tenant_id,
                    collection_id=col_id,
                    document_id=doc_id,
                    generation=1,
                    content_hash="h1-dup",
                    indexing_fingerprint="fp1",
                )
            )
            await uow.commit()

    # Duplicate outbox idempotency_key within tenant rejected cleanly
    with pytest.raises(PostgresIntegrityError):
        async with PostgresUnitOfWork(sf) as uow:
            await uow.outbox.append(
                OutboxEventRecord(
                    envelope=EventEnvelope(
                        event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
                        aggregate_type="document",
                        aggregate_id=doc_id,
                        tenant_id=tenant_id,
                        collection_id=col_id,
                        generation=2,
                        idempotency_key="dup-key",
                    )
                )
            )
            await uow.commit()

    # Second concurrent RUNNING job for same collection rejected by partial unique index
    with pytest.raises(PostgresIntegrityError):
        async with PostgresUnitOfWork(sf) as uow:
            await uow.jobs.create(
                IndexingJobRecord(
                    tenant_id=tenant_id,
                    collection_id=col_id,
                    job_type=IndexingJobType.PRUNE,
                    status=IndexingJobStatus.RUNNING,
                    locked_by="w-second",
                    locked_until=datetime.now(UTC) + timedelta(seconds=60),
                )
            )
            await uow.commit()


@pytest.mark.asyncio
async def test_outbox_restrict_and_cross_tenant_chunk_and_retry_boundaries(
    pg_engine: AsyncEngine,
) -> None:
    """Verify collection delete RESTRICT on outbox, cross-tenant upsert guard, and max_attempts."""
    tenant_a, col_a = await _seed_tenant_collection(
        pg_engine, slug_suffix="sec_a", collection_name="sec_col_a"
    )
    tenant_b, col_b = await _seed_tenant_collection(
        pg_engine, slug_suffix="sec_b", collection_name="sec_col_b"
    )
    sf = create_session_factory(pg_engine)
    doc_a = uuid4()
    ver_a = uuid4()
    chunk_a = uuid4()
    doc_b = uuid4()
    ver_b = uuid4()

    async with PostgresUnitOfWork(sf) as uow:
        await uow.documents.upsert(
            StoredDocumentRecord(
                id=doc_a,
                tenant_id=tenant_a,
                collection_id=col_a,
                canonical_source_path="secret.md",
                title="secret.md",
                mime_type=MimeType.MARKDOWN,
                active_generation=1,
            )
        )
        await uow.versions.create(
            DocumentVersionRecord(
                id=ver_a,
                tenant_id=tenant_a,
                collection_id=col_a,
                document_id=doc_a,
                generation=1,
                content_hash="ha",
                indexing_fingerprint="fpa",
                chunk_count=1,
                status=DocumentVersionStatus.ACTIVE,
            )
        )
        await uow.chunks.upsert_version_chunks(
            [
                StoredChunkRecord(
                    id=chunk_a,
                    tenant_id=tenant_a,
                    collection_id=col_a,
                    document_id=doc_a,
                    version_id=ver_a,
                    generation=1,
                    chunk_index=0,
                    content="Tenant A confidential text",
                    content_hash="cha",
                    token_count=4,
                )
            ]
        )
        await uow.outbox.append(
            OutboxEventRecord(
                envelope=EventEnvelope(
                    event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
                    aggregate_type="document",
                    aggregate_id=doc_a,
                    tenant_id=tenant_a,
                    collection_id=col_a,
                    generation=1,
                    idempotency_key=f"out:{doc_a}:1",
                )
            )
        )
        # Provision Tenant B's own doc/version for cross-tenant chunk ID attack test
        await uow.documents.upsert(
            StoredDocumentRecord(
                id=doc_b,
                tenant_id=tenant_b,
                collection_id=col_b,
                canonical_source_path="b.md",
                title="b.md",
                mime_type=MimeType.MARKDOWN,
            )
        )
        await uow.versions.create(
            DocumentVersionRecord(
                id=ver_b,
                tenant_id=tenant_b,
                collection_id=col_b,
                document_id=doc_b,
                generation=1,
                content_hash="hb",
                indexing_fingerprint="fpb",
            )
        )
        await uow.commit()

    # 1. Deleting a collection with pending outbox events must fail closed (RESTRICT)
    tenant_del, col_del = await _seed_tenant_collection(
        pg_engine, slug_suffix="del_out", collection_name="del_out_col"
    )
    async with PostgresUnitOfWork(sf) as uow:
        await uow.outbox.append(
            OutboxEventRecord(
                envelope=EventEnvelope(
                    event_type=OutboxEventType.DELETE_DOCUMENT,
                    aggregate_type="collection",
                    aggregate_id=col_del,
                    tenant_id=tenant_del,
                    collection_id=col_del,
                    generation=1,
                    idempotency_key=f"del:{col_del}",
                )
            )
        )
        await uow.commit()

    with pytest.raises(IntegrityError, match="fk_outbox_events_tenant_collection"):
        async with PostgresUnitOfWork(sf) as uow:
            await uow.session.execute(
                text("DELETE FROM collections WHERE id = :cid"),
                {"cid": col_del},
            )
            await uow.commit()

    # 2. Cross-tenant upsert attempting to overwrite Tenant A's chunk.id must fail closed
    with pytest.raises(PostgresIntegrityError):
        async with PostgresUnitOfWork(sf) as uow:
            await uow.chunks.upsert_version_chunks(
                [
                    StoredChunkRecord(
                        id=chunk_a,  # collides with Tenant A's PK
                        tenant_id=tenant_b,
                        collection_id=col_b,
                        document_id=doc_b,
                        version_id=ver_b,
                        generation=1,
                        chunk_index=0,
                        content="OVERWRITTEN BY TENANT B",
                        content_hash="chb",
                        token_count=4,
                    )
                ]
            )
            await uow.commit()

    # Confirm Tenant A chunk remains untouched & cross-tenant updates return 0/False
    async with PostgresUnitOfWork(sf) as uow:
        chunks_a = await uow.chunks.list_by_version(tenant_a, ver_a)
        assert [c.content for c in chunks_a] == ["Tenant A confidential text"]
        assert (
            await uow.documents.mark_status(
                tenant_b, col_a, doc_a, DocumentLifecycleStatus.DELETING
            )
            is False
        )
        assert await uow.versions.supersede_prior_versions(tenant_b, doc_a, 99) == 0
        assert await uow.chunks.delete_stale_generations(tenant_b, doc_a, 99) == 0

    # 3. Exhausted attempts (attempts == max_attempts) must not be claimed again
    now = datetime.now(UTC)
    expired = now - timedelta(minutes=2)
    exhausted_job = IndexingJobRecord(
        tenant_id=tenant_b,
        collection_id=col_b,
        job_type=IndexingJobType.INDEX_PATH,
        status=IndexingJobStatus.RUNNING,
        attempts=3,
        max_attempts=3,
        locked_by="crashed-w",
        locked_until=expired,
    )
    exhausted_ev = OutboxEventRecord(
        envelope=EventEnvelope(
            event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
            aggregate_type="document",
            aggregate_id=doc_b,
            tenant_id=tenant_b,
            collection_id=col_b,
            generation=1,
            idempotency_key=f"ex:{doc_b}",
        ),
        attempts=5,
        max_attempts=5,
    )
    async with PostgresUnitOfWork(sf) as uow:
        await uow.jobs.create(exhausted_job)
        await uow.outbox.append(exhausted_ev)
        await uow.commit()

    # Mark outbox event as expired processing with attempts == max_attempts via SQL
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE outbox_events SET status='processing', locked_by='crashed-w', "
                "locked_until=:exp WHERE event_id=:eid"
            ),
            {"exp": expired, "eid": exhausted_ev.envelope.event_id},
        )

    async with PostgresUnitOfWork(sf) as uow:
        assert (
            await uow.jobs.claim_next("fresh-w", lease_until=now + timedelta(seconds=30), now=now)
            is None
        )
        claimed_ev = await uow.outbox.claim_pending(
            "fresh-w", limit=10, lease_until=now + timedelta(seconds=30), now=now
        )
        assert all(e.envelope.event_id != exhausted_ev.envelope.event_id for e in claimed_ev)

    # 4. Cancellation inside PostgresUnitOfWork rolls back partial writes cleanly
    doc_cancel = uuid4()

    async def _cancelled_tx() -> None:
        async with PostgresUnitOfWork(sf) as uow:
            await uow.documents.upsert(
                StoredDocumentRecord(
                    id=doc_cancel,
                    tenant_id=tenant_b,
                    collection_id=col_b,
                    canonical_source_path="cancel.md",
                    title="cancel.md",
                    mime_type=MimeType.MARKDOWN,
                )
            )
            raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await _cancelled_tx()

    async with PostgresUnitOfWork(sf) as uow:
        assert await uow.documents.get_by_id(tenant_b, col_b, doc_cancel) is None
