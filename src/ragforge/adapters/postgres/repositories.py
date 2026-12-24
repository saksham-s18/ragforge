from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID

from sqlalchemy import BigInteger, and_, column, delete, exists, func, or_, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from ragforge.adapters.postgres.exceptions import translate_postgres_error
from ragforge.adapters.postgres.mapping import (
    chunk_from_orm,
    collection_from_orm,
    document_from_orm,
    ensure_utc,
    envelope_payload_to_dict,
    job_from_orm,
    outbox_from_orm,
    version_from_orm,
)
from ragforge.adapters.postgres.models import (
    ChunkORM,
    CollectionORM,
    DocumentORM,
    DocumentVersionORM,
    IndexingJobORM,
    OutboxEventORM,
    TenantORM,
)
from ragforge.domain.enums import (
    DocumentLifecycleStatus,
    DocumentVersionStatus,
    IndexingJobStatus,
    OutboxEventStatus,
)
from ragforge.domain.models import (
    CollectionRecord,
    DocumentVersionRecord,
    IndexingJobRecord,
    OutboxEventRecord,
    StoredChunkRecord,
    StoredDocumentRecord,
)
from ragforge.ports.persistence import (
    BaseChunkRepository,
    BaseDocumentRepository,
    BaseDocumentVersionRepository,
    BaseIndexingJobRepository,
    BaseOutboxRepository,
)

_FAIR_CANDIDATE_FACTOR = 16

# (sequence_id, tenant_rank) of the first :per_tenant claimable events of every tenant.
# PostgreSQL has no loose index scan, so the tenants with open events are enumerated by a
# recursive query that jumps from one tenant id to the next. Statuses are literals: the
# planner can only use a partial index whose predicate it can prove. :candidates leaves
# spare rows for those other publishers have locked.
_FAIR_RANKING = text(
    """
    WITH RECURSIVE tenants AS (
      (SELECT tenant_id FROM outbox_events
        WHERE status IN ('pending', 'processing') ORDER BY tenant_id LIMIT 1)
      UNION ALL
      SELECT (SELECT o.tenant_id FROM outbox_events o
               WHERE o.status IN ('pending', 'processing') AND o.tenant_id > tenants.tenant_id
               ORDER BY o.tenant_id LIMIT 1)
        FROM tenants WHERE tenants.tenant_id IS NOT NULL
    )
    SELECT head.sequence_id, head.tenant_rank
      FROM tenants
     CROSS JOIN LATERAL (
       SELECT q.sequence_id, row_number() OVER (ORDER BY q.sequence_id) AS tenant_rank
         FROM (
           SELECT o.sequence_id
             FROM outbox_events o
            WHERE o.tenant_id = tenants.tenant_id
              AND o.status IN ('pending', 'processing')
              AND o.attempts < o.max_attempts
              AND ((o.status = 'pending' AND o.next_attempt_at <= :claim_now)
                   OR (o.status = 'processing' AND o.locked_until < :claim_now))
            ORDER BY o.sequence_id
            LIMIT :per_tenant
         ) q
     ) head
     ORDER BY head.tenant_rank, head.sequence_id
     LIMIT :candidates
    """
).columns(column("sequence_id", BigInteger), column("tenant_rank", BigInteger))


async def ensure_tenant_and_collection(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    tenant_slug: str,
    tenant_name: str,
    collection_id: UUID,
    collection_name: str,
    qdrant_collection: str,
    embedding_provider: str,
    embedding_model: str,
    vector_dimension: int,
) -> None:
    """Idempotently provision tenant and collection records inside the active session."""
    now = datetime.now(UTC)
    try:
        tenant_stmt = (
            pg_insert(TenantORM)
            .values(
                id=tenant_id,
                slug=tenant_slug,
                name=tenant_name,
                status="active",
                created_at=now,
                updated_at=now,
            )
            .on_conflict_do_nothing(index_elements=["id"])
        )
        await session.execute(tenant_stmt)

        col_stmt = (
            pg_insert(CollectionORM)
            .values(
                id=collection_id,
                tenant_id=tenant_id,
                name=collection_name,
                qdrant_collection=qdrant_collection,
                embedding_provider=embedding_provider,
                embedding_model=embedding_model,
                vector_dimension=vector_dimension,
                active_generation=1,
                status="active",
                metadata_json={},
                created_at=now,
                updated_at=now,
            )
            .on_conflict_do_nothing(index_elements=["id"])
        )
        await session.execute(col_stmt)
        await session.flush()
    except Exception as exc:
        raise translate_postgres_error(exc, operation="ensure_tenant_and_collection") from exc


async def ensure_tenant(session: AsyncSession, *, tenant_id: UUID, slug: str, name: str) -> None:
    """Idempotently provision a tenant row (no collection) inside the active session."""
    now = datetime.now(UTC)
    try:
        await session.execute(
            pg_insert(TenantORM)
            .values(
                id=tenant_id,
                slug=slug,
                name=name,
                status="active",
                created_at=now,
                updated_at=now,
            )
            .on_conflict_do_nothing(index_elements=["id"])
        )
        await session.flush()
    except Exception as exc:
        raise translate_postgres_error(exc, operation="ensure_tenant") from exc


def refresh_after_lock(uow: Any) -> None:
    """Drop identity-map state so reads after acquiring a lock see committed rows.

    SQLAlchemy returns already-loaded instances unchanged on re-query; without expiring
    them, a re-read after a lock wait would still observe the pre-lock snapshot.
    """
    session = getattr(uow, "session", None)
    expire_all = getattr(session, "expire_all", None)
    if callable(expire_all):
        expire_all()


async def get_collection(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    collection_id: UUID,
    lock: Literal["share", "update"] | None = None,
) -> CollectionRecord | None:
    """Retrieve a collection record scoped by tenant_id and collection_id.

    ``lock="share"`` takes ``FOR SHARE`` so concurrent ingestions proceed in parallel but
    serialize against collection-generation transitions; ``lock="update"`` takes
    ``FOR UPDATE`` for those transitions (migration start/finalize). Under READ COMMITTED
    a locked read that waited returns the newest committed row version.
    """
    try:
        stmt = select(CollectionORM).where(
            CollectionORM.tenant_id == tenant_id,
            CollectionORM.id == collection_id,
        )
        if lock == "share":
            stmt = stmt.with_for_update(read=True)
        elif lock == "update":
            stmt = stmt.with_for_update()
        if lock is not None:
            # The identity map may hold a stale instance from an earlier read in this TX.
            stmt = stmt.execution_options(populate_existing=True)
        row = (await session.execute(stmt)).scalar_one_or_none()
        return collection_from_orm(row) if row is not None else None
    except Exception as exc:
        raise translate_postgres_error(exc, operation="get_collection") from exc


async def begin_collection_migration(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    collection_id: UUID,
    expected_generation: int,
    target_generation: int,
    target_embedding_provider: str,
    target_embedding_model: str,
    target_vector_dimension: int,
    extra_metadata: dict[str, Any] | None = None,
) -> CollectionRecord | None:
    """Transition an active collection into migrating state without clobbering active_generation."""
    try:
        now = datetime.now(UTC)
        current = (
            await session.execute(
                select(CollectionORM).where(
                    CollectionORM.tenant_id == tenant_id,
                    CollectionORM.id == collection_id,
                    CollectionORM.active_generation == expected_generation,
                    CollectionORM.status == "active",
                )
            )
        ).scalar_one_or_none()
        if current is None:
            return None

        next_meta = dict(current.metadata_json or {})
        next_meta["migration"] = {
            "target_generation": target_generation,
            "target_embedding_provider": target_embedding_provider,
            "target_embedding_model": target_embedding_model,
            "target_vector_dimension": target_vector_dimension,
            "started_at": now.isoformat(),
            **dict(extra_metadata or {}),
        }
        current.status = "migrating"
        current.metadata_json = next_meta
        current.updated_at = now
        await session.flush()
        await session.refresh(current)
        return collection_from_orm(current)
    except Exception as exc:
        raise translate_postgres_error(exc, operation="begin_collection_migration") from exc


async def complete_collection_migration(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    collection_id: UUID,
    expected_generation: int,
    new_generation: int,
    embedding_provider: str | None = None,
    embedding_model: str | None = None,
    vector_dimension: int | None = None,
) -> bool:
    """Atomically promote collection active_generation after migration vectors are ready."""
    try:
        now = datetime.now(UTC)
        current = (
            await session.execute(
                select(CollectionORM).where(
                    CollectionORM.tenant_id == tenant_id,
                    CollectionORM.id == collection_id,
                    CollectionORM.active_generation == expected_generation,
                )
            )
        ).scalar_one_or_none()
        if current is None:
            return False

        next_meta = dict(current.metadata_json or {})
        next_meta.pop("migration", None)
        current.active_generation = new_generation
        current.status = "active"
        if embedding_provider is not None:
            current.embedding_provider = embedding_provider
        if embedding_model is not None:
            current.embedding_model = embedding_model
        if vector_dimension is not None:
            current.vector_dimension = vector_dimension
        current.metadata_json = next_meta
        current.updated_at = now
        await session.flush()
        return True
    except Exception as exc:
        raise translate_postgres_error(exc, operation="complete_collection_migration") from exc


async def get_next_document_generation(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    document_id: UUID,
) -> int:
    """Compute the next monotonically increasing generation number for a document."""
    try:
        stmt = select(func.coalesce(func.max(DocumentVersionORM.generation), 0)).where(
            DocumentVersionORM.tenant_id == tenant_id,
            DocumentVersionORM.document_id == document_id,
        )
        max_gen = int((await session.execute(stmt)).scalar_one())
        return max_gen + 1
    except Exception as exc:
        raise translate_postgres_error(exc, operation="get_next_document_generation") from exc


async def acquire_document_lock(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    collection_id: UUID,
    source_key: str,
) -> None:
    """Serialize concurrent transactions mutating the same document within PostgreSQL."""
    try:
        lock_input = f"ragforge:doc:{tenant_id}:{collection_id}:{source_key}"
        stmt = select(func.pg_advisory_xact_lock(func.hashtextextended(lock_input, 0)))
        await session.execute(stmt)
    except Exception as exc:
        raise translate_postgres_error(exc, operation="acquire_document_lock") from exc


async def acquire_collection_provisioning_lock(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    collection_id: UUID,
) -> None:
    """Serialize transactions that are about to provision the same (missing) collection.

    ``collections`` has several unique indexes but ``INSERT .. ON CONFLICT (id)`` arbitrates
    only on the primary key. Two first ingestions racing to create one collection then
    deadlock (measured in M1.7, SQLSTATE 40P01 surfaced as HTTP 500): the first inserts the
    row and updates it to bind its embedding space, which needs a new entry in
    ``uq_collections_tenant_id`` where the second's speculative insert is waiting for the
    first. Holding this transaction-scoped lock around provisioning makes the loser find
    the committed row instead. Only taken when the collection does not exist yet, so
    steady-state ingestion never pays for it; the waiter holds no other lock.
    """
    try:
        lock_input = f"ragforge:provision:{tenant_id}:{collection_id}"
        stmt = select(func.pg_advisory_xact_lock(func.hashtextextended(lock_input, 0)))
        await session.execute(stmt)
    except Exception as exc:
        raise translate_postgres_error(
            exc, operation="acquire_collection_provisioning_lock"
        ) from exc


async def get_latest_version_for_collection_generation(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    document_id: UUID,
    collection_generation: int,
    statuses: Sequence[DocumentVersionStatus] | None = None,
) -> DocumentVersionRecord | None:
    """Fetch the newest DocumentVersionRecord matching a document and collection epoch."""
    try:
        conditions: list[Any] = [
            DocumentVersionORM.tenant_id == tenant_id,
            DocumentVersionORM.document_id == document_id,
            DocumentVersionORM.collection_generation == collection_generation,
        ]
        if statuses:
            conditions.append(DocumentVersionORM.status.in_([s.value for s in statuses]))
        stmt = (
            select(DocumentVersionORM)
            .where(*conditions)
            .order_by(DocumentVersionORM.generation.desc())
            .limit(1)
        )
        row = (await session.execute(stmt)).scalar_one_or_none()
        return version_from_orm(row) if row is not None else None
    except Exception as exc:
        raise translate_postgres_error(
            exc, operation="get_latest_version_for_collection_generation"
        ) from exc


def select_active_chunks(tenant_id: UUID, collection_id: UUID, *extra_columns: Any) -> Any:
    """SELECT of chunks currently served for one tenant collection (single definition).

    A chunk is active when its document is live (not deleted, activated at least once),
    it belongs to the document's active generation, and it belongs to the collection's
    active generation. Callers may add columns/joins/predicates but never loosen these.
    """
    return (
        select(ChunkORM, *extra_columns)
        .join(
            DocumentORM,
            and_(
                ChunkORM.tenant_id == DocumentORM.tenant_id,
                ChunkORM.collection_id == DocumentORM.collection_id,
                ChunkORM.document_id == DocumentORM.id,
            ),
        )
        .join(
            CollectionORM,
            and_(
                DocumentORM.tenant_id == CollectionORM.tenant_id,
                DocumentORM.collection_id == CollectionORM.id,
            ),
        )
        .where(
            DocumentORM.tenant_id == tenant_id,
            DocumentORM.collection_id == collection_id,
            DocumentORM.deleted_at.is_(None),
            DocumentORM.active_generation >= 1,
            ChunkORM.collection_generation == CollectionORM.active_generation,
            ChunkORM.generation == DocumentORM.active_generation,
        )
    )


async def list_collection_active_chunks(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    collection_id: UUID,
) -> list[StoredChunkRecord]:
    """List chunks belonging to active documents and active collection epoch."""
    try:
        stmt = select_active_chunks(tenant_id, collection_id).order_by(
            ChunkORM.document_id.asc(), ChunkORM.chunk_index.asc()
        )
        rows: Sequence[ChunkORM] = (await session.execute(stmt)).scalars().all()
        return [chunk_from_orm(row) for row in rows]
    except Exception as exc:
        raise translate_postgres_error(exc, operation="list_collection_active_chunks") from exc


async def get_version_statuses(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    collection_id: UUID,
    version_ids: Sequence[UUID],
) -> dict[UUID, DocumentVersionStatus]:
    """Current status of the given versions; ids outside the tenant collection are absent."""
    if not version_ids:
        return {}
    try:
        stmt = select(DocumentVersionORM.id, DocumentVersionORM.status).where(
            DocumentVersionORM.tenant_id == tenant_id,
            DocumentVersionORM.collection_id == collection_id,
            DocumentVersionORM.id.in_(set(version_ids)),
        )
        rows = (await session.execute(stmt)).all()
        return {row[0]: DocumentVersionStatus(row[1]) for row in rows}
    except Exception as exc:
        raise translate_postgres_error(exc, operation="get_version_statuses") from exc


async def claim_job_by_id(
    session: AsyncSession,
    *,
    job_id: UUID,
    worker_id: str,
    lease_until: datetime,
    now: datetime,
    tenant_id: UUID | None = None,
) -> IndexingJobRecord | None:
    """Lease a specific pending or expired indexing job by ID with attempt checking."""
    try:
        utc_now = ensure_utc(now)
        utc_lease = ensure_utc(lease_until)
        conditions: list[Any] = [
            IndexingJobORM.id == job_id,
            IndexingJobORM.attempts < IndexingJobORM.max_attempts,
            or_(
                IndexingJobORM.status == IndexingJobStatus.PENDING.value,
                and_(
                    IndexingJobORM.status == IndexingJobStatus.RUNNING.value,
                    IndexingJobORM.locked_until.is_not(None),
                    IndexingJobORM.locked_until < utc_now,
                ),
            ),
        ]
        if tenant_id is not None:
            conditions.append(IndexingJobORM.tenant_id == tenant_id)
        stmt = (
            update(IndexingJobORM)
            .where(*conditions)
            .values(
                status=IndexingJobStatus.RUNNING.value,
                locked_by=worker_id,
                locked_until=utc_lease,
                attempts=IndexingJobORM.attempts + 1,
                started_at=func.coalesce(IndexingJobORM.started_at, utc_now),
            )
            .returning(IndexingJobORM)
        )
        row = (await session.execute(stmt)).scalar_one_or_none()
        await session.flush()
        return job_from_orm(row) if row is not None else None
    except Exception as exc:
        raise translate_postgres_error(exc, operation="claim_job_by_id") from exc


class PostgresDocumentRepository(BaseDocumentRepository):
    """PostgreSQL implementation of BaseDocumentRepository bound to one AsyncSession."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_id(
        self,
        tenant_id: UUID,
        collection_id: UUID,
        document_id: UUID,
    ) -> StoredDocumentRecord | None:
        try:
            stmt = select(DocumentORM).where(
                DocumentORM.tenant_id == tenant_id,
                DocumentORM.collection_id == collection_id,
                DocumentORM.id == document_id,
            )
            row = (await self._session.execute(stmt)).scalar_one_or_none()
            return document_from_orm(row) if row is not None else None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="document.get_by_id") from exc

    async def get_by_source(
        self,
        tenant_id: UUID,
        collection_id: UUID,
        canonical_source_path: str,
    ) -> StoredDocumentRecord | None:
        try:
            stmt = select(DocumentORM).where(
                DocumentORM.tenant_id == tenant_id,
                DocumentORM.collection_id == collection_id,
                DocumentORM.canonical_source_path == canonical_source_path,
            )
            row = (await self._session.execute(stmt)).scalar_one_or_none()
            return document_from_orm(row) if row is not None else None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="document.get_by_source") from exc

    async def list_active(
        self,
        tenant_id: UUID,
        collection_id: UUID,
    ) -> list[StoredDocumentRecord]:
        try:
            stmt = (
                select(DocumentORM)
                .where(
                    DocumentORM.tenant_id == tenant_id,
                    DocumentORM.collection_id == collection_id,
                    DocumentORM.deleted_at.is_(None),
                )
                .order_by(DocumentORM.created_at.asc(), DocumentORM.id.asc())
            )
            rows = (await self._session.execute(stmt)).scalars().all()
            return [document_from_orm(row) for row in rows]
        except Exception as exc:
            raise translate_postgres_error(exc, operation="document.list_active") from exc

    async def upsert(self, document: StoredDocumentRecord) -> StoredDocumentRecord:
        try:
            insert_stmt = pg_insert(DocumentORM).values(
                id=document.id,
                tenant_id=document.tenant_id,
                collection_id=document.collection_id,
                canonical_source_path=document.canonical_source_path,
                title=document.title,
                mime_type=document.mime_type.value,
                status=document.status.value,
                current_version_id=document.current_version_id,
                active_generation=document.active_generation,
                metadata_json=dict(document.metadata),
                deleted_at=document.deleted_at,
                created_at=document.created_at,
                updated_at=document.updated_at,
            )
            stmt = insert_stmt.on_conflict_do_update(
                constraint="uq_documents_tenant_collection_source",
                set_={
                    "title": insert_stmt.excluded.title,
                    "mime_type": insert_stmt.excluded.mime_type,
                    "status": insert_stmt.excluded.status,
                    "current_version_id": insert_stmt.excluded.current_version_id,
                    "active_generation": insert_stmt.excluded.active_generation,
                    "metadata": insert_stmt.excluded.metadata,
                    "deleted_at": insert_stmt.excluded.deleted_at,
                    "updated_at": insert_stmt.excluded.updated_at,
                },
            ).returning(DocumentORM)
            row = (await self._session.execute(stmt)).scalar_one()
            await self._session.flush()
            return document_from_orm(row)
        except Exception as exc:
            raise translate_postgres_error(exc, operation="document.upsert") from exc

    async def mark_status(
        self,
        tenant_id: UUID,
        collection_id: UUID,
        document_id: UUID,
        status: DocumentLifecycleStatus,
        active_generation: int | None = None,
        current_version_id: UUID | None = None,
        expected_status: DocumentLifecycleStatus | None = None,
    ) -> bool:
        try:
            values: dict[str, Any] = {
                "status": status.value,
                "updated_at": datetime.now(UTC),
            }
            if active_generation is not None:
                values["active_generation"] = active_generation
            if current_version_id is not None:
                values["current_version_id"] = current_version_id

            conditions = [
                DocumentORM.tenant_id == tenant_id,
                DocumentORM.collection_id == collection_id,
                DocumentORM.id == document_id,
            ]
            if expected_status is not None:
                conditions.append(DocumentORM.status == expected_status.value)

            stmt = update(DocumentORM).where(*conditions).values(**values).returning(DocumentORM.id)
            updated_id = (await self._session.execute(stmt)).scalar_one_or_none()
            await self._session.flush()
            return updated_id is not None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="document.mark_status") from exc

    async def soft_delete(
        self,
        tenant_id: UUID,
        collection_id: UUID,
        document_id: UUID,
        deleted_at: datetime,
    ) -> bool:
        try:
            utc_deleted = ensure_utc(deleted_at)
            stmt = (
                update(DocumentORM)
                .where(
                    DocumentORM.tenant_id == tenant_id,
                    DocumentORM.collection_id == collection_id,
                    DocumentORM.id == document_id,
                    DocumentORM.deleted_at.is_(None),
                )
                .values(
                    status=DocumentLifecycleStatus.DELETED.value,
                    deleted_at=utc_deleted,
                    updated_at=utc_deleted,
                )
                .returning(DocumentORM.id)
            )
            deleted_id = (await self._session.execute(stmt)).scalar_one_or_none()
            await self._session.flush()
            return deleted_id is not None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="document.soft_delete") from exc


class PostgresDocumentVersionRepository(BaseDocumentVersionRepository):
    """PostgreSQL implementation of BaseDocumentVersionRepository."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_id(
        self,
        tenant_id: UUID,
        version_id: UUID,
    ) -> DocumentVersionRecord | None:
        try:
            stmt = select(DocumentVersionORM).where(
                DocumentVersionORM.tenant_id == tenant_id,
                DocumentVersionORM.id == version_id,
            )
            row = (await self._session.execute(stmt)).scalar_one_or_none()
            return version_from_orm(row) if row is not None else None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="version.get_by_id") from exc

    async def get_by_generation(
        self,
        tenant_id: UUID,
        document_id: UUID,
        generation: int,
    ) -> DocumentVersionRecord | None:
        try:
            stmt = select(DocumentVersionORM).where(
                DocumentVersionORM.tenant_id == tenant_id,
                DocumentVersionORM.document_id == document_id,
                DocumentVersionORM.generation == generation,
            )
            row = (await self._session.execute(stmt)).scalar_one_or_none()
            return version_from_orm(row) if row is not None else None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="version.get_by_generation") from exc

    async def create(self, version: DocumentVersionRecord) -> DocumentVersionRecord:
        try:
            orm_obj = DocumentVersionORM(
                id=version.id,
                tenant_id=version.tenant_id,
                collection_id=version.collection_id,
                document_id=version.document_id,
                collection_generation=version.collection_generation,
                generation=version.generation,
                content_hash=version.content_hash,
                indexing_fingerprint=version.indexing_fingerprint,
                identity_version=version.identity_version,
                chunk_count=version.chunk_count,
                status=version.status.value,
                source_size_bytes=version.source_size_bytes,
                metadata_json=dict(version.metadata),
                created_at=version.created_at,
                activated_at=version.activated_at,
            )
            self._session.add(orm_obj)
            await self._session.flush()
            await self._session.refresh(orm_obj)
            return version_from_orm(orm_obj)
        except Exception as exc:
            raise translate_postgres_error(exc, operation="version.create") from exc

    async def mark_status(
        self,
        tenant_id: UUID,
        version_id: UUID,
        status: DocumentVersionStatus,
        activated_at: datetime | None = None,
    ) -> bool:
        try:
            values: dict[str, Any] = {"status": status.value}
            if activated_at is not None:
                values["activated_at"] = ensure_utc(activated_at)
            stmt = (
                update(DocumentVersionORM)
                .where(
                    DocumentVersionORM.tenant_id == tenant_id,
                    DocumentVersionORM.id == version_id,
                )
                .values(**values)
                .returning(DocumentVersionORM.id)
            )
            updated_id = (await self._session.execute(stmt)).scalar_one_or_none()
            await self._session.flush()
            return updated_id is not None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="version.mark_status") from exc

    async def supersede_prior_versions(
        self,
        tenant_id: UUID,
        document_id: UUID,
        active_generation: int,
        *,
        collection_generation: int | None = None,
    ) -> int:
        try:
            conditions: list[Any] = [
                DocumentVersionORM.tenant_id == tenant_id,
                DocumentVersionORM.document_id == document_id,
                DocumentVersionORM.generation < active_generation,
                DocumentVersionORM.status != DocumentVersionStatus.SUPERSEDED.value,
            ]
            if collection_generation is not None:
                conditions.append(DocumentVersionORM.collection_generation == collection_generation)
            stmt = (
                update(DocumentVersionORM)
                .where(*conditions)
                .values(status=DocumentVersionStatus.SUPERSEDED.value)
                .returning(DocumentVersionORM.id)
            )
            updated_ids = (await self._session.execute(stmt)).scalars().all()
            await self._session.flush()
            return len(updated_ids)
        except Exception as exc:
            raise translate_postgres_error(exc, operation="version.supersede_prior") from exc


# PostgreSQL accepts 32767 parameters per statement, and a chunk row has 17: one statement
# per document would fail for every document of more than 1927 chunks.
_CHUNK_INSERT_ROWS = 500


class PostgresChunkRepository(BaseChunkRepository):
    """PostgreSQL implementation of BaseChunkRepository."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def upsert_version_chunks(self, chunks: Sequence[StoredChunkRecord]) -> None:
        if not chunks:
            return
        try:
            rows = [
                {
                    "id": chunk.id,
                    "tenant_id": chunk.tenant_id,
                    "collection_id": chunk.collection_id,
                    "document_id": chunk.document_id,
                    "version_id": chunk.version_id,
                    "collection_generation": chunk.collection_generation,
                    "generation": chunk.generation,
                    "chunk_index": chunk.chunk_index,
                    "content": chunk.content,
                    "content_hash": chunk.content_hash,
                    "token_count": chunk.token_count,
                    "page_number": chunk.metadata.page_number,
                    "section_header": chunk.metadata.section_header,
                    "start_char_idx": chunk.metadata.start_char_idx,
                    "end_char_idx": chunk.metadata.end_char_idx,
                    "extra": dict(chunk.metadata.extra),
                    "created_at": chunk.created_at,
                }
                for chunk in chunks
            ]
            for start in range(0, len(rows), _CHUNK_INSERT_ROWS):
                insert_stmt = pg_insert(ChunkORM).values(rows[start : start + _CHUNK_INSERT_ROWS])
                stmt = insert_stmt.on_conflict_do_update(
                    constraint="uq_chunks_version_index",
                    set_={
                        "content": insert_stmt.excluded.content,
                        "content_hash": insert_stmt.excluded.content_hash,
                        "token_count": insert_stmt.excluded.token_count,
                        "page_number": insert_stmt.excluded.page_number,
                        "section_header": insert_stmt.excluded.section_header,
                        "start_char_idx": insert_stmt.excluded.start_char_idx,
                        "end_char_idx": insert_stmt.excluded.end_char_idx,
                        "extra": insert_stmt.excluded.extra,
                    },
                )
                await self._session.execute(stmt)
            await self._session.flush()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="chunk.upsert_version_chunks") from exc

    async def list_by_version(
        self,
        tenant_id: UUID,
        version_id: UUID,
    ) -> list[StoredChunkRecord]:
        try:
            stmt = (
                select(ChunkORM)
                .where(
                    ChunkORM.tenant_id == tenant_id,
                    ChunkORM.version_id == version_id,
                )
                .order_by(ChunkORM.chunk_index.asc())
            )
            rows = (await self._session.execute(stmt)).scalars().all()
            return [chunk_from_orm(row) for row in rows]
        except Exception as exc:
            raise translate_postgres_error(exc, operation="chunk.list_by_version") from exc

    async def list_active_by_document(
        self,
        tenant_id: UUID,
        collection_id: UUID,
        document_id: UUID,
        active_generation: int,
    ) -> list[StoredChunkRecord]:
        try:
            stmt = (
                select(ChunkORM)
                .where(
                    ChunkORM.tenant_id == tenant_id,
                    ChunkORM.collection_id == collection_id,
                    ChunkORM.document_id == document_id,
                    ChunkORM.generation == active_generation,
                )
                .order_by(ChunkORM.chunk_index.asc())
            )
            rows = (await self._session.execute(stmt)).scalars().all()
            return [chunk_from_orm(row) for row in rows]
        except Exception as exc:
            raise translate_postgres_error(exc, operation="chunk.list_active_by_document") from exc

    async def delete_stale_generations(
        self,
        tenant_id: UUID,
        document_id: UUID,
        active_generation: int,
    ) -> int:
        try:
            stmt = (
                delete(ChunkORM)
                .where(
                    ChunkORM.tenant_id == tenant_id,
                    ChunkORM.document_id == document_id,
                    ChunkORM.generation < active_generation,
                )
                .returning(ChunkORM.id)
            )
            deleted_ids = (await self._session.execute(stmt)).scalars().all()
            await self._session.flush()
            return len(deleted_ids)
        except Exception as exc:
            raise translate_postgres_error(exc, operation="chunk.delete_stale_generations") from exc

    async def count_active(
        self,
        tenant_id: UUID,
        collection_id: UUID,
    ) -> int:
        try:
            stmt = (
                select(func.count(ChunkORM.id))
                .join(
                    DocumentORM,
                    and_(
                        ChunkORM.tenant_id == DocumentORM.tenant_id,
                        ChunkORM.collection_id == DocumentORM.collection_id,
                        ChunkORM.document_id == DocumentORM.id,
                    ),
                )
                .where(
                    DocumentORM.tenant_id == tenant_id,
                    DocumentORM.collection_id == collection_id,
                    DocumentORM.deleted_at.is_(None),
                    DocumentORM.active_generation >= 1,
                    ChunkORM.generation == DocumentORM.active_generation,
                )
            )
            count_val = (await self._session.execute(stmt)).scalar_one()
            return int(count_val)
        except Exception as exc:
            raise translate_postgres_error(exc, operation="chunk.count_active") from exc


class PostgresIndexingJobRepository(BaseIndexingJobRepository):
    """PostgreSQL implementation of BaseIndexingJobRepository with lease fencing."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_id(
        self,
        tenant_id: UUID,
        job_id: UUID,
    ) -> IndexingJobRecord | None:
        try:
            stmt = select(IndexingJobORM).where(
                IndexingJobORM.tenant_id == tenant_id,
                IndexingJobORM.id == job_id,
            )
            row = (await self._session.execute(stmt)).scalar_one_or_none()
            return job_from_orm(row) if row is not None else None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="job.get_by_id") from exc

    async def create(self, job: IndexingJobRecord) -> IndexingJobRecord:
        try:
            orm_obj = IndexingJobORM(
                id=job.id,
                tenant_id=job.tenant_id,
                collection_id=job.collection_id,
                job_type=job.job_type.value,
                status=job.status.value,
                target_path=job.target_path,
                idempotency_key=job.idempotency_key,
                options=dict(job.options),
                stats=dict(job.stats),
                error_message=job.error_message,
                attempts=job.attempts,
                max_attempts=job.max_attempts,
                next_attempt_at=job.next_attempt_at,
                locked_by=job.locked_by,
                locked_until=job.locked_until,
                correlation_id=job.correlation_id,
                created_at=job.created_at,
                started_at=job.started_at,
                completed_at=job.completed_at,
            )
            self._session.add(orm_obj)
            await self._session.flush()
            await self._session.refresh(orm_obj)
            return job_from_orm(orm_obj)
        except Exception as exc:
            raise translate_postgres_error(exc, operation="job.create") from exc

    async def claim_next(
        self,
        worker_id: str,
        lease_until: datetime,
        now: datetime,
    ) -> IndexingJobRecord | None:
        try:
            utc_now = ensure_utc(now)
            utc_lease = ensure_utc(lease_until)
            running_other = aliased(IndexingJobORM)
            other_running_exists = exists(
                select(running_other.id).where(
                    running_other.collection_id == IndexingJobORM.collection_id,
                    running_other.status == IndexingJobStatus.RUNNING.value,
                    running_other.id != IndexingJobORM.id,
                )
            )
            claimable_condition = and_(
                IndexingJobORM.attempts < IndexingJobORM.max_attempts,
                or_(
                    and_(
                        IndexingJobORM.status == IndexingJobStatus.PENDING.value,
                        IndexingJobORM.next_attempt_at <= utc_now,
                        ~other_running_exists,
                    ),
                    and_(
                        IndexingJobORM.status == IndexingJobStatus.RUNNING.value,
                        IndexingJobORM.locked_until.is_not(None),
                        IndexingJobORM.locked_until < utc_now,
                    ),
                ),
            )
            oldest_claimable_at = (
                select(func.min(IndexingJobORM.created_at))
                .where(
                    IndexingJobORM.collection_id == CollectionORM.id,
                    claimable_condition,
                )
                .scalar_subquery()
            )
            locked_collection_stmt = (
                select(CollectionORM.id)
                .where(oldest_claimable_at.is_not(None))
                .order_by(oldest_claimable_at.asc(), CollectionORM.id.asc())
                .limit(1)
                .with_for_update(of=CollectionORM, skip_locked=True, key_share=True)
            )
            locked_collection_id = (
                await self._session.execute(locked_collection_stmt)
            ).scalar_one_or_none()
            if locked_collection_id is None:
                return None

            candidate_stmt = (
                select(IndexingJobORM.id)
                .where(
                    IndexingJobORM.collection_id == locked_collection_id,
                    claimable_condition,
                )
                .order_by(IndexingJobORM.created_at.asc(), IndexingJobORM.id.asc())
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            candidate_id = (await self._session.execute(candidate_stmt)).scalar_one_or_none()
            if candidate_id is None:
                return None

            update_stmt = (
                update(IndexingJobORM)
                .where(IndexingJobORM.id == candidate_id)
                .values(
                    status=IndexingJobStatus.RUNNING.value,
                    locked_by=worker_id,
                    locked_until=utc_lease,
                    attempts=IndexingJobORM.attempts + 1,
                    started_at=func.coalesce(IndexingJobORM.started_at, utc_now),
                )
                .returning(IndexingJobORM)
            )
            row = (await self._session.execute(update_stmt)).scalar_one()
            await self._session.flush()
            return job_from_orm(row)
        except Exception as exc:
            raise translate_postgres_error(exc, operation="job.claim_next") from exc

    async def mark_completed(
        self,
        job_id: UUID,
        worker_id: str,
        stats: dict[str, Any],
        completed_at: datetime,
    ) -> bool:
        try:
            utc_completed = ensure_utc(completed_at)
            stmt = (
                update(IndexingJobORM)
                .where(
                    IndexingJobORM.id == job_id,
                    IndexingJobORM.status == IndexingJobStatus.RUNNING.value,
                    IndexingJobORM.locked_by == worker_id,
                    IndexingJobORM.locked_until.is_not(None),
                    IndexingJobORM.locked_until >= utc_completed,
                )
                .values(
                    status=IndexingJobStatus.COMPLETED.value,
                    stats=dict(stats),
                    completed_at=utc_completed,
                    error_message=None,
                    locked_by=None,
                    locked_until=None,
                )
                .returning(IndexingJobORM.id)
            )
            updated_id = (await self._session.execute(stmt)).scalar_one_or_none()
            await self._session.flush()
            return updated_id is not None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="job.mark_completed") from exc

    async def mark_failed(
        self,
        job_id: UUID,
        worker_id: str,
        error_message: str,
        completed_at: datetime,
    ) -> bool:
        try:
            utc_completed = ensure_utc(completed_at)
            stmt = (
                update(IndexingJobORM)
                .where(
                    IndexingJobORM.id == job_id,
                    IndexingJobORM.status == IndexingJobStatus.RUNNING.value,
                    IndexingJobORM.locked_by == worker_id,
                    IndexingJobORM.locked_until.is_not(None),
                    IndexingJobORM.locked_until >= utc_completed,
                )
                .values(
                    status=IndexingJobStatus.FAILED.value,
                    error_message=error_message,
                    completed_at=utc_completed,
                    locked_by=None,
                    locked_until=None,
                )
                .returning(IndexingJobORM.id)
            )
            updated_id = (await self._session.execute(stmt)).scalar_one_or_none()
            await self._session.flush()
            return updated_id is not None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="job.mark_failed") from exc

    async def cancel(
        self,
        tenant_id: UUID,
        job_id: UUID,
        completed_at: datetime,
    ) -> bool:
        try:
            utc_completed = ensure_utc(completed_at)
            stmt = (
                update(IndexingJobORM)
                .where(
                    IndexingJobORM.tenant_id == tenant_id,
                    IndexingJobORM.id == job_id,
                    IndexingJobORM.status.in_(
                        [IndexingJobStatus.PENDING.value, IndexingJobStatus.RUNNING.value]
                    ),
                )
                .values(
                    status=IndexingJobStatus.CANCELLED.value,
                    completed_at=utc_completed,
                    locked_by=None,
                    locked_until=None,
                )
                .returning(IndexingJobORM.id)
            )
            cancelled_id = (await self._session.execute(stmt)).scalar_one_or_none()
            await self._session.flush()
            return cancelled_id is not None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="job.cancel") from exc


class PostgresOutboxRepository(BaseOutboxRepository):
    """PostgreSQL transactional outbox repository with SKIP LOCKED claiming and lease fencing."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def append(self, event: OutboxEventRecord) -> OutboxEventRecord:
        try:
            env = event.envelope
            orm_obj = OutboxEventORM(
                event_id=env.event_id,
                schema_version=env.schema_version,
                tenant_id=env.tenant_id,
                collection_id=env.collection_id,
                aggregate_type=env.aggregate_type,
                aggregate_id=env.aggregate_id,
                collection_generation=env.collection_generation,
                generation=env.generation,
                event_type=env.event_type,
                idempotency_key=env.idempotency_key,
                correlation_id=env.correlation_id,
                causation_id=env.causation_id,
                occurred_at=env.occurred_at,
                payload=envelope_payload_to_dict(env),
                status=event.status.value,
                attempts=event.attempts,
                max_attempts=event.max_attempts,
                next_attempt_at=event.next_attempt_at,
                locked_by=event.locked_by,
                locked_until=event.locked_until,
                last_error=event.last_error,
                created_at=event.created_at,
                processed_at=event.processed_at,
            )
            self._session.add(orm_obj)
            await self._session.flush()
            await self._session.refresh(orm_obj)
            return outbox_from_orm(orm_obj)
        except Exception as exc:
            raise translate_postgres_error(exc, operation="outbox.append") from exc

    async def claim_pending(
        self,
        worker_id: str,
        limit: int,
        lease_until: datetime,
        now: datetime,
        fair: bool = False,
    ) -> list[OutboxEventRecord]:
        if limit <= 0:
            return []
        try:
            utc_now = ensure_utc(now)
            utc_lease = ensure_utc(lease_until)
            # A publisher that crashed while holding the FINAL attempt leaves a row in
            # 'processing' that the claimable predicate below can never match again.
            # Surface it as dead_letter (replayable) instead of stranding it silently.
            await self._session.execute(
                update(OutboxEventORM)
                .where(
                    OutboxEventORM.status == OutboxEventStatus.PROCESSING.value,
                    OutboxEventORM.locked_until.is_not(None),
                    OutboxEventORM.locked_until < utc_now,
                    OutboxEventORM.attempts >= OutboxEventORM.max_attempts,
                )
                .values(
                    status=OutboxEventStatus.DEAD_LETTER.value,
                    last_error=func.coalesce(
                        OutboxEventORM.last_error,
                        "Lease expired on final publish attempt (publisher crash or stall).",
                    ),
                    processed_at=utc_now,
                    locked_by=None,
                    locked_until=None,
                )
            )
            claimable = and_(
                OutboxEventORM.attempts < OutboxEventORM.max_attempts,
                or_(
                    and_(
                        OutboxEventORM.status == OutboxEventStatus.PENDING.value,
                        OutboxEventORM.next_attempt_at <= utc_now,
                    ),
                    and_(
                        OutboxEventORM.status == OutboxEventStatus.PROCESSING.value,
                        OutboxEventORM.locked_until.is_not(None),
                        OutboxEventORM.locked_until < utc_now,
                    ),
                ),
            )
            if fair:
                # Round-robin across tenants: rank each claimable event within its tenant
                # and take the lowest ranks first. A tenant ranked beyond ``limit`` cannot
                # make this batch, so only the first ``limit`` claimable events of each
                # tenant are read, from idx_outbox_events_tenant_open: the cost follows
                # the number of tenants with open events, not the size of the backlog.
                # ``claimable`` is repeated on the locking query so a row another
                # publisher claimed after the ranking snapshot is re-checked (and skipped)
                # when its lock is taken, and rows skipped as locked are replaced by the
                # next-ranked ones rather than shrinking the batch.
                ranked = _FAIR_RANKING.bindparams(
                    claim_now=utc_now,
                    per_tenant=limit,
                    candidates=limit * _FAIR_CANDIDATE_FACTOR,
                ).subquery("fair_ranked")
                candidate_stmt = (
                    select(OutboxEventORM.sequence_id)
                    .join(ranked, ranked.c.sequence_id == OutboxEventORM.sequence_id)
                    .where(claimable, ranked.c.tenant_rank <= limit)
                    .order_by(ranked.c.tenant_rank.asc(), OutboxEventORM.sequence_id.asc())
                    .limit(limit)
                    .with_for_update(skip_locked=True, of=OutboxEventORM)
                )
            else:
                candidate_stmt = (
                    select(OutboxEventORM.sequence_id)
                    .where(claimable)
                    .order_by(OutboxEventORM.sequence_id.asc())
                    .limit(limit)
                    .with_for_update(skip_locked=True)
                )
            seq_ids = (await self._session.execute(candidate_stmt)).scalars().all()
            if not seq_ids:
                return []

            update_stmt = (
                update(OutboxEventORM)
                .where(OutboxEventORM.sequence_id.in_(seq_ids))
                .values(
                    status=OutboxEventStatus.PROCESSING.value,
                    locked_by=worker_id,
                    locked_until=utc_lease,
                    attempts=OutboxEventORM.attempts + 1,
                )
                .returning(OutboxEventORM)
            )
            rows = (await self._session.execute(update_stmt)).scalars().all()
            await self._session.flush()
            sorted_rows = sorted(rows, key=lambda r: r.sequence_id)
            return [outbox_from_orm(row) for row in sorted_rows]
        except Exception as exc:
            raise translate_postgres_error(exc, operation="outbox.claim_pending") from exc

    async def mark_completed(
        self,
        event_id: UUID,
        worker_id: str,
        processed_at: datetime,
    ) -> bool:
        try:
            utc_processed = ensure_utc(processed_at)
            stmt = (
                update(OutboxEventORM)
                .where(
                    OutboxEventORM.event_id == event_id,
                    OutboxEventORM.status == OutboxEventStatus.PROCESSING.value,
                    OutboxEventORM.locked_by == worker_id,
                    OutboxEventORM.locked_until.is_not(None),
                    OutboxEventORM.locked_until >= utc_processed,
                    OutboxEventORM.locked_until >= func.now(),
                )
                .values(
                    status=OutboxEventStatus.COMPLETED.value,
                    processed_at=utc_processed,
                    locked_by=None,
                    locked_until=None,
                )
                .returning(OutboxEventORM.event_id)
            )
            updated_id = (await self._session.execute(stmt)).scalar_one_or_none()
            await self._session.flush()
            return updated_id is not None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="outbox.mark_completed") from exc

    async def schedule_retry(
        self,
        event_id: UUID,
        worker_id: str,
        error_message: str,
        next_attempt_at: datetime,
    ) -> bool:
        try:
            utc_next = ensure_utc(next_attempt_at)
            stmt = (
                update(OutboxEventORM)
                .where(
                    OutboxEventORM.event_id == event_id,
                    OutboxEventORM.status == OutboxEventStatus.PROCESSING.value,
                    OutboxEventORM.locked_by == worker_id,
                    OutboxEventORM.locked_until.is_not(None),
                    OutboxEventORM.locked_until >= func.now(),
                )
                .values(
                    status=OutboxEventStatus.PENDING.value,
                    last_error=error_message,
                    next_attempt_at=utc_next,
                    locked_by=None,
                    locked_until=None,
                )
                .returning(OutboxEventORM.event_id)
            )
            updated_id = (await self._session.execute(stmt)).scalar_one_or_none()
            await self._session.flush()
            return updated_id is not None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="outbox.schedule_retry") from exc

    async def release_claims(
        self,
        event_ids: Sequence[UUID],
        worker_id: str,
        error_message: str,
        next_attempt_at: datetime,
    ) -> int:
        if not event_ids:
            return 0
        try:
            utc_next = ensure_utc(next_attempt_at)
            # Fenced on the claim owner only, not on lease validity: a slow broker timeout
            # may outlive the lease, and while no other publisher re-claimed the row it is
            # still ours to give back. The claim's attempt is refunded (never below 0).
            stmt = (
                update(OutboxEventORM)
                .where(
                    OutboxEventORM.event_id.in_(list(event_ids)),
                    OutboxEventORM.status == OutboxEventStatus.PROCESSING.value,
                    OutboxEventORM.locked_by == worker_id,
                )
                .values(
                    status=OutboxEventStatus.PENDING.value,
                    attempts=func.greatest(OutboxEventORM.attempts - 1, 0),
                    last_error=error_message,
                    next_attempt_at=utc_next,
                    locked_by=None,
                    locked_until=None,
                )
                .returning(OutboxEventORM.event_id)
            )
            released = (await self._session.execute(stmt)).scalars().all()
            await self._session.flush()
            return len(released)
        except Exception as exc:
            raise translate_postgres_error(exc, operation="outbox.release_claims") from exc

    async def mark_dead_letter(
        self,
        event_id: UUID,
        worker_id: str,
        error_message: str,
        processed_at: datetime,
    ) -> bool:
        try:
            utc_processed = ensure_utc(processed_at)
            stmt = (
                update(OutboxEventORM)
                .where(
                    OutboxEventORM.event_id == event_id,
                    OutboxEventORM.status == OutboxEventStatus.PROCESSING.value,
                    OutboxEventORM.locked_by == worker_id,
                    OutboxEventORM.locked_until.is_not(None),
                    OutboxEventORM.locked_until >= utc_processed,
                    OutboxEventORM.locked_until >= func.now(),
                )
                .values(
                    status=OutboxEventStatus.DEAD_LETTER.value,
                    last_error=error_message,
                    processed_at=utc_processed,
                    locked_by=None,
                    locked_until=None,
                )
                .returning(OutboxEventORM.event_id)
            )
            updated_id = (await self._session.execute(stmt)).scalar_one_or_none()
            await self._session.flush()
            return updated_id is not None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="outbox.mark_dead_letter") from exc

    async def renew_lease(
        self,
        event_id: UUID,
        worker_id: str,
        lease_until: datetime,
    ) -> bool:
        try:
            utc_lease = ensure_utc(lease_until)
            stmt = (
                update(OutboxEventORM)
                .where(
                    OutboxEventORM.event_id == event_id,
                    OutboxEventORM.status == OutboxEventStatus.PROCESSING.value,
                    OutboxEventORM.locked_by == worker_id,
                    OutboxEventORM.locked_until.is_not(None),
                    OutboxEventORM.locked_until >= func.now(),
                )
                .values(locked_until=utc_lease)
                .returning(OutboxEventORM.event_id)
            )
            renewed_id = (await self._session.execute(stmt)).scalar_one_or_none()
            await self._session.flush()
            return renewed_id is not None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="outbox.renew_lease") from exc

    async def get_by_id(
        self,
        tenant_id: UUID,
        event_id: UUID,
    ) -> OutboxEventRecord | None:
        try:
            stmt = select(OutboxEventORM).where(
                OutboxEventORM.tenant_id == tenant_id,
                OutboxEventORM.event_id == event_id,
            )
            row = (await self._session.execute(stmt)).scalar_one_or_none()
            return outbox_from_orm(row) if row is not None else None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="outbox.get_by_id") from exc

    async def mark_consumer_dead_letter(
        self,
        tenant_id: UUID,
        event_id: UUID,
        error_message: str,
        failed_at: datetime,
    ) -> bool:
        try:
            utc_failed = ensure_utc(failed_at)
            stmt = (
                update(OutboxEventORM)
                .where(
                    OutboxEventORM.tenant_id == tenant_id,
                    OutboxEventORM.event_id == event_id,
                    OutboxEventORM.status == OutboxEventStatus.COMPLETED.value,
                )
                .values(
                    status=OutboxEventStatus.DEAD_LETTER.value,
                    last_error=error_message,
                    processed_at=utc_failed,
                )
                .returning(OutboxEventORM.event_id)
            )
            if (await self._session.execute(stmt)).scalar_one_or_none() is not None:
                await self._session.flush()
                return True
            # Already pending/processing (will be redelivered) or already dead-lettered:
            # either way the event is durably recoverable from the outbox.
            existing = await self._session.execute(
                select(OutboxEventORM.event_id).where(
                    OutboxEventORM.tenant_id == tenant_id,
                    OutboxEventORM.event_id == event_id,
                )
            )
            return existing.scalar_one_or_none() is not None
        except Exception as exc:
            raise translate_postgres_error(
                exc, operation="outbox.mark_consumer_dead_letter"
            ) from exc

    async def replay_dead_letter(
        self,
        tenant_id: UUID,
        event_id: UUID,
        now: datetime,
    ) -> bool:
        try:
            utc_now = ensure_utc(now)
            stmt = (
                update(OutboxEventORM)
                .where(
                    OutboxEventORM.tenant_id == tenant_id,
                    OutboxEventORM.event_id == event_id,
                    OutboxEventORM.status == OutboxEventStatus.DEAD_LETTER.value,
                )
                .values(
                    status=OutboxEventStatus.PENDING.value,
                    attempts=0,
                    next_attempt_at=utc_now,
                    locked_by=None,
                    locked_until=None,
                    processed_at=None,
                )
                .returning(OutboxEventORM.event_id)
            )
            replayed_id = (await self._session.execute(stmt)).scalar_one_or_none()
            await self._session.flush()
            return replayed_id is not None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="outbox.replay_dead_letter") from exc

    async def replay_dead_letters(
        self,
        *,
        now: datetime,
        limit: int,
        tenant_id: UUID | None = None,
        after_sequence_id: int = 0,
    ) -> list[int]:
        if limit <= 0:
            return []
        try:
            utc_now = ensure_utc(now)
            selected = (
                select(OutboxEventORM.sequence_id)
                .where(
                    OutboxEventORM.status == OutboxEventStatus.DEAD_LETTER.value,
                    OutboxEventORM.sequence_id > after_sequence_id,
                    *([OutboxEventORM.tenant_id == tenant_id] if tenant_id is not None else []),
                )
                .order_by(OutboxEventORM.sequence_id.asc())
                .limit(limit)
                .with_for_update(skip_locked=True)
            )
            seq_ids = list((await self._session.execute(selected)).scalars().all())
            if not seq_ids:
                return []
            stmt = (
                update(OutboxEventORM)
                .where(
                    OutboxEventORM.sequence_id.in_(seq_ids),
                    OutboxEventORM.status == OutboxEventStatus.DEAD_LETTER.value,
                )
                .values(
                    status=OutboxEventStatus.PENDING.value,
                    attempts=0,
                    next_attempt_at=utc_now,
                    locked_by=None,
                    locked_until=None,
                    processed_at=None,
                )
                .returning(OutboxEventORM.sequence_id)
            )
            replayed = sorted((await self._session.execute(stmt)).scalars().all())
            await self._session.flush()
            return replayed
        except Exception as exc:
            raise translate_postgres_error(exc, operation="outbox.replay_dead_letters") from exc
