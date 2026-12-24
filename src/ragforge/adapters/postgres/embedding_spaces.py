"""PostgreSQL adapters for embedding spaces, generation bindings and space migrations."""

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID

from sqlalchemy import func, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ragforge.adapters.postgres.exceptions import _extract_sqlstate, translate_postgres_error
from ragforge.adapters.postgres.mapping import ensure_utc, version_from_orm
from ragforge.adapters.postgres.models import (
    ChunkORM,
    CollectionGenerationSpaceORM,
    CollectionORM,
    DocumentORM,
    DocumentVersionORM,
    EmbeddingMigrationORM,
    EmbeddingSpaceORM,
    OutboxEventORM,
)
from ragforge.domain.enums import (
    DocumentVersionStatus,
    EmbeddingDistance,
    EmbeddingMigrationStatus,
    EmbeddingSpaceStatus,
    OutboxEventStatus,
    OutboxEventType,
)
from ragforge.domain.exceptions import (
    EmbeddingMigrationConflictError,
    EmbeddingMigrationNotFoundError,
    EmbeddingSpaceCompatibilityError,
    EmbeddingSpaceConflictError,
)
from ragforge.domain.models import (
    DocumentVersionRecord,
    EmbeddingMigrationRecord,
    EmbeddingSpaceRecord,
    EmbeddingSpaceSpec,
)
from ragforge.ports.embedding_spaces import (
    BaseEmbeddingMigrationRepository,
    BaseEmbeddingSpaceRepository,
)

_OPEN_STATUSES = (
    EmbeddingMigrationStatus.RUNNING.value,
    EmbeddingMigrationStatus.ACTIVATED.value,
    EmbeddingMigrationStatus.ROLLED_BACK.value,
)
_MIGRATION_COLUMNS = frozenset(
    {
        "status",
        "last_error",
        "verification",
        "activated_at",
        "rolled_back_at",
        "finished_at",
        "cleanup_completed_at",
        "last_verified_at",
        "backfill_cursor",
        "backfill_staged",
        "backfill_completed_at",
    }
)


def space_from_orm(row: EmbeddingSpaceORM) -> EmbeddingSpaceRecord:
    return EmbeddingSpaceRecord(
        id=row.id,
        name=row.name,
        spec=EmbeddingSpaceSpec(
            provider=row.provider,
            model=row.model,
            model_revision=row.model_revision,
            dimension=row.dimension,
            distance=EmbeddingDistance(row.distance),
        ),
        fingerprint=row.fingerprint,
        qdrant_collection=row.qdrant_collection,
        status=EmbeddingSpaceStatus(row.status),
        created_at=ensure_utc(row.created_at),
        retired_at=ensure_utc(row.retired_at) if row.retired_at is not None else None,
    )


def migration_from_orm(row: EmbeddingMigrationORM) -> EmbeddingMigrationRecord:
    def _opt(value: datetime | None) -> datetime | None:
        return ensure_utc(value) if value is not None else None

    return EmbeddingMigrationRecord(
        id=row.id,
        tenant_id=row.tenant_id,
        collection_id=row.collection_id,
        source_space_id=row.source_space_id,
        target_space_id=row.target_space_id,
        source_generation=row.source_generation,
        target_generation=row.target_generation,
        status=EmbeddingMigrationStatus(row.status),
        requested_by=row.requested_by,
        last_error=row.last_error,
        verification=dict(row.verification or {}),
        created_at=ensure_utc(row.created_at),
        updated_at=ensure_utc(row.updated_at),
        activated_at=_opt(row.activated_at),
        rolled_back_at=_opt(row.rolled_back_at),
        finished_at=_opt(row.finished_at),
        cleanup_completed_at=_opt(row.cleanup_completed_at),
        last_verified_at=_opt(row.last_verified_at),
        backfill_cursor=row.backfill_cursor,
        backfill_staged=int(row.backfill_staged or 0),
        backfill_completed_at=_opt(row.backfill_completed_at),
    )


class PostgresEmbeddingSpaceRepository(BaseEmbeddingSpaceRepository):
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get(
        self, space_id: UUID, *, lock: Literal["share", "update"] | None = None
    ) -> EmbeddingSpaceRecord | None:
        try:
            stmt = (
                select(EmbeddingSpaceORM)
                .where(EmbeddingSpaceORM.id == space_id)
                .execution_options(populate_existing=True)
            )
            if lock == "share":
                stmt = stmt.with_for_update(read=True)
            elif lock == "update":
                stmt = stmt.with_for_update()
            row = (await self._session.execute(stmt)).scalar_one_or_none()
            return space_from_orm(row) if row is not None else None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="embedding_space.get") from exc

    async def get_by_name(self, name: str) -> EmbeddingSpaceRecord | None:
        try:
            row = (
                await self._session.execute(
                    select(EmbeddingSpaceORM).where(EmbeddingSpaceORM.name == name)
                )
            ).scalar_one_or_none()
            return space_from_orm(row) if row is not None else None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="embedding_space.get_by_name") from exc

    async def list_spaces(self, *, include_retired: bool = True) -> list[EmbeddingSpaceRecord]:
        try:
            stmt = select(EmbeddingSpaceORM).order_by(
                EmbeddingSpaceORM.created_at.asc(), EmbeddingSpaceORM.name.asc()
            )
            if not include_retired:
                stmt = stmt.where(EmbeddingSpaceORM.status == EmbeddingSpaceStatus.ACTIVE.value)
            rows = (await self._session.execute(stmt)).scalars().all()
            return [space_from_orm(row) for row in rows]
        except Exception as exc:
            raise translate_postgres_error(exc, operation="embedding_space.list") from exc

    async def insert(self, space: EmbeddingSpaceRecord) -> EmbeddingSpaceRecord:
        row = EmbeddingSpaceORM(
            id=space.id,
            name=space.name,
            provider=space.spec.provider,
            model=space.spec.model,
            model_revision=space.spec.model_revision,
            dimension=space.spec.dimension,
            distance=space.spec.distance.value,
            fingerprint=space.fingerprint,
            qdrant_collection=space.qdrant_collection,
            status=space.status.value,
            created_at=ensure_utc(space.created_at),
            retired_at=space.retired_at,
        )
        try:
            async with self._session.begin_nested():
                self._session.add(row)
                await self._session.flush()
        except Exception as exc:
            if _extract_sqlstate(exc) == "23505":
                raise EmbeddingSpaceConflictError(
                    "An embedding space with this name or Qdrant collection already exists."
                ) from exc
            raise translate_postgres_error(exc, operation="embedding_space.insert") from exc
        return space_from_orm(row)

    async def mark_retired(self, space_id: UUID, retired_at: datetime) -> bool:
        try:
            updated = (
                await self._session.execute(
                    update(EmbeddingSpaceORM)
                    .where(
                        EmbeddingSpaceORM.id == space_id,
                        EmbeddingSpaceORM.status == EmbeddingSpaceStatus.ACTIVE.value,
                    )
                    .values(
                        status=EmbeddingSpaceStatus.RETIRED.value,
                        retired_at=ensure_utc(retired_at),
                    )
                    .returning(EmbeddingSpaceORM.id)
                )
            ).scalar_one_or_none()
            await self._session.flush()
            return updated is not None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="embedding_space.mark_retired") from exc

    async def bind_generation(
        self,
        tenant_id: UUID,
        collection_id: UUID,
        collection_generation: int,
        space_id: UUID,
    ) -> None:
        try:
            await self._session.execute(
                pg_insert(CollectionGenerationSpaceORM)
                .values(
                    tenant_id=tenant_id,
                    collection_id=collection_id,
                    collection_generation=collection_generation,
                    embedding_space_id=space_id,
                )
                .on_conflict_do_nothing(
                    index_elements=["tenant_id", "collection_id", "collection_generation"]
                )
            )
            bound = (
                await self._session.execute(
                    select(CollectionGenerationSpaceORM.embedding_space_id).where(
                        CollectionGenerationSpaceORM.tenant_id == tenant_id,
                        CollectionGenerationSpaceORM.collection_id == collection_id,
                        CollectionGenerationSpaceORM.collection_generation == collection_generation,
                    )
                )
            ).scalar_one()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="embedding_space.bind") from exc
        if bound != space_id:
            raise EmbeddingSpaceCompatibilityError(
                f"Collection generation {collection_generation} is already bound to another "
                "embedding space; generation bindings are immutable."
            )

    async def get_generation_space(
        self,
        tenant_id: UUID,
        collection_id: UUID,
        collection_generation: int,
    ) -> EmbeddingSpaceRecord | None:
        try:
            row = (
                await self._session.execute(
                    select(EmbeddingSpaceORM)
                    .join(
                        CollectionGenerationSpaceORM,
                        CollectionGenerationSpaceORM.embedding_space_id == EmbeddingSpaceORM.id,
                    )
                    .where(
                        CollectionGenerationSpaceORM.tenant_id == tenant_id,
                        CollectionGenerationSpaceORM.collection_id == collection_id,
                        CollectionGenerationSpaceORM.collection_generation == collection_generation,
                    )
                    .execution_options(populate_existing=True)
                )
            ).scalar_one_or_none()
            return space_from_orm(row) if row is not None else None
        except Exception as exc:
            raise translate_postgres_error(
                exc, operation="embedding_space.get_generation_space"
            ) from exc

    async def list_collection_spaces(
        self, tenant_id: UUID, collection_id: UUID
    ) -> dict[int, EmbeddingSpaceRecord]:
        try:
            rows = (
                await self._session.execute(
                    select(CollectionGenerationSpaceORM.collection_generation, EmbeddingSpaceORM)
                    .join(
                        EmbeddingSpaceORM,
                        CollectionGenerationSpaceORM.embedding_space_id == EmbeddingSpaceORM.id,
                    )
                    .where(
                        CollectionGenerationSpaceORM.tenant_id == tenant_id,
                        CollectionGenerationSpaceORM.collection_id == collection_id,
                    )
                )
            ).all()
            return {int(gen): space_from_orm(space) for gen, space in rows}
        except Exception as exc:
            raise translate_postgres_error(
                exc, operation="embedding_space.list_collection_spaces"
            ) from exc

    async def set_collection_space(
        self, tenant_id: UUID, collection_id: UUID, space: EmbeddingSpaceRecord | None
    ) -> None:
        values: dict[str, Any] = {
            "embedding_space_id": space.id if space is not None else None,
            "updated_at": datetime.now(UTC),
        }
        if space is not None:
            values.update(
                embedding_provider=space.spec.provider,
                embedding_model=space.spec.model,
                vector_dimension=space.spec.dimension,
            )
        try:
            await self._session.execute(
                update(CollectionORM)
                .where(CollectionORM.tenant_id == tenant_id, CollectionORM.id == collection_id)
                .values(**values)
            )
            await self._session.flush()
        except Exception as exc:
            raise translate_postgres_error(
                exc, operation="embedding_space.set_collection_space"
            ) from exc

    async def count_live_references(self, space_id: UUID) -> dict[str, int]:
        try:
            serving = (
                await self._session.execute(
                    select(func.count())
                    .select_from(CollectionORM)
                    .where(
                        CollectionORM.embedding_space_id == space_id,
                        CollectionORM.status != "deleting",
                    )
                )
            ).scalar_one()
            open_migrations = (
                await self._session.execute(
                    select(func.count())
                    .select_from(EmbeddingMigrationORM)
                    .where(
                        EmbeddingMigrationORM.status.in_(_OPEN_STATUSES),
                        or_(
                            EmbeddingMigrationORM.source_space_id == space_id,
                            EmbeddingMigrationORM.target_space_id == space_id,
                        ),
                    )
                )
            ).scalar_one()
            pending_cleanups = (
                await self._session.execute(
                    select(func.count())
                    .select_from(EmbeddingMigrationORM)
                    .where(
                        EmbeddingMigrationORM.finished_at.is_not(None),
                        EmbeddingMigrationORM.cleanup_completed_at.is_(None),
                        or_(
                            EmbeddingMigrationORM.source_space_id == space_id,
                            EmbeddingMigrationORM.target_space_id == space_id,
                        ),
                    )
                )
            ).scalar_one()
            return {
                "serving_collections": int(serving),
                "open_migrations": int(open_migrations),
                "pending_cleanups": int(pending_cleanups),
            }
        except Exception as exc:
            raise translate_postgres_error(
                exc, operation="embedding_space.count_live_references"
            ) from exc


class PostgresEmbeddingMigrationRepository(BaseEmbeddingMigrationRepository):
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def insert(self, migration: EmbeddingMigrationRecord) -> EmbeddingMigrationRecord:
        row = EmbeddingMigrationORM(
            id=migration.id,
            tenant_id=migration.tenant_id,
            collection_id=migration.collection_id,
            source_space_id=migration.source_space_id,
            target_space_id=migration.target_space_id,
            source_generation=migration.source_generation,
            target_generation=migration.target_generation,
            status=migration.status.value,
            requested_by=migration.requested_by,
            last_error=migration.last_error,
            verification=dict(migration.verification),
            created_at=ensure_utc(migration.created_at),
            updated_at=ensure_utc(migration.updated_at),
        )
        try:
            async with self._session.begin_nested():
                self._session.add(row)
                await self._session.flush()
        except Exception as exc:
            if _extract_sqlstate(exc) == "23505":
                raise EmbeddingMigrationConflictError(
                    "The collection already has an open embedding migration."
                ) from exc
            raise translate_postgres_error(exc, operation="embedding_migration.insert") from exc
        return migration_from_orm(row)

    async def get(
        self, migration_id: UUID, *, for_update: bool = False
    ) -> EmbeddingMigrationRecord | None:
        try:
            stmt = (
                select(EmbeddingMigrationORM)
                .where(EmbeddingMigrationORM.id == migration_id)
                .execution_options(populate_existing=True)
            )
            if for_update:
                stmt = stmt.with_for_update()
            row = (await self._session.execute(stmt)).scalar_one_or_none()
            return migration_from_orm(row) if row is not None else None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="embedding_migration.get") from exc

    async def get_open(
        self, tenant_id: UUID, collection_id: UUID
    ) -> EmbeddingMigrationRecord | None:
        try:
            row = (
                await self._session.execute(
                    select(EmbeddingMigrationORM)
                    .where(
                        EmbeddingMigrationORM.tenant_id == tenant_id,
                        EmbeddingMigrationORM.collection_id == collection_id,
                        EmbeddingMigrationORM.status.in_(_OPEN_STATUSES),
                    )
                    .execution_options(populate_existing=True)
                )
            ).scalar_one_or_none()
            return migration_from_orm(row) if row is not None else None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="embedding_migration.get_open") from exc

    async def list_migrations(
        self,
        *,
        tenant_id: UUID | None = None,
        collection_id: UUID | None = None,
        statuses: tuple[EmbeddingMigrationStatus, ...] | None = None,
    ) -> list[EmbeddingMigrationRecord]:
        try:
            stmt = select(EmbeddingMigrationORM).order_by(
                EmbeddingMigrationORM.created_at.desc(), EmbeddingMigrationORM.id.asc()
            )
            if tenant_id is not None:
                stmt = stmt.where(EmbeddingMigrationORM.tenant_id == tenant_id)
            if collection_id is not None:
                stmt = stmt.where(EmbeddingMigrationORM.collection_id == collection_id)
            if statuses:
                stmt = stmt.where(EmbeddingMigrationORM.status.in_([s.value for s in statuses]))
            rows = (await self._session.execute(stmt)).scalars().all()
            return [migration_from_orm(row) for row in rows]
        except Exception as exc:
            raise translate_postgres_error(exc, operation="embedding_migration.list") from exc

    async def update(self, migration_id: UUID, **fields: Any) -> EmbeddingMigrationRecord:
        unknown = set(fields) - _MIGRATION_COLUMNS
        if unknown:
            raise ValueError(f"Unknown migration fields: {sorted(unknown)}")
        values = {
            key: (value.value if isinstance(value, EmbeddingMigrationStatus) else value)
            for key, value in fields.items()
        }
        values["updated_at"] = datetime.now(UTC)
        try:
            row = (
                await self._session.execute(
                    update(EmbeddingMigrationORM)
                    .where(EmbeddingMigrationORM.id == migration_id)
                    .values(**values)
                    .returning(EmbeddingMigrationORM)
                    .execution_options(populate_existing=True)
                )
            ).scalar_one_or_none()
            await self._session.flush()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="embedding_migration.update") from exc
        if row is None:
            raise EmbeddingMigrationNotFoundError(f"Embedding migration {migration_id} not found.")
        return migration_from_orm(row)

    async def max_target_generation(self, tenant_id: UUID, collection_id: UUID) -> int:
        try:
            value = (
                await self._session.execute(
                    select(
                        func.coalesce(func.max(EmbeddingMigrationORM.target_generation), 0)
                    ).where(
                        EmbeddingMigrationORM.tenant_id == tenant_id,
                        EmbeddingMigrationORM.collection_id == collection_id,
                    )
                )
            ).scalar_one()
            return int(value)
        except Exception as exc:
            raise translate_postgres_error(
                exc, operation="embedding_migration.max_target_generation"
            ) from exc


# ------------------------------------------------------------------------------------
# Set-based helpers used by the migration service (single statements, no N+1 loops)
# ------------------------------------------------------------------------------------


async def max_collection_generation(
    session: AsyncSession, *, tenant_id: UUID, collection_id: UUID
) -> int:
    """Highest collection generation any document version of the collection ever used."""
    try:
        value = (
            await session.execute(
                select(func.coalesce(func.max(DocumentVersionORM.collection_generation), 0)).where(
                    DocumentVersionORM.tenant_id == tenant_id,
                    DocumentVersionORM.collection_id == collection_id,
                )
            )
        ).scalar_one()
        return int(value)
    except Exception as exc:
        raise translate_postgres_error(exc, operation="max_collection_generation") from exc


async def latest_generation_versions(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    collection_id: UUID,
    collection_generation: int,
) -> dict[UUID, DocumentVersionRecord]:
    """Newest version (any status) per live document within one collection generation."""
    try:
        stmt = (
            select(DocumentVersionORM)
            .join(
                DocumentORM,
                (DocumentORM.tenant_id == DocumentVersionORM.tenant_id)
                & (DocumentORM.collection_id == DocumentVersionORM.collection_id)
                & (DocumentORM.id == DocumentVersionORM.document_id),
            )
            .where(
                DocumentVersionORM.tenant_id == tenant_id,
                DocumentVersionORM.collection_id == collection_id,
                DocumentVersionORM.collection_generation == collection_generation,
                DocumentORM.deleted_at.is_(None),
            )
            .order_by(DocumentVersionORM.document_id, DocumentVersionORM.generation.desc())
            .distinct(DocumentVersionORM.document_id)
            .execution_options(populate_existing=True)
        )
        rows = (await session.execute(stmt)).scalars().all()
        return {row.document_id: version_from_orm(row) for row in rows}
    except Exception as exc:
        raise translate_postgres_error(exc, operation="latest_generation_versions") from exc


async def live_document_ids(
    session: AsyncSession, *, tenant_id: UUID, collection_id: UUID
) -> list[UUID]:
    """Documents that are not deleted (they must exist in any generation that serves)."""
    try:
        rows = (
            await session.execute(
                select(DocumentORM.id)
                .where(
                    DocumentORM.tenant_id == tenant_id,
                    DocumentORM.collection_id == collection_id,
                    DocumentORM.deleted_at.is_(None),
                )
                .order_by(DocumentORM.id)
            )
        ).scalars()
        return list(rows)
    except Exception as exc:
        raise translate_postgres_error(exc, operation="live_document_ids") from exc


async def live_document_ids_after(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    collection_id: UUID,
    after: UUID | None,
    limit: int,
) -> list[UUID]:
    """One keyset page of live documents in id order, strictly after ``after``.

    Used by the online migration backfill. The page is read in the batch's own
    transaction, so a document committed before the migration was initialized is either
    on a page at or after the cursor, or was already covered by an earlier committed
    batch. Documents created later are dual-staged by ingestion instead.
    """
    if limit <= 0:
        return []
    try:
        stmt = (
            select(DocumentORM.id)
            .where(
                DocumentORM.tenant_id == tenant_id,
                DocumentORM.collection_id == collection_id,
                DocumentORM.deleted_at.is_(None),
            )
            .order_by(DocumentORM.id)
            .limit(limit)
        )
        if after is not None:
            stmt = stmt.where(DocumentORM.id > after)
        return list((await session.execute(stmt)).scalars())
    except Exception as exc:
        raise translate_postgres_error(exc, operation="live_document_ids_after") from exc


async def supersede_generation_versions(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    collection_id: UUID,
    collection_generation: int,
) -> int:
    """Retire every not-yet-superseded version of one collection generation.

    Late worker events for these versions are then skipped, and a worker that is already
    mid-flight deletes its own fresh points when it re-checks before activation.
    """
    try:
        ids = (
            await session.execute(
                update(DocumentVersionORM)
                .where(
                    DocumentVersionORM.tenant_id == tenant_id,
                    DocumentVersionORM.collection_id == collection_id,
                    DocumentVersionORM.collection_generation == collection_generation,
                    DocumentVersionORM.status != DocumentVersionStatus.SUPERSEDED.value,
                )
                .values(status=DocumentVersionStatus.SUPERSEDED.value)
                .returning(DocumentVersionORM.id)
            )
        ).scalars()
        count = len(list(ids))
        await session.flush()
        return count
    except Exception as exc:
        raise translate_postgres_error(exc, operation="supersede_generation_versions") from exc


async def dead_letter_upsert_events(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    collection_id: UUID,
    collection_generation: int,
) -> list[UUID]:
    """Dead-lettered upsert events of one collection generation (replayable)."""
    try:
        rows = (
            await session.execute(
                select(OutboxEventORM.event_id)
                .where(
                    OutboxEventORM.tenant_id == tenant_id,
                    OutboxEventORM.collection_id == collection_id,
                    OutboxEventORM.collection_generation == collection_generation,
                    OutboxEventORM.event_type == OutboxEventType.UPSERT_VERSION_CHUNKS.value,
                    OutboxEventORM.status == OutboxEventStatus.DEAD_LETTER.value,
                )
                .order_by(OutboxEventORM.sequence_id)
            )
        ).scalars()
        return list(rows)
    except Exception as exc:
        raise translate_postgres_error(exc, operation="dead_letter_upsert_events") from exc


async def list_version_chunk_ids(
    session: AsyncSession, *, tenant_id: UUID, version_ids: Sequence[UUID]
) -> dict[UUID, list[Any]]:
    """Chunk identity rows per version (for computing deterministic point ids)."""
    if not version_ids:
        return {}
    try:
        rows: Sequence[Any] = (
            await session.execute(
                select(
                    ChunkORM.version_id,
                    ChunkORM.id,
                    ChunkORM.document_id,
                    ChunkORM.collection_generation,
                    ChunkORM.generation,
                ).where(
                    ChunkORM.tenant_id == tenant_id,
                    ChunkORM.version_id.in_(list(version_ids)),
                )
            )
        ).all()
        out: dict[UUID, list[Any]] = {}
        for row in rows:
            out.setdefault(row[0], []).append(row)
        return out
    except Exception as exc:
        raise translate_postgres_error(exc, operation="list_version_chunk_ids") from exc


async def inflight_upsert_version_ids(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    collection_id: UUID,
    collection_generation: int,
) -> set[str]:
    """Version ids whose upsert event is still pending or being published."""
    try:
        rows: Any = (
            await session.execute(
                select(OutboxEventORM.payload["version_id"].astext).where(
                    OutboxEventORM.tenant_id == tenant_id,
                    OutboxEventORM.collection_id == collection_id,
                    OutboxEventORM.collection_generation == collection_generation,
                    OutboxEventORM.event_type == OutboxEventType.UPSERT_VERSION_CHUNKS.value,
                    OutboxEventORM.status.in_(
                        [OutboxEventStatus.PENDING.value, OutboxEventStatus.PROCESSING.value]
                    ),
                )
            )
        ).scalars()
        return {str(v) for v in rows if v}
    except Exception as exc:
        raise translate_postgres_error(exc, operation="inflight_upsert_version_ids") from exc


async def set_collection_serving_state(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    collection_id: UUID,
    expected_generation: int,
    active_generation: int,
    space: EmbeddingSpaceRecord,
    status: str,
    migration_metadata: dict[str, Any] | None,
) -> bool:
    """Atomically set the serving generation, its space and the migration marker.

    Compare-and-set on ``expected_generation`` so a concurrent transition cannot be
    overwritten. ``migration_metadata`` None clears the marker (no dual-write).
    """
    try:
        row = (
            await session.execute(
                select(CollectionORM)
                .where(
                    CollectionORM.tenant_id == tenant_id,
                    CollectionORM.id == collection_id,
                    CollectionORM.active_generation == expected_generation,
                )
                .execution_options(populate_existing=True)
            )
        ).scalar_one_or_none()
        if row is None:
            return False
        meta = dict(row.metadata_json or {})
        meta.pop("migration", None)
        if migration_metadata is not None:
            meta["migration"] = dict(migration_metadata)
        row.active_generation = active_generation
        row.embedding_space_id = space.id
        row.embedding_provider = space.spec.provider
        row.embedding_model = space.spec.model
        row.vector_dimension = space.spec.dimension
        row.status = status
        row.metadata_json = meta
        row.updated_at = datetime.now(UTC)
        await session.flush()
        return True
    except Exception as exc:
        raise translate_postgres_error(exc, operation="set_collection_serving_state") from exc
