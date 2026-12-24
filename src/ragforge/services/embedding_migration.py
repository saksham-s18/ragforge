"""Zero-downtime migration of tenant collections between versioned embedding spaces.

Lifecycle (durable in ``embedding_migrations``; every step is idempotent / resumable):

``start``     Initialize (one short transaction): allocate a fresh collection generation
              bound to the target space and switch the collection to ``migrating``, so
              every later ingestion, update and deletion is dual-staged into the target.
              Then ``backfill``.
``backfill``  (M1.8, online) Stage a copy of every document that existed at
              initialization, in bounded batches. Each batch is one transaction that
              moves a durable keyset cursor together with the copies it staged, so a
              crash resumes exactly where the last commit left off. Batches hold the
              collection only FOR SHARE (ingestion keeps running) and lock just the
              documents they copy. Workers re-embed in the background with the target
              provider and write only to the target space's own index.
``verify``    Check the next-to-serve generation is complete: every live document's
              newest version there is ACTIVE *and* every one of its points exists in
              that space's index.
``activate``  Verify, then atomically (one transaction, compare-and-set) switch the
              serving generation and space. The source generation stays indexed and is
              kept current by dual-writing, so ``rollback`` is lossless.
``rollback``  Before activation: abandon the target. After: verify the retained source
              is complete and switch back atomically.
``retire``    Stop dual-writing, then delete only the points of the non-serving
              generation from its index (never other tenants, never other generations).
``retry``     Replay dead-lettered events and re-enqueue documents whose versions are
              unindexed or whose points are missing (partial upserts, lost writes).

PostgreSQL stays authoritative for content, generations and the serving space; Qdrant is
a rebuildable projection that is verified before it ever serves.
"""

import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4, uuid5

from ragforge.adapters.postgres import (
    acquire_document_lock,
    get_collection,
    get_latest_version_for_collection_generation,
    refresh_after_lock,
)
from ragforge.adapters.postgres.embedding_spaces import (
    dead_letter_upsert_events,
    inflight_upsert_version_ids,
    latest_generation_versions,
    list_version_chunk_ids,
    live_document_ids,
    live_document_ids_after,
    max_collection_generation,
    set_collection_serving_state,
    supersede_generation_versions,
)
from ragforge.adapters.postgres.unit_of_work import PostgresUnitOfWork
from ragforge.adapters.vector_stores.qdrant import QdrantVectorStore, generate_qdrant_point_id
from ragforge.domain.enums import (
    DocumentLifecycleStatus,
    DocumentVersionStatus,
    EmbeddingMigrationStatus,
    EmbeddingSpaceStatus,
    OutboxEventType,
)
from ragforge.domain.exceptions import (
    EmbeddingMigrationConflictError,
    EmbeddingMigrationNotFoundError,
    EmbeddingMigrationNotReadyError,
    EmbeddingMigrationStateError,
    EmbeddingSpaceCompatibilityError,
    EmbeddingSpaceNotFoundError,
    EmbeddingSpaceStateError,
)
from ragforge.domain.models import (
    CollectionRecord,
    DocumentVersionRecord,
    EmbeddingMigrationRecord,
    EmbeddingSpaceRecord,
    EmbeddingSpaceSpec,
    EventEnvelope,
    OutboxEventRecord,
)
from ragforge.ports.embedding_spaces import BaseEmbeddingSpaceRegistry
from ragforge.ports.embeddings import BaseEmbeddingProvider
from ragforge.services.distributed_ingestion import (
    RAGFORGE_TENANT_NAMESPACE,
    DistributedIngestionService,
    migration_shadow_generation,
)

logger = logging.getLogger("ragforge.embedding_migrations")

# Adoption re-embeds this many stored chunks with the space's provider and requires each
# to match the stored vector: proves the index really holds *this* model's vectors.
ADOPTION_PROVENANCE_SAMPLE = 8
ADOPTION_MIN_COSINE = 0.99

# Reconstructions staged by one retry call. A retry holds the migration row (FOR UPDATE)
# and the collection (FOR SHARE) for its whole transaction, which delays activation,
# rollback and retirement (not ingestion or queries); measured at roughly 25 ms per
# document, so this bounds one call to about 10-15 s. The rest is reported as
# ``deferred`` and stays pending (verify keeps refusing) until retry runs again.
RETRY_MAX_RECONSTRUCTIONS = 500

# Documents covered per online-backfill transaction (M1.8). A batch holds the migration
# row FOR UPDATE (delaying only activate/rollback/retire/retry of this migration) and the
# locks of the documents it copies (an ingestion of one of them waits for the batch);
# ingestion of every other document is unaffected. At roughly 25-30 ms per copied
# document, 100 bounds one batch to about 3 s.
BACKFILL_BATCH_SIZE = 100


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return -1.0
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else -1.0
    return sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb)


async def check_vector_provenance(
    store: QdrantVectorStore,
    provider: BaseEmbeddingProvider,
    samples: list[tuple[UUID, str]],
    *,
    min_cosine: float = ADOPTION_MIN_COSINE,
) -> None:
    """Refuse unless every sampled stored vector equals the provider's embedding.

    ``samples`` are (point id, chunk content). Cosine similarity is used so the check is
    independent of the index distance (cosine indexes store normalized vectors).
    """
    if not samples:
        return
    stored = await store.point_vectors([pid for pid, _ in samples])
    fresh = await provider.embed_texts([content for _, content in samples])
    for (pid, _content), vector in zip(samples, fresh, strict=True):
        existing = stored.get(pid)
        if existing is None or _cosine(existing, vector) < min_cosine:
            raise EmbeddingSpaceCompatibilityError(
                "Stored vectors were not produced by this embedding space's provider/model; "
                "refusing to bind the collection to it."
            )


_SAMPLE_LIMIT = 20
_NAME_SANITIZE_RE = re.compile(r"[^a-z0-9_.-]+")


@dataclass(frozen=True)
class GenerationVerification:
    """Completeness of one collection generation in its embedding space's index."""

    collection_generation: int
    space_id: UUID
    live_documents: int
    ready_documents: int
    pending_document_ids: list[UUID]
    missing_point_document_ids: list[UUID]
    expected_points: int
    missing_points: int
    verified_at: datetime
    # document id -> verified version id (used to detect changes before switching).
    verified_versions: dict[UUID, UUID] = field(default_factory=dict, repr=False)

    @property
    def complete(self) -> bool:
        return not self.pending_document_ids and self.missing_points == 0

    def summary(self) -> dict[str, Any]:
        return {
            "collection_generation": self.collection_generation,
            "space_id": str(self.space_id),
            "complete": self.complete,
            "live_documents": self.live_documents,
            "ready_documents": self.ready_documents,
            "pending_documents": len(self.pending_document_ids),
            "pending_sample": [str(d) for d in self.pending_document_ids[:_SAMPLE_LIMIT]],
            "documents_with_missing_points": len(self.missing_point_document_ids),
            "expected_points": self.expected_points,
            "missing_points": self.missing_points,
            "verified_at": self.verified_at.isoformat(),
        }


def default_space_name(spec: EmbeddingSpaceSpec) -> str:
    model = _NAME_SANITIZE_RE.sub("-", spec.model.lower()).strip("-") or "model"
    return f"{spec.provider}-{model}-{spec.dimension}-{spec.fingerprint[:8]}"[:255]


def default_qdrant_collection(spec: EmbeddingSpaceSpec) -> str:
    return f"ragforge_es_{spec.fingerprint[:24]}"


class EmbeddingMigrationService:
    """Operator-facing embedding-space registry management and migration lifecycle."""

    def __init__(
        self,
        uow_factory: Callable[[], PostgresUnitOfWork],
        registry: BaseEmbeddingSpaceRegistry,
        *,
        ingestion: DistributedIngestionService | None = None,
        clock: Callable[[], datetime] | None = None,
        verify_batch_size: int = 256,
    ) -> None:
        self._uow_factory = uow_factory
        self._registry = registry
        self._ingestion = ingestion or DistributedIngestionService(uow_factory)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._verify_batch_size = max(1, verify_batch_size)

    # ------------------------------------------------------------------------------
    # Embedding spaces
    # ------------------------------------------------------------------------------

    async def register_space(
        self,
        spec: EmbeddingSpaceSpec,
        *,
        name: str | None = None,
        qdrant_collection: str | None = None,
    ) -> EmbeddingSpaceRecord:
        """Register a space after proving its provider and index are compatible.

        The provider is built and its real output dimension checked; the space's Qdrant
        collection is created (or, if it exists, its dimension and distance verified)
        before anything is written to PostgreSQL.
        """
        record = EmbeddingSpaceRecord(
            id=uuid4(),
            name=(name or default_space_name(spec)).strip(),
            spec=spec,
            fingerprint=spec.fingerprint,
            qdrant_collection=qdrant_collection or default_qdrant_collection(spec),
            created_at=self._clock(),
        )
        await self._registry.runtime(record)
        async with self._uow_factory() as uow:
            saved = await uow.embedding_spaces.insert(record)
            await uow.commit()
        logger.info(
            "Registered embedding space name=%s provider=%s model=%s dim=%d distance=%s index=%s",
            saved.name,
            spec.provider,
            spec.model,
            spec.dimension,
            spec.distance.value,
            saved.qdrant_collection,
        )
        return saved

    async def list_spaces(self) -> list[EmbeddingSpaceRecord]:
        async with self._uow_factory() as uow:
            spaces = await uow.embedding_spaces.list_spaces()
            await uow.commit()
        return spaces

    async def get_space(self, ref: str | UUID) -> EmbeddingSpaceRecord:
        async with self._uow_factory() as uow:
            space = await self._resolve_space(uow, ref)
            await uow.commit()
        return space

    @staticmethod
    async def _resolve_space(uow: PostgresUnitOfWork, ref: str | UUID) -> EmbeddingSpaceRecord:
        space: EmbeddingSpaceRecord | None = None
        if isinstance(ref, UUID):
            space = await uow.embedding_spaces.get(ref)
        else:
            try:
                space = await uow.embedding_spaces.get(UUID(ref))
            except ValueError:
                space = None
            if space is None:
                space = await uow.embedding_spaces.get_by_name(ref)
        if space is None:
            raise EmbeddingSpaceNotFoundError(f"Embedding space '{ref}' not found.")
        return space

    async def retire_space(self, ref: str | UUID) -> EmbeddingSpaceRecord:
        """Retire a space and delete its index, only when nothing can still need it.

        Refused while any collection is served by it, any migration involving it is open
        or awaiting cleanup, or its index still holds any point at all (which would mean
        live data, e.g. unbound legacy collections sharing the index).
        """
        async with self._uow_factory() as uow:
            space = await self._resolve_space(uow, ref)
            refs = await uow.embedding_spaces.count_live_references(space.id)
            await uow.commit()
        if space.status == EmbeddingSpaceStatus.ACTIVE:
            if any(refs.values()):
                raise EmbeddingSpaceStateError(
                    f"Embedding space '{space.name}' is still in use: {refs}."
                )
            store = await self._store(space)
            remaining = await store.count_points()
            if remaining:
                raise EmbeddingSpaceStateError(
                    f"Embedding space '{space.name}' index still holds {remaining} point(s); "
                    "refusing to delete it."
                )
            async with self._uow_factory() as uow:
                # Lock the row FIRST, then re-count: anything that starts referencing the
                # space holds FOR SHARE on it, so it either committed before this lock
                # (and is counted) or will see the space retired after it.
                await uow.embedding_spaces.get(space.id, lock="update")
                refs = await uow.embedding_spaces.count_live_references(space.id)
                if any(refs.values()):
                    raise EmbeddingSpaceStateError(
                        f"Embedding space '{space.name}' is still in use: {refs}."
                    )
                await uow.embedding_spaces.mark_retired(space.id, self._clock())
                await uow.commit()
        # Also resumes an interrupted retirement (space retired, index not yet deleted).
        await self._registry.drop_index(space)
        logger.warning(
            "Retired embedding space name=%s index=%s", space.name, space.qdrant_collection
        )
        return await self.get_space(space.id)

    # ------------------------------------------------------------------------------
    # Adoption of pre-M1.5 (unbound) collections
    # ------------------------------------------------------------------------------

    async def adopt_collection(
        self, *, tenant_id: UUID, collection_id: UUID, space_ref: str | UUID
    ) -> GenerationVerification:
        """Bind an unbound collection's serving generation to a space holding its vectors.

        Binding happens only if every active chunk's point is verified to exist in the
        space's index and nothing changed between verification and the binding.
        """
        async with self._uow_factory() as uow:
            col = await get_collection(
                uow.session, tenant_id=tenant_id, collection_id=collection_id
            )
            space = await self._resolve_space(uow, space_ref)
            await uow.commit()
        col = self._require_collection(col)
        if col.embedding_space_id is not None:
            raise EmbeddingMigrationStateError("Collection is already bound to an embedding space.")
        if col.status != "active":
            raise EmbeddingMigrationStateError(f"Collection is '{col.status}', not 'active'.")
        if space.dimension != col.vector_dimension:
            raise EmbeddingSpaceCompatibilityError(
                f"Embedding space '{space.name}' has dimension {space.dimension}; the "
                f"collection was indexed with {col.vector_dimension}."
            )
        verification = await self._verify_generation(col, col.active_generation, space)
        if not verification.complete:
            raise EmbeddingMigrationNotReadyError(
                f"Collection is not completely present in '{space.name}': {verification.summary()}"
            )
        # Presence is not provenance: the points could have been written by another model
        # of the same dimension. Re-embed a sample and compare with what is stored.
        samples: list[tuple[UUID, str]] = []
        async with self._uow_factory() as uow:
            for version_id in list(verification.verified_versions.values()):
                if len(samples) >= ADOPTION_PROVENANCE_SAMPLE:
                    break
                for chunk in await uow.chunks.list_by_version(tenant_id, version_id):
                    samples.append(
                        (
                            generate_qdrant_point_id(
                                tenant_id=tenant_id,
                                collection_id=collection_id,
                                document_id=chunk.document_id,
                                collection_generation=chunk.collection_generation,
                                document_generation=chunk.generation,
                                chunk_id=chunk.id,
                            ),
                            chunk.content,
                        )
                    )
                    break  # one chunk per document spreads the sample
            await uow.commit()
        runtime = await self._registry.runtime(space)
        await check_vector_provenance(await self._store(space), runtime.provider, samples)
        async with self._uow_factory() as uow:
            locked = self._require_collection(
                await get_collection(
                    uow.session, tenant_id=tenant_id, collection_id=collection_id, lock="update"
                )
            )
            if (
                locked.embedding_space_id is not None
                or locked.status != "active"
                or locked.active_generation != col.active_generation
            ):
                raise EmbeddingMigrationStateError("Collection changed during adoption; retry.")
            locked_space = await uow.embedding_spaces.get(space.id, lock="share")
            if locked_space is None or locked_space.status != EmbeddingSpaceStatus.ACTIVE:
                raise EmbeddingSpaceStateError(f"Embedding space '{space.name}' is retired.")
            await self._require_unchanged(
                uow, locked, locked.active_generation, locked.active_generation, verification
            )
            await uow.embedding_spaces.bind_generation(
                tenant_id, collection_id, locked.active_generation, space.id
            )
            await uow.embedding_spaces.set_collection_space(tenant_id, collection_id, space)
            await uow.commit()
        logger.info(
            "Adopted collection tenant=%s collection=%s cg=%d into space=%s",
            tenant_id,
            collection_id,
            col.active_generation,
            space.name,
        )
        return verification

    # ------------------------------------------------------------------------------
    # Migration lifecycle
    # ------------------------------------------------------------------------------

    async def start(
        self,
        *,
        tenant_id: UUID,
        collection_id: UUID,
        target_space_ref: str | UUID,
        requested_by: str,
        correlation_id: UUID | None = None,
        backfill: bool = True,
        backfill_batch_size: int = BACKFILL_BATCH_SIZE,
    ) -> EmbeddingMigrationRecord:
        """Initialize a migration, then (unless ``backfill=False``) run its backfill.

        Only the initialization holds the collection FOR UPDATE, for a constant number
        of statements; the backfill never does. If the backfill is interrupted, the
        migration stays ``running`` with a durable cursor: ``backfill`` (CLI ``resume``)
        or ``retry`` continues it, and activation refuses until it has completed.
        """
        if backfill_batch_size < 1:
            raise ValueError("backfill_batch_size must be at least 1.")
        async with self._uow_factory() as uow:
            target = await self._resolve_space(uow, target_space_ref)
            await uow.commit()
        # Build/verify the target provider and index BEFORE taking any lock.
        await self._registry.runtime(target)

        now = self._clock()
        async with self._uow_factory() as uow:
            col = self._require_collection(
                await get_collection(
                    uow.session, tenant_id=tenant_id, collection_id=collection_id, lock="update"
                )
            )
            if await uow.embedding_migrations.get_open(tenant_id, collection_id) is not None:
                raise EmbeddingMigrationConflictError(
                    "The collection already has an open embedding migration."
                )
            if col.status != "active":
                raise EmbeddingMigrationStateError(
                    f"Collection is '{col.status}'; a migration needs an 'active' collection."
                )
            source = await uow.embedding_spaces.get_generation_space(
                tenant_id, collection_id, col.active_generation
            )
            if source is None:
                raise EmbeddingMigrationStateError(
                    "Collection is not bound to an embedding space; adopt it first "
                    "('ragforge embeddings adopt')."
                )
            # FOR SHARE: serializes with retire_space, which locks the row FOR UPDATE
            # before counting references, so a retirement can never miss this migration.
            locked_target = await uow.embedding_spaces.get(target.id, lock="share")
            if locked_target is None:
                raise EmbeddingSpaceNotFoundError(f"Embedding space '{target.name}' not found.")
            target = locked_target
            if target.status != EmbeddingSpaceStatus.ACTIVE:
                raise EmbeddingSpaceStateError(f"Embedding space '{target.name}' is retired.")
            if target.id == source.id:
                raise EmbeddingMigrationStateError("Collection is already served by that space.")
            target_generation = 1 + max(
                col.active_generation,
                await max_collection_generation(
                    uow.session, tenant_id=tenant_id, collection_id=collection_id
                ),
                await uow.embedding_migrations.max_target_generation(tenant_id, collection_id),
            )
            migration = await uow.embedding_migrations.insert(
                EmbeddingMigrationRecord(
                    id=uuid4(),
                    tenant_id=tenant_id,
                    collection_id=collection_id,
                    source_space_id=source.id,
                    target_space_id=target.id,
                    source_generation=col.active_generation,
                    target_generation=target_generation,
                    status=EmbeddingMigrationStatus.RUNNING,
                    requested_by=requested_by,
                    created_at=now,
                    updated_at=now,
                )
            )
            await uow.embedding_spaces.bind_generation(
                tenant_id, collection_id, target_generation, target.id
            )
            await self._ingestion.enter_collection_migration(
                uow,
                collection=col,
                target_generation=target_generation,
                target_embedding_provider=target.spec.provider,
                target_embedding_model=target.spec.model,
                target_vector_dimension=target.dimension,
                migration_metadata=self._marker(migration, phase="build"),
            )
            await uow.commit()
        logger.info(
            "Initialized embedding migration id=%s tenant=%s collection=%s %s(cg=%d) -> "
            "%s(cg=%d) by=%s correlation_id=%s",
            migration.id,
            tenant_id,
            collection_id,
            source.name,
            migration.source_generation,
            target.name,
            target_generation,
            requested_by,
            correlation_id,
        )
        if backfill:
            await self.backfill(migration.id, batch_size=backfill_batch_size)
        return await self.get(migration.id)

    async def backfill(
        self,
        migration_id: UUID,
        *,
        batch_size: int = BACKFILL_BATCH_SIZE,
        max_batches: int | None = None,
    ) -> dict[str, Any]:
        """Stage target copies of pre-existing documents in bounded, resumable batches.

        Idempotent and safe to run concurrently with itself (batches serialize on the
        migration row and re-read the cursor under that lock), with ingestion, updates
        and deletions (per-document locks; already dual-staged documents are skipped),
        and with rollback (a rolled-back migration stops the next batch). Returns
        progress; ``complete`` is True once every document has been covered.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        if max_batches is not None and max_batches < 0:
            raise ValueError("max_batches must not be negative.")
        migration = await self.get(migration_id)
        if migration.backfill_complete:
            return self._backfill_result(migration, batches=0, scanned=0, staged=0, seconds=0.0)
        if migration.status != EmbeddingMigrationStatus.RUNNING:
            raise EmbeddingMigrationStateError(
                f"Migration is '{migration.status.value}'; its backfill cannot continue."
            )
        _col, target = await self._load(migration, migration.target_generation)
        started = self._clock()
        batches = scanned = staged = 0
        while max_batches is None or batches < max_batches:
            batch_scanned, batch_staged, migration = await self._backfill_batch(
                migration, target, batch_size
            )
            batches += 1
            scanned += batch_scanned
            staged += batch_staged
            logger.info(
                "Backfill batch migration=%s cg=%d scanned=%d staged=%d total_staged=%d "
                "complete=%s",
                migration.id,
                migration.target_generation,
                batch_scanned,
                batch_staged,
                migration.backfill_staged,
                migration.backfill_complete,
            )
            if migration.backfill_complete:
                break
        seconds = (self._clock() - started).total_seconds()
        result = self._backfill_result(
            migration, batches=batches, scanned=scanned, staged=staged, seconds=seconds
        )
        logger.info("Backfill run migration=%s %s", migration.id, result)
        return result

    async def _backfill_batch(
        self, migration: EmbeddingMigrationRecord, target: EmbeddingSpaceRecord, batch_size: int
    ) -> tuple[int, int, EmbeddingMigrationRecord]:
        now = self._clock()
        async with self._uow_factory() as uow:
            # Same lock order as retry/activate/rollback/retire: the migration row first
            # (serializes concurrent backfills and transitions, and re-reads the cursor),
            # then the collection FOR SHARE, which ingestion also takes and which only an
            # activation, rollback or retirement (FOR UPDATE) excludes.
            locked = await self._lock_for_transition(
                uow, migration, EmbeddingMigrationStatus.RUNNING
            )
            if locked.backfill_complete:
                await uow.commit()
                return 0, 0, locked
            col = self._require_retry_target(
                await get_collection(
                    uow.session,
                    tenant_id=locked.tenant_id,
                    collection_id=locked.collection_id,
                    lock="share",
                ),
                locked,
                locked.target_generation,
            )
            page = await live_document_ids_after(
                uow.session,
                tenant_id=locked.tenant_id,
                collection_id=locked.collection_id,
                after=locked.backfill_cursor,
                limit=batch_size,
            )
            staged = 0
            for document_id in page:
                # Per-document lock + re-read + content comparison: a document that an
                # ingestion already dual-staged (same content) is skipped, never copied
                # twice, and a deleted one is never resurrected.
                if await self._reconstruct_document(
                    uow, col, locked, locked.target_generation, target, document_id, now, log=False
                ):
                    staged += 1
            updated = await uow.embedding_migrations.update(
                locked.id,
                backfill_cursor=page[-1] if page else locked.backfill_cursor,
                backfill_staged=locked.backfill_staged + staged,
                backfill_completed_at=now if len(page) < batch_size else None,
            )
            await uow.commit()
        return len(page), staged, updated

    @staticmethod
    def _backfill_result(
        migration: EmbeddingMigrationRecord,
        *,
        batches: int,
        scanned: int,
        staged: int,
        seconds: float,
    ) -> dict[str, Any]:
        return {
            "migration_id": str(migration.id),
            "complete": migration.backfill_complete,
            "batches": batches,
            "scanned": scanned,
            "staged": staged,
            "total_staged": migration.backfill_staged,
            "cursor": str(migration.backfill_cursor) if migration.backfill_cursor else None,
            "seconds": round(seconds, 3),
        }

    async def get(self, migration_id: UUID) -> EmbeddingMigrationRecord:
        async with self._uow_factory() as uow:
            migration = await uow.embedding_migrations.get(migration_id)
            await uow.commit()
        if migration is None:
            raise EmbeddingMigrationNotFoundError(f"Embedding migration {migration_id} not found.")
        return migration

    async def list_migrations(
        self, *, tenant_id: UUID | None = None, collection_id: UUID | None = None
    ) -> list[EmbeddingMigrationRecord]:
        async with self._uow_factory() as uow:
            items = await uow.embedding_migrations.list_migrations(
                tenant_id=tenant_id, collection_id=collection_id
            )
            await uow.commit()
        return items

    async def progress(self, migration_id: UUID) -> dict[str, Any]:
        """PostgreSQL-only progress of the generation being built or kept for rollback."""
        migration = await self.get(migration_id)
        out: dict[str, Any] = {
            "migration_id": str(migration.id),
            "status": migration.status.value,
            "tenant_id": str(migration.tenant_id),
            "collection_id": str(migration.collection_id),
            "source_space_id": str(migration.source_space_id),
            "target_space_id": str(migration.target_space_id),
            "source_generation": migration.source_generation,
            "target_generation": migration.target_generation,
            "serving_generation": migration.serving_generation,
            "last_error": migration.last_error,
            "last_verification": migration.verification or None,
            "cleanup_pending": migration.finished_at is not None
            and migration.cleanup_completed_at is None,
            "backfill_complete": migration.backfill_complete,
            "backfill_staged": migration.backfill_staged,
            "backfill_cursor": str(migration.backfill_cursor)
            if migration.backfill_cursor
            else None,
        }
        if migration.status not in (
            EmbeddingMigrationStatus.RUNNING,
            EmbeddingMigrationStatus.ACTIVATED,
        ):
            return out
        generation = migration.standby_generation
        async with self._uow_factory() as uow:
            col = self._require_collection(
                await get_collection(
                    uow.session,
                    tenant_id=migration.tenant_id,
                    collection_id=migration.collection_id,
                )
            )
            pending, ready, live = await self._pending_documents(uow, col, generation)
            dead = await dead_letter_upsert_events(
                uow.session,
                tenant_id=migration.tenant_id,
                collection_id=migration.collection_id,
                collection_generation=generation,
            )
            await uow.commit()
        out.update(
            {
                "standby_generation": generation,
                "live_documents": live,
                "ready_documents": len(ready),
                "pending_documents": len(pending),
                "dead_lettered_events": len(dead),
                "percent_ready": round(100.0 * len(ready) / live, 2) if live else 100.0,
            }
        )
        return out

    async def verify(self, migration_id: UUID) -> GenerationVerification:
        """Verify the generation that would serve next (target, or retained source)."""
        migration = await self.get(migration_id)
        if migration.status not in (
            EmbeddingMigrationStatus.RUNNING,
            EmbeddingMigrationStatus.ACTIVATED,
        ):
            raise EmbeddingMigrationStateError(
                f"Migration is '{migration.status.value}'; nothing left to verify."
            )
        col, space = await self._load(migration, migration.standby_generation)
        verification = await self._verify_generation(col, migration.standby_generation, space)
        await self._record_verification(migration.id, verification)
        return verification

    async def activate(self, migration_id: UUID) -> EmbeddingMigrationRecord:
        migration = await self.get(migration_id)
        if migration.status != EmbeddingMigrationStatus.RUNNING:
            raise EmbeddingMigrationStateError(
                f"Only a running migration can be activated (it is '{migration.status.value}')."
            )
        self._require_backfilled(migration)
        col, target = await self._load(migration, migration.target_generation)
        verification = await self._verify_generation(col, migration.target_generation, target)
        await self._record_verification(migration.id, verification)
        if not verification.complete:
            raise EmbeddingMigrationNotReadyError(
                f"Target generation is not completely indexed: {verification.summary()}"
            )
        now = self._clock()
        async with self._uow_factory() as uow:
            locked = await self._lock_for_transition(
                uow, migration, EmbeddingMigrationStatus.RUNNING
            )
            self._require_backfilled(locked)
            col = self._require_collection(
                await get_collection(
                    uow.session,
                    tenant_id=migration.tenant_id,
                    collection_id=migration.collection_id,
                    lock="update",
                )
            )
            self._require_marker(col, locked, expected_active=migration.source_generation)
            await self._require_unchanged(
                uow, col, migration.target_generation, migration.source_generation, verification
            )
            source = await self._resolve_space(uow, migration.source_space_id)
            switched = await set_collection_serving_state(
                uow.session,
                tenant_id=migration.tenant_id,
                collection_id=migration.collection_id,
                expected_generation=migration.source_generation,
                active_generation=migration.target_generation,
                space=target,
                # Keep dual-writing the source so a rollback loses nothing.
                status="migrating",
                migration_metadata=self._marker(
                    locked,
                    phase="retain",
                    shadow_generation=migration.source_generation,
                    shadow_space=source,
                ),
            )
            if not switched:
                raise EmbeddingMigrationStateError("Collection generation changed; retry.")
            await self._point_documents_at(uow, migration, migration.target_generation, now)
            updated = await uow.embedding_migrations.update(
                migration.id,
                status=EmbeddingMigrationStatus.ACTIVATED,
                activated_at=now,
                last_error=None,
            )
            await uow.commit()
        logger.warning(
            "Activated embedding migration id=%s tenant=%s collection=%s serving cg=%d "
            "(space=%s); previous cg=%d retained for rollback",
            migration.id,
            migration.tenant_id,
            migration.collection_id,
            migration.target_generation,
            target.name,
            migration.source_generation,
        )
        return updated

    async def rollback(self, migration_id: UUID) -> EmbeddingMigrationRecord:
        migration = await self.get(migration_id)
        now = self._clock()
        if migration.status == EmbeddingMigrationStatus.RUNNING:
            async with self._uow_factory() as uow:
                locked = await self._lock_for_transition(
                    uow, migration, EmbeddingMigrationStatus.RUNNING
                )
                col = self._require_collection(
                    await get_collection(
                        uow.session,
                        tenant_id=migration.tenant_id,
                        collection_id=migration.collection_id,
                        lock="update",
                    )
                )
                self._require_marker(col, locked, expected_active=migration.source_generation)
                source = await self._resolve_space(uow, migration.source_space_id)
                await set_collection_serving_state(
                    uow.session,
                    tenant_id=migration.tenant_id,
                    collection_id=migration.collection_id,
                    expected_generation=migration.source_generation,
                    active_generation=migration.source_generation,
                    space=source,
                    status="active",
                    migration_metadata=None,
                )
                await supersede_generation_versions(
                    uow.session,
                    tenant_id=migration.tenant_id,
                    collection_id=migration.collection_id,
                    collection_generation=migration.target_generation,
                )
                updated = await uow.embedding_migrations.update(
                    migration.id, status=EmbeddingMigrationStatus.ROLLED_BACK, rolled_back_at=now
                )
                await uow.commit()
            logger.warning("Rolled back (cancelled) embedding migration id=%s", migration.id)
            return updated

        if migration.status != EmbeddingMigrationStatus.ACTIVATED:
            raise EmbeddingMigrationStateError(
                f"Migration is '{migration.status.value}'; it cannot be rolled back."
            )
        col, source = await self._load(migration, migration.source_generation)
        verification = await self._verify_generation(col, migration.source_generation, source)
        await self._record_verification(migration.id, verification)
        if not verification.complete:
            raise EmbeddingMigrationNotReadyError(
                f"Retained source generation is not complete: {verification.summary()}"
            )
        async with self._uow_factory() as uow:
            locked = await self._lock_for_transition(
                uow, migration, EmbeddingMigrationStatus.ACTIVATED
            )
            col = self._require_collection(
                await get_collection(
                    uow.session,
                    tenant_id=migration.tenant_id,
                    collection_id=migration.collection_id,
                    lock="update",
                )
            )
            self._require_marker(col, locked, expected_active=migration.target_generation)
            await self._require_unchanged(
                uow, col, migration.source_generation, migration.target_generation, verification
            )
            switched = await set_collection_serving_state(
                uow.session,
                tenant_id=migration.tenant_id,
                collection_id=migration.collection_id,
                expected_generation=migration.target_generation,
                active_generation=migration.source_generation,
                space=source,
                status="active",
                migration_metadata=None,
            )
            if not switched:
                raise EmbeddingMigrationStateError("Collection generation changed; retry.")
            await self._point_documents_at(uow, migration, migration.source_generation, now)
            await supersede_generation_versions(
                uow.session,
                tenant_id=migration.tenant_id,
                collection_id=migration.collection_id,
                collection_generation=migration.target_generation,
            )
            updated = await uow.embedding_migrations.update(
                migration.id, status=EmbeddingMigrationStatus.ROLLED_BACK, rolled_back_at=now
            )
            await uow.commit()
        logger.warning(
            "Rolled back embedding migration id=%s: serving cg=%d (space=%s) again",
            migration.id,
            migration.source_generation,
            source.name,
        )
        return updated

    async def retire(self, migration_id: UUID) -> EmbeddingMigrationRecord:
        """Finish the migration and delete the non-serving generation's points.

        ``activated`` -> ``completed`` (source retired); ``rolled_back`` -> ``aborted``
        (target retired). Re-running on a finished migration resumes an interrupted
        cleanup.
        """
        migration = await self.get(migration_id)
        now = self._clock()
        if migration.status in (
            EmbeddingMigrationStatus.ACTIVATED,
            EmbeddingMigrationStatus.ROLLED_BACK,
        ):
            async with self._uow_factory() as uow:
                locked = await self._lock_for_transition(uow, migration, migration.status)
                if locked.status == EmbeddingMigrationStatus.ACTIVATED:
                    col = self._require_collection(
                        await get_collection(
                            uow.session,
                            tenant_id=migration.tenant_id,
                            collection_id=migration.collection_id,
                            lock="update",
                        )
                    )
                    self._require_marker(col, locked, expected_active=migration.target_generation)
                    target = await self._resolve_space(uow, migration.target_space_id)
                    # Stop dual-writing the source; from here on rollback is impossible.
                    await set_collection_serving_state(
                        uow.session,
                        tenant_id=migration.tenant_id,
                        collection_id=migration.collection_id,
                        expected_generation=migration.target_generation,
                        active_generation=migration.target_generation,
                        space=target,
                        status="active",
                        migration_metadata=None,
                    )
                    await supersede_generation_versions(
                        uow.session,
                        tenant_id=migration.tenant_id,
                        collection_id=migration.collection_id,
                        collection_generation=migration.source_generation,
                    )
                    final = EmbeddingMigrationStatus.COMPLETED
                else:
                    final = EmbeddingMigrationStatus.ABORTED
                migration = await uow.embedding_migrations.update(
                    migration.id, status=final, finished_at=now
                )
                await uow.commit()
        elif migration.status not in (
            EmbeddingMigrationStatus.COMPLETED,
            EmbeddingMigrationStatus.ABORTED,
        ):
            raise EmbeddingMigrationStateError(
                "A running migration must be activated or rolled back before retirement."
            )
        if migration.cleanup_completed_at is not None:
            return migration

        dead_generation = migration.standby_generation
        dead_space_id = (
            migration.source_space_id
            if migration.status == EmbeddingMigrationStatus.COMPLETED
            else migration.target_space_id
        )
        space = await self.get_space(dead_space_id)
        if space.status == EmbeddingSpaceStatus.ACTIVE:
            store = await self._store(space)
            await store.delete_generation_points(
                tenant_id=migration.tenant_id,
                collection_id=migration.collection_id,
                collection_generation=dead_generation,
            )
        async with self._uow_factory() as uow:
            migration = await uow.embedding_migrations.update(
                migration.id, cleanup_completed_at=self._clock()
            )
            await uow.commit()
        logger.warning(
            "Retired generation cg=%d of collection=%s from space=%s (migration=%s %s)",
            dead_generation,
            migration.collection_id,
            space.name,
            migration.id,
            migration.status.value,
        )
        return migration

    async def retry(
        self, migration_id: UUID, *, max_reconstructions: int = RETRY_MAX_RECONSTRUCTIONS
    ) -> dict[str, int]:
        """Re-drive indexing of the generation being built (or kept for rollback)."""
        if max_reconstructions < 0:
            raise ValueError("max_reconstructions must not be negative.")
        migration = await self.get(migration_id)
        if migration.status not in (
            EmbeddingMigrationStatus.RUNNING,
            EmbeddingMigrationStatus.ACTIVATED,
        ):
            raise EmbeddingMigrationStateError(
                f"Migration is '{migration.status.value}'; nothing to retry."
            )
        backfilled = 0
        if migration.status == EmbeddingMigrationStatus.RUNNING and not migration.backfill_complete:
            # An interrupted online backfill is finished first, in its own bounded
            # batches, rather than by the (capped, single-transaction) reconstruction.
            backfilled = int((await self.backfill(migration.id))["staged"])
            migration = await self.get(migration.id)
        generation = migration.standby_generation
        col, space = await self._load(migration, generation)
        verification = await self._verify_generation(col, generation, space)
        replayed = requeued = in_flight = reconstructed = deferred = 0
        now = self._clock()
        async with self._uow_factory() as uow:
            # Lock order shared with activate/rollback/retire: the migration row first,
            # then the collection. (Taking the collection first and updating the migration
            # row at the end deadlocks against a concurrent transition.) This also
            # serializes concurrent retries of one migration.
            await self._lock_for_transition(uow, migration, migration.status)
            # FOR SHARE: activation, rollback and retirement switch the collection under
            # FOR UPDATE, so the generation roles verified below cannot change until this
            # transaction ends. Ingestion also takes FOR SHARE and does not conflict.
            locked = self._require_retry_target(
                await get_collection(
                    uow.session,
                    tenant_id=migration.tenant_id,
                    collection_id=migration.collection_id,
                    lock="share",
                ),
                migration,
                generation,
            )
            for event_id in await dead_letter_upsert_events(
                uow.session,
                tenant_id=migration.tenant_id,
                collection_id=migration.collection_id,
                collection_generation=generation,
            ):
                if await uow.outbox.replay_dead_letter(migration.tenant_id, event_id, now):
                    replayed += 1
            busy = await inflight_upsert_version_ids(
                uow.session,
                tenant_id=migration.tenant_id,
                collection_id=migration.collection_id,
                collection_generation=generation,
            )
            latest = await latest_generation_versions(
                uow.session,
                tenant_id=migration.tenant_id,
                collection_id=migration.collection_id,
                collection_generation=generation,
            )
            serving = await latest_generation_versions(
                uow.session,
                tenant_id=migration.tenant_id,
                collection_id=migration.collection_id,
                collection_generation=locked.active_generation,
            )
            # Sorted: concurrent retries take per-document locks in one global order.
            for doc_id in sorted(
                {*verification.pending_document_ids, *verification.missing_point_document_ids},
                key=str,
            ):
                version = latest.get(doc_id)
                if self._needs_reconstruction(version, serving.get(doc_id)):
                    if reconstructed >= max_reconstructions:
                        deferred += 1
                        continue
                    if await self._reconstruct_document(
                        uow, locked, migration, generation, space, doc_id, now
                    ):
                        reconstructed += 1
                    continue
                if version is None or version.status not in (
                    DocumentVersionStatus.STAGED,
                    DocumentVersionStatus.ACTIVE,
                ):
                    continue
                if str(version.id) in busy:
                    in_flight += 1
                    continue
                await self._enqueue_upsert(uow, version, now)
                busy.add(str(version.id))
                requeued += 1
            await uow.embedding_migrations.update(migration.id, last_error=None)
            await uow.commit()
        logger.info(
            "Retried embedding migration id=%s cg=%d backfilled=%d replayed=%d requeued=%d "
            "in_flight=%d reconstructed=%d deferred=%d",
            migration.id,
            generation,
            backfilled,
            replayed,
            requeued,
            in_flight,
            reconstructed,
            deferred,
        )
        return {
            "backfilled": backfilled,
            "replayed": replayed,
            "requeued": requeued,
            "in_flight": in_flight,
            "reconstructed": reconstructed,
            "deferred": deferred,
        }

    @staticmethod
    def _require_retry_target(
        col: CollectionRecord | None, migration: EmbeddingMigrationRecord, generation: int
    ) -> CollectionRecord:
        """Under the collection lock: the migration still owns the collection as planned."""
        if col is None or col.status != "migrating":
            raise EmbeddingMigrationStateError(
                "Collection is no longer migrating; nothing to retry."
            )
        marker = col.metadata.get("migration") or {}
        if (
            marker.get("migration_id") != str(migration.id)
            or col.active_generation != migration.serving_generation
            or migration_shadow_generation(col) != generation
        ):
            raise EmbeddingMigrationStateError(
                "The migration changed state during retry; run the command again."
            )
        return col

    @staticmethod
    def _needs_reconstruction(
        standby: DocumentVersionRecord | None, serving: DocumentVersionRecord | None
    ) -> bool:
        """True when re-sending events cannot complete the standby copy of a document.

        That is the case when the serving generation holds content for the document and
        the standby generation has no version of it, only a FAILED/SUPERSEDED one, or an
        ACTIVE version with different content (the serving copy moved on without it).
        A STAGED standby version is in flight and is re-driven instead.
        """
        if serving is None or serving.status not in (
            DocumentVersionStatus.STAGED,
            DocumentVersionStatus.ACTIVE,
        ):
            return False
        if standby is None:
            return True
        if standby.status in (DocumentVersionStatus.FAILED, DocumentVersionStatus.SUPERSEDED):
            return True
        return (
            standby.status == DocumentVersionStatus.ACTIVE
            and standby.content_hash != serving.content_hash
        )

    async def _reconstruct_document(
        self,
        uow: PostgresUnitOfWork,
        col: CollectionRecord,
        migration: EmbeddingMigrationRecord,
        generation: int,
        space: EmbeddingSpaceRecord,
        document_id: UUID,
        now: datetime,
        *,
        log: bool = True,
    ) -> bool:
        """Stage a fresh standby copy of one document from the serving generation.

        Runs in the caller's transaction, which holds the collection FOR SHARE. Takes the
        same per-document lock as ingestion and re-reads everything after acquiring it, so
        a concurrent ingestion (which dual-stages both generations) is never duplicated.
        Returns False when the document no longer needs it.
        """
        doc = await uow.documents.get_by_id(
            migration.tenant_id, migration.collection_id, document_id
        )
        if doc is None or doc.deleted_at is not None:
            return False
        await acquire_document_lock(
            uow.session,
            tenant_id=migration.tenant_id,
            collection_id=migration.collection_id,
            source_key=doc.canonical_source_path,
        )
        refresh_after_lock(uow)
        doc = await uow.documents.get_by_id(
            migration.tenant_id, migration.collection_id, document_id
        )
        # Same liveness as verification and initial staging: any non-deleted document,
        # including one whose first version is still in flight in the serving generation.
        if doc is None or doc.deleted_at is not None:
            return False
        standby = await get_latest_version_for_collection_generation(
            uow.session,
            tenant_id=migration.tenant_id,
            document_id=document_id,
            collection_generation=generation,
        )
        source = await get_latest_version_for_collection_generation(
            uow.session,
            tenant_id=migration.tenant_id,
            document_id=document_id,
            collection_generation=col.active_generation,
            statuses=(DocumentVersionStatus.STAGED, DocumentVersionStatus.ACTIVE),
        )
        if source is None or not self._needs_reconstruction(standby, source):
            return False
        receipt = await self._ingestion.stage_document_copy(
            uow,
            collection=col,
            document_id=document_id,
            source_version=source,
            target_generation=generation,
            target_embedding_provider=space.spec.provider,
            target_embedding_model=space.spec.model,
            target_vector_dimension=space.dimension,
            correlation_id=uuid4(),
            now=now,
        )
        (logger.info if log else logger.debug)(
            "Reconstructed standby copy migration=%s cg=%d document=%s version=%s",
            migration.id,
            generation,
            document_id,
            receipt.version_id,
        )
        return True

    # ------------------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------------------

    @staticmethod
    def _require_collection(col: CollectionRecord | None) -> CollectionRecord:
        if col is None or col.status == "deleting":
            raise EmbeddingMigrationStateError("Collection not found or being deleted.")
        return col

    @staticmethod
    def _marker(
        migration: EmbeddingMigrationRecord,
        *,
        phase: str,
        shadow_generation: int | None = None,
        shadow_space: EmbeddingSpaceRecord | None = None,
    ) -> dict[str, Any]:
        marker: dict[str, Any] = {
            "migration_id": str(migration.id),
            "phase": phase,
            "source_generation": migration.source_generation,
        }
        if shadow_generation is not None and shadow_space is not None:
            # Read by ingestion to dual-stage into the retained generation.
            marker.update(
                {
                    "target_generation": shadow_generation,
                    "target_embedding_provider": shadow_space.spec.provider,
                    "target_embedding_model": shadow_space.spec.model,
                    "target_vector_dimension": shadow_space.dimension,
                }
            )
        return marker

    @staticmethod
    def _require_backfilled(migration: EmbeddingMigrationRecord) -> None:
        if not migration.backfill_complete:
            raise EmbeddingMigrationNotReadyError(
                "The migration's backfill has not covered every document yet (cursor="
                f"{migration.backfill_cursor}, staged={migration.backfill_staged}); run "
                "'ragforge embeddings resume' (or retry) first."
            )

    @staticmethod
    def _require_marker(
        col: CollectionRecord, migration: EmbeddingMigrationRecord, *, expected_active: int
    ) -> None:
        marker = col.metadata.get("migration") or {}
        if (
            col.status != "migrating"
            or marker.get("migration_id") != str(migration.id)
            or col.active_generation != expected_active
        ):
            raise EmbeddingMigrationStateError(
                "Collection state does not match the migration record; refusing to proceed."
            )

    async def _lock_for_transition(
        self,
        uow: PostgresUnitOfWork,
        migration: EmbeddingMigrationRecord,
        expected: EmbeddingMigrationStatus,
    ) -> EmbeddingMigrationRecord:
        locked = await uow.embedding_migrations.get(migration.id, for_update=True)
        if locked is None:
            raise EmbeddingMigrationNotFoundError(f"Embedding migration {migration.id} not found.")
        if locked.status != expected:
            raise EmbeddingMigrationStateError(
                f"Migration changed concurrently (now '{locked.status.value}')."
            )
        return locked

    async def _load(
        self, migration: EmbeddingMigrationRecord, generation: int
    ) -> tuple[CollectionRecord, EmbeddingSpaceRecord]:
        async with self._uow_factory() as uow:
            col = self._require_collection(
                await get_collection(
                    uow.session,
                    tenant_id=migration.tenant_id,
                    collection_id=migration.collection_id,
                )
            )
            space = await uow.embedding_spaces.get_generation_space(
                migration.tenant_id, migration.collection_id, generation
            )
            await uow.commit()
        if space is None:
            raise EmbeddingMigrationStateError(f"Generation {generation} has no embedding space.")
        return col, space

    async def _store(self, space: EmbeddingSpaceRecord) -> QdrantVectorStore:
        runtime = await self._registry.runtime(space)
        if not isinstance(runtime.store, QdrantVectorStore):
            raise EmbeddingSpaceCompatibilityError("Embedding space index is not a Qdrant store.")
        return runtime.store

    async def _pending_documents(
        self, uow: PostgresUnitOfWork, col: CollectionRecord, generation: int
    ) -> tuple[list[UUID], dict[UUID, DocumentVersionRecord], int]:
        """(pending doc ids, ready doc -> ACTIVE version, live doc count) for a generation.

        A live document is pending when its newest version in ``generation`` is not
        ACTIVE, or when it has no version there although the serving generation holds
        content for it that must be carried over.
        """
        live = await live_document_ids(uow.session, tenant_id=col.tenant_id, collection_id=col.id)
        latest = await latest_generation_versions(
            uow.session,
            tenant_id=col.tenant_id,
            collection_id=col.id,
            collection_generation=generation,
        )
        serving = (
            latest
            if generation == col.active_generation
            else await latest_generation_versions(
                uow.session,
                tenant_id=col.tenant_id,
                collection_id=col.id,
                collection_generation=col.active_generation,
            )
        )
        pending: list[UUID] = []
        ready: dict[UUID, DocumentVersionRecord] = {}
        for doc_id in live:
            version = latest.get(doc_id)
            carried = serving.get(doc_id)
            if version is None:
                if carried is not None and carried.status in (
                    DocumentVersionStatus.STAGED,
                    DocumentVersionStatus.ACTIVE,
                ):
                    pending.append(doc_id)
                continue
            if version.status == DocumentVersionStatus.ACTIVE and not self._needs_reconstruction(
                version, carried
            ):
                ready[doc_id] = version
            else:
                # Not ACTIVE yet, or ACTIVE with content the serving generation no longer
                # holds: never count a diverged copy as ready (verify would pass stale data).
                pending.append(doc_id)
        return pending, ready, len(live)

    async def _verify_generation(
        self, col: CollectionRecord, generation: int, space: EmbeddingSpaceRecord
    ) -> GenerationVerification:
        store = await self._store(space)
        async with self._uow_factory() as uow:
            pending, ready, live = await self._pending_documents(uow, col, generation)
            chunk_rows = await list_version_chunk_ids(
                uow.session,
                tenant_id=col.tenant_id,
                version_ids=[v.id for v in ready.values()],
            )
            await uow.commit()
        expected: dict[UUID, UUID] = {}
        for version in ready.values():
            for _vid, chunk_id, document_id, chunk_cg, chunk_gen in chunk_rows.get(version.id, []):
                point_id = generate_qdrant_point_id(
                    tenant_id=col.tenant_id,
                    collection_id=col.id,
                    document_id=document_id,
                    collection_generation=chunk_cg,
                    document_generation=chunk_gen,
                    chunk_id=chunk_id,
                )
                expected[point_id] = document_id
        missing = await store.missing_point_ids(list(expected), batch_size=self._verify_batch_size)
        missing_docs = sorted({expected[pid] for pid in missing}, key=str)
        return GenerationVerification(
            collection_generation=generation,
            space_id=space.id,
            live_documents=live,
            ready_documents=len(ready) - len(missing_docs),
            pending_document_ids=pending,
            missing_point_document_ids=missing_docs,
            expected_points=len(expected),
            missing_points=len(missing),
            verified_at=self._clock(),
            verified_versions={doc: v.id for doc, v in ready.items()},
        )

    async def _require_unchanged(
        self,
        uow: PostgresUnitOfWork,
        col: CollectionRecord,
        generation: int,
        serving_generation: int,
        verification: GenerationVerification,
    ) -> None:
        """Inside the switching transaction: nothing changed since Qdrant was verified."""
        locked_view = col.model_copy(update={"active_generation": serving_generation})
        pending, ready, _live = await self._pending_documents(uow, locked_view, generation)
        current = {doc: v.id for doc, v in ready.items()}
        if pending or current != verification.verified_versions:
            raise EmbeddingMigrationNotReadyError(
                "Documents changed while the index was being verified; run the command again."
            )

    async def _point_documents_at(
        self,
        uow: PostgresUnitOfWork,
        migration: EmbeddingMigrationRecord,
        generation: int,
        now: datetime,
    ) -> None:
        latest = await latest_generation_versions(
            uow.session,
            tenant_id=migration.tenant_id,
            collection_id=migration.collection_id,
            collection_generation=generation,
        )
        for doc_id, version in latest.items():
            if version.status != DocumentVersionStatus.ACTIVE:
                continue
            await uow.versions.supersede_prior_versions(
                migration.tenant_id,
                doc_id,
                version.generation,
                collection_generation=generation,
            )
            await uow.documents.mark_status(
                migration.tenant_id,
                migration.collection_id,
                doc_id,
                DocumentLifecycleStatus.ACTIVE,
                active_generation=version.generation,
                current_version_id=version.id,
            )

    async def _record_verification(
        self, migration_id: UUID, verification: GenerationVerification
    ) -> None:
        async with self._uow_factory() as uow:
            await uow.embedding_migrations.update(
                migration_id,
                verification=verification.summary(),
                last_verified_at=verification.verified_at,
                last_error=None
                if verification.complete
                else f"incomplete: {len(verification.pending_document_ids)} pending document(s), "
                f"{verification.missing_points} missing point(s)",
            )
            await uow.commit()

    @staticmethod
    async def _enqueue_upsert(
        uow: PostgresUnitOfWork, version: DocumentVersionRecord, now: datetime
    ) -> None:
        nonce = uuid4().hex[:12]
        idem = (
            f"upsert:{version.tenant_id}:{version.collection_id}:{version.document_id}:"
            f"cg:{version.collection_generation}:dg:{version.generation}:retry:{nonce}"
        )
        envelope = EventEnvelope(
            schema_version=1,
            event_id=uuid5(RAGFORGE_TENANT_NAMESPACE, f"urn:ragforge:event:{idem}"),
            event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
            aggregate_type="document",
            aggregate_id=version.document_id,
            tenant_id=version.tenant_id,
            collection_id=version.collection_id,
            collection_generation=version.collection_generation,
            generation=version.generation,
            idempotency_key=idem,
            occurred_at=now,
            payload={
                "version_id": str(version.id),
                "collection_generation": version.collection_generation,
                "document_generation": version.generation,
                "chunk_count": version.chunk_count,
            },
        )
        await uow.outbox.append(OutboxEventRecord(envelope=envelope, created_at=now))
