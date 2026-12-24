import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from uuid import UUID

from ragforge.adapters.postgres import (
    get_collection,
    get_version_statuses,
    list_collection_active_chunks,
)
from ragforge.adapters.postgres.unit_of_work import PostgresUnitOfWork
from ragforge.adapters.vector_stores.qdrant import QdrantVectorStore, generate_qdrant_point_id
from ragforge.core.metrics import PipelineMetrics
from ragforge.domain.enums import DocumentVersionStatus
from ragforge.domain.exceptions import ConfigurationError
from ragforge.domain.models import CollectionRecord, StoredChunkRecord, StoredDocumentRecord
from ragforge.ports.embedding_spaces import BaseEmbeddingSpaceRegistry
from ragforge.ports.embeddings import BaseEmbeddingProvider
from ragforge.services.distributed_ingestion import migration_shadow_generation

logger = logging.getLogger(__name__)

_STATUS_LOOKUP_BATCH = 1_000  # bind parameters per statement stay far below the limit


@dataclass(frozen=True)
class ReconciliationReport:
    """Summary of PostgreSQL vs Qdrant drift detection and optional repair."""

    tenant_id: UUID
    collection_id: UUID
    active_collection_generation: int
    expected_active_points: int
    qdrant_points_scanned: int
    missing_point_ids: list[UUID] = field(default_factory=list)
    stale_point_ids: list[UUID] = field(default_factory=list)
    orphaned_point_ids: list[UUID] = field(default_factory=list)
    repaired_missing: int = 0
    repaired_deleted: int = 0

    @property
    def total_discrepancies(self) -> int:
        return (
            len(self.missing_point_ids) + len(self.stale_point_ids) + len(self.orphaned_point_ids)
        )


class QdrantReconciliationService:
    """Detects and safely repairs drift between PostgreSQL source-of-truth and Qdrant."""

    def __init__(
        self,
        uow_factory: Callable[[], PostgresUnitOfWork],
        vector_store: QdrantVectorStore,
        *,
        embedding_provider: BaseEmbeddingProvider | None = None,
        batch_size: int = 100,
        metrics: PipelineMetrics | None = None,
        space_registry: BaseEmbeddingSpaceRegistry | None = None,
    ) -> None:
        self._uow_factory = uow_factory
        self._vector_store = vector_store
        self._embedding_provider = embedding_provider
        self._space_registry = space_registry
        self._batch_size = batch_size
        self._metrics = metrics or PipelineMetrics()

    async def _load_collection(self, tenant_id: UUID, collection_id: UUID) -> CollectionRecord:
        async with self._uow_factory() as uow:
            col = await get_collection(
                uow.session, tenant_id=tenant_id, collection_id=collection_id
            )
            await uow.commit()
        if col is None:
            raise ConfigurationError(
                f"Collection {collection_id} not found for tenant {tenant_id}."
            )
        return col

    async def _load_authoritative_state(
        self, tenant_id: UUID, collection_id: UUID
    ) -> tuple[CollectionRecord, list[StoredDocumentRecord], list[StoredChunkRecord]]:
        async with self._uow_factory() as uow:
            col = await get_collection(
                uow.session, tenant_id=tenant_id, collection_id=collection_id
            )
            if col is None:
                raise ConfigurationError(
                    f"Collection {collection_id} not found for tenant {tenant_id}."
                )
            active_docs = await uow.documents.list_active(tenant_id, collection_id)
            active_chunks = await list_collection_active_chunks(
                uow.session, tenant_id=tenant_id, collection_id=collection_id
            )
            await uow.commit()
        return col, active_docs, active_chunks

    async def _active_components(
        self, tenant_id: UUID, collection_id: UUID, active_generation: int
    ) -> tuple[QdrantVectorStore, BaseEmbeddingProvider | None]:
        """Index (and provider) of the serving generation's embedding space."""
        async with self._uow_factory() as uow:
            try:
                repo = uow.embedding_spaces
            except (NotImplementedError, AttributeError):
                repo = None
            space = (
                await repo.get_generation_space(tenant_id, collection_id, active_generation)
                if repo is not None
                else None
            )
            await uow.commit()
        if space is None:
            return self._vector_store, self._embedding_provider
        if self._space_registry is None:
            raise ConfigurationError(
                "Collection is served from an embedding space; reconciliation needs an "
                "embedding-space registry."
            )
        runtime = await self._space_registry.runtime(space)
        if not isinstance(runtime.store, QdrantVectorStore):
            raise ConfigurationError("Embedding space index is not a Qdrant vector store.")
        return runtime.store, runtime.provider

    async def _compensate_superseded_repairs(
        self,
        store: QdrantVectorStore,
        tenant_id: UUID,
        collection_id: UUID,
        repaired_chunks: list[StoredChunkRecord],
        repaired_point_ids: list[UUID],
    ) -> int:
        """Delete repair upserts that are no longer servable; keep everything that is.

        A worker may activate a newer generation (and clean up the older one) between our
        PostgreSQL read and the repair upsert; re-check and undo such resurrections. The
        re-check runs after the upsert, so any state change it misses commits later and
        performs its own post-commit cleanup.

        A point is kept when it still belongs to the serving version of a live document in
        the active generation, or to a still-ACTIVE version of a live document in the
        generation retained by an open embedding migration. The latter matters when an
        activation lands mid-repair: the repaired source generation becomes the rollback
        target and must stay complete (deleting it would make rollback serve gaps).
        """
        col, active_docs, _ = await self._load_authoritative_state(tenant_id, collection_id)
        live_gen = {d.id: d.active_generation for d in active_docs}
        retained = migration_shadow_generation(col)
        version_ids = list({c.version_id for c in repaired_chunks})
        statuses: dict[UUID, DocumentVersionStatus] = {}
        async with self._uow_factory() as uow:
            for start in range(0, len(version_ids), _STATUS_LOOKUP_BATCH):
                statuses |= await get_version_statuses(
                    uow.session,
                    tenant_id=tenant_id,
                    collection_id=collection_id,
                    version_ids=version_ids[start : start + _STATUS_LOOKUP_BATCH],
                )
            await uow.commit()

        def servable(chunk: StoredChunkRecord) -> bool:
            if chunk.document_id not in live_gen:
                return False
            if statuses.get(chunk.version_id) != DocumentVersionStatus.ACTIVE:
                return False
            if chunk.collection_generation == col.active_generation:
                return live_gen[chunk.document_id] == chunk.generation
            return retained is not None and chunk.collection_generation == retained

        undo = [
            pid
            for chunk, pid in zip(repaired_chunks, repaired_point_ids, strict=True)
            if not servable(chunk)
        ]
        if undo:
            await store.delete_point_ids(undo)
            self._metrics.inc_reconciliation_repairs_compensated(len(undo))
            logger.info(
                "Reconciliation undid %d repair upserts superseded mid-run tenant=%s collection=%s",
                len(undo),
                tenant_id,
                collection_id,
            )
        return len(undo)

    async def reconcile_collection(
        self,
        tenant_id: UUID,
        collection_id: UUID,
        *,
        repair: bool = False,
    ) -> ReconciliationReport:
        """Compare active PostgreSQL chunks against Qdrant point payloads for one collection.

        Ordering matters for safety with concurrently running workers: Qdrant is scrolled
        FIRST and PostgreSQL is read AFTERWARDS. Workers write points before activating
        them and generations only move forward, so every point in the scroll is judged
        against state at least as new as the point itself. With the reverse order, a
        document created or advanced between the two reads would have its live points
        classified as orphaned/stale and deleted by ``repair=True``.
        """
        current = await self._load_collection(tenant_id, collection_id)  # fail fast
        store, provider = await self._active_components(
            tenant_id, collection_id, current.active_generation
        )
        qdrant_identities = await store.list_point_identities(
            tenant_id=tenant_id,
            collection_id=collection_id,
            batch_size=self._batch_size,
            identity_only=True,
        )
        col, active_docs, active_chunks = await self._load_authoritative_state(
            tenant_id, collection_id
        )
        if col.active_generation != current.active_generation:
            # The serving generation (and possibly its index) switched mid-run: judging
            # the scanned index against the new state would misclassify live points.
            raise ConfigurationError(
                "Collection generation changed during reconciliation; run it again."
            )
        # A generation retained for an open embedding migration is not stale.
        protected_generation = migration_shadow_generation(col)

        doc_gen_map: dict[UUID, int] = {d.id: d.active_generation for d in active_docs}
        expected_by_point_id: dict[UUID, StoredChunkRecord] = {}
        for chunk in active_chunks:
            if chunk.collection_generation != col.active_generation:
                continue
            pt_id = generate_qdrant_point_id(
                tenant_id=chunk.tenant_id,
                collection_id=chunk.collection_id,
                document_id=chunk.document_id,
                collection_generation=chunk.collection_generation,
                document_generation=chunk.generation,
                chunk_id=chunk.id,
            )
            expected_by_point_id[pt_id] = chunk

        present_expected: set[UUID] = set()
        stale_ids: list[UUID] = []
        orphaned_ids: list[UUID] = []

        for pt_id, payload in qdrant_identities:
            raw_doc_id = payload.get("document_id")
            if raw_doc_id is None:
                orphaned_ids.append(pt_id)
                continue
            try:
                doc_uuid = UUID(str(raw_doc_id))
            except ValueError:
                orphaned_ids.append(pt_id)
                continue

            if doc_uuid not in doc_gen_map:
                orphaned_ids.append(pt_id)
                continue

            pt_cg = int(payload.get("collection_generation", 0))
            pt_dg = int(payload.get("document_generation", 0))
            active_dg = doc_gen_map[doc_uuid]

            if pt_cg == protected_generation:
                continue
            if pt_cg < col.active_generation or (
                pt_cg == col.active_generation and pt_dg < active_dg
            ):
                stale_ids.append(pt_id)
            elif pt_id in expected_by_point_id:
                present_expected.add(pt_id)
            elif pt_cg == col.active_generation and pt_dg == active_dg:
                orphaned_ids.append(pt_id)
            # Points belonging to newer staged epochs (pt_cg > col.active_generation
            # or pt_dg > active_dg mid-flight) are preserved untouched.

        missing_ids = [pt_id for pt_id in expected_by_point_id if pt_id not in present_expected]

        discrepancies = len(missing_ids) + len(stale_ids) + len(orphaned_ids)
        if discrepancies > 0:
            self._metrics.inc_reconciliation_discrepancies(discrepancies)
            logger.warning(
                "Reconciliation discrepancy detected tenant=%s collection=%s "
                "missing=%d stale=%d orphaned=%d",
                tenant_id,
                collection_id,
                len(missing_ids),
                len(stale_ids),
                len(orphaned_ids),
            )

        repaired_missing = 0
        repaired_deleted = 0
        if repair:
            if missing_ids and provider is not None:
                # In batches: after the loss of an index every chunk is missing, and one
                # embedding call for all of them would exhaust memory. An interrupted
                # repair resumes on the next run, which finds the remaining points missing.
                missing_chunks = [expected_by_point_id[pid] for pid in missing_ids]
                upserted: list[UUID] = []
                for start in range(0, len(missing_chunks), self._batch_size):
                    batch = missing_chunks[start : start + self._batch_size]
                    vecs = await provider.embed_texts([c.content for c in batch])
                    upserted += await store.upsert_version_points(batch, vecs)
                    logger.info(
                        "Reconciliation repair progress collection=%s points=%d/%d",
                        collection_id,
                        len(upserted),
                        len(missing_chunks),
                    )
                repaired_missing = len(upserted) - await self._compensate_superseded_repairs(
                    store, tenant_id, collection_id, missing_chunks, upserted
                )

            to_delete = stale_ids + orphaned_ids
            if to_delete:
                await store.delete_point_ids(to_delete)
                repaired_deleted = len(to_delete)

        return ReconciliationReport(
            tenant_id=tenant_id,
            collection_id=collection_id,
            active_collection_generation=col.active_generation,
            expected_active_points=len(expected_by_point_id),
            qdrant_points_scanned=len(qdrant_identities),
            missing_point_ids=missing_ids,
            stale_point_ids=stale_ids,
            orphaned_point_ids=orphaned_ids,
            repaired_missing=repaired_missing,
            repaired_deleted=repaired_deleted,
        )
