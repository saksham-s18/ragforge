import asyncio
import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4, uuid5

from ragforge.adapters.chunkers import DeterministicChunker, StructureChunker
from ragforge.adapters.loaders import (
    DOCUMENT_IDENTITY_VERSION,
    MarkdownDocumentLoader,
    TextDocumentLoader,
    canonicalize_source_path,
)
from ragforge.adapters.postgres import (
    acquire_collection_provisioning_lock,
    acquire_document_lock,
    begin_collection_migration,
    complete_collection_migration,
    ensure_tenant_and_collection,
    get_collection,
    get_latest_version_for_collection_generation,
    get_next_document_generation,
    refresh_after_lock,
)
from ragforge.adapters.postgres.embedding_spaces import max_collection_generation
from ragforge.adapters.postgres.unit_of_work import PostgresUnitOfWork
from ragforge.core.context import new_correlation_id
from ragforge.domain.enums import (
    DocumentLifecycleStatus,
    DocumentVersionStatus,
    EmbeddingSpaceStatus,
    IndexingJobStatus,
    IndexingJobType,
    MimeType,
    OutboxEventType,
)
from ragforge.domain.exceptions import (
    ConfigurationError,
    DocumentExtractionError,
    DocumentNotFoundError,
    EmbeddingSpaceCompatibilityError,
    EmbeddingSpaceConflictError,
    EmbeddingSpaceStateError,
    TenantScopeError,
    VectorDimensionMismatchError,
)
from ragforge.domain.models import (
    CollectionRecord,
    Document,
    DocumentVersionRecord,
    EmbeddingSpaceRecord,
    EmbeddingSpaceSpec,
    EventEnvelope,
    IndexingJobRecord,
    OutboxEventRecord,
    StoredChunkRecord,
    StoredDocumentRecord,
)
from ragforge.extraction.formats import EXTENSIONS, detect_format
from ragforge.extraction.model import ExtractedDocument
from ragforge.ports.chunkers import BaseChunker
from ragforge.ports.embeddings import BaseEmbeddingProvider
from ragforge.ports.extraction import Abandoned, BaseDocumentExtractor
from ragforge.ports.loaders import BaseDocumentLoader
from ragforge.services.indexing import discover_documents

logger = logging.getLogger(__name__)

# Version metadata of extracted files: hash of the file and how it was extracted.
_SOURCE_KEY = "source_file"

RAGFORGE_TENANT_NAMESPACE = UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")
RAGFORGE_CHUNK_NAMESPACE = UUID("6ba7b814-9dad-11d1-80b4-00c04fd430c8")


def derive_tenant_uuid(tenant_slug: str) -> UUID:
    """Derive a deterministic UUIDv5 for a tenant slug."""
    return uuid5(RAGFORGE_TENANT_NAMESPACE, f"urn:ragforge:tenant:{tenant_slug.strip().lower()}")


def derive_collection_uuid(tenant_id: UUID, collection_name: str) -> UUID:
    """Derive a deterministic UUIDv5 for a tenant-scoped collection name."""
    return uuid5(
        RAGFORGE_TENANT_NAMESPACE,
        f"urn:ragforge:tenant:{tenant_id}:collection:{collection_name.strip()}",
    )


def derive_scoped_document_id(
    tenant_id: UUID,
    collection_id: UUID,
    canonical_source_path: str,
) -> UUID:
    """Derive a deterministic UUIDv5 document ID scoped to tenant, collection, and source."""
    return uuid5(
        RAGFORGE_TENANT_NAMESPACE,
        f"urn:ragforge:tenant:{tenant_id}:collection:{collection_id}:source:{canonical_source_path}",
    )


def derive_versioned_chunk_id(
    document_id: UUID,
    document_generation: int,
    chunk_index: int,
    content_hash: str,
) -> UUID:
    """Derive a deterministic UUIDv5 chunk ID scoped to document generation and index."""
    return uuid5(
        RAGFORGE_CHUNK_NAMESPACE,
        f"urn:ragforge:chunk:{document_id}:gen:{document_generation}:{chunk_index}:{content_hash}",
    )


def migration_shadow_generation(collection: CollectionRecord) -> int | None:
    """Generation that ingestion must dual-write while a migration is open, if any.

    During a legacy (M1.2) or ``running`` embedding migration this is the target being
    built (above the active generation); while an embedding migration is ``activated``
    it is the retained previous generation (below it), kept current for rollback.
    """
    if collection.status != "migrating":
        return None
    raw = (collection.metadata.get("migration") or {}).get("target_generation")
    if isinstance(raw, int) and not isinstance(raw, bool) and raw != collection.active_generation:
        return raw
    return None


def document_date(properties: dict[str, str]) -> dict[str, str]:
    """When the file says it was last changed, for the label of its sources."""
    modified = properties.get("modified", "")
    return {"document_modified": modified} if modified else {}


@dataclass(frozen=True)
class EmbeddingSpaceProvisioning:
    """Embedding space that newly auto-provisioned collections are bound to.

    ``qdrant_collection`` must be the index the deployment's workers really write to.
    """

    spec: EmbeddingSpaceSpec
    qdrant_collection: str
    name: str | None = None


async def ensure_provisioning_space(
    uow: PostgresUnitOfWork, provisioning: EmbeddingSpaceProvisioning
) -> EmbeddingSpaceRecord:
    """Get or register the provisioning space; refuse an incompatible existing index."""
    name = provisioning.name or provisioning.qdrant_collection
    existing = await uow.embedding_spaces.get_by_name(name)
    if existing is None:
        try:
            existing = await uow.embedding_spaces.insert(
                EmbeddingSpaceRecord(
                    id=uuid4(),
                    name=name,
                    spec=provisioning.spec,
                    fingerprint=provisioning.spec.fingerprint,
                    qdrant_collection=provisioning.qdrant_collection,
                )
            )
        except EmbeddingSpaceConflictError:
            existing = await uow.embedding_spaces.get_by_name(name)
            if existing is None:
                raise EmbeddingSpaceCompatibilityError(
                    f"Qdrant collection '{provisioning.qdrant_collection}' already belongs to "
                    "another embedding space; refusing to provision into it."
                ) from None
    locked = await uow.embedding_spaces.get(existing.id, lock="share")
    if locked is None or locked.status != EmbeddingSpaceStatus.ACTIVE:
        raise EmbeddingSpaceStateError(
            f"Configured embedding space '{existing.name}' is retired; new collections "
            "cannot be provisioned into it."
        )
    if (
        existing.fingerprint != provisioning.spec.fingerprint
        or existing.qdrant_collection != provisioning.qdrant_collection
    ):
        raise EmbeddingSpaceCompatibilityError(
            f"Configured embedding settings do not match registered embedding space "
            f"'{existing.name}'; refusing to mix incompatible vectors."
        )
    return existing


@dataclass(frozen=True)
class DistributedIngestReceipt:
    """Result returned synchronously once PostgreSQL state + outbox event commit."""

    job_id: UUID | None
    document_id: UUID
    version_id: UUID | None
    collection_generation: int
    document_generation: int
    event_id: UUID | None
    correlation_id: UUID
    status: str
    chunk_count: int


class DistributedIngestionService:
    """Coordinates ACID ingestion commits into PostgreSQL + transactional outbox.

    All file reads, hashing, and chunking occur strictly outside PostgreSQL transactions.
    Embedding inference and Qdrant upserts happen asynchronously via Kafka workers.
    """

    def __init__(
        self,
        uow_factory: Callable[[], PostgresUnitOfWork],
        *,
        chunker: BaseChunker | None = None,
        loaders: dict[str, BaseDocumentLoader] | None = None,
        embedding_provider: BaseEmbeddingProvider | None = None,
        provisioning_space: EmbeddingSpaceProvisioning | None = None,
        extractor: BaseDocumentExtractor | None = None,
        structure_chunker: BaseChunker | None = None,
    ) -> None:
        self._uow_factory = uow_factory
        self._chunker = chunker or DeterministicChunker()
        # For files whose structure is known; text sent as text keeps its chunker, or an
        # upgrade would index every existing document again.
        self._structure_chunker = structure_chunker or StructureChunker()
        self._extractor = extractor
        self._embedding_provider = embedding_provider
        self._provisioning_space = provisioning_space
        if loaders is not None:
            self._loaders = loaders
        else:
            txt = TextDocumentLoader()
            md = MarkdownDocumentLoader()
            self._loaders = {
                ".txt": txt,
                ".text": txt,
                ".md": md,
                ".markdown": md,
            }

    @staticmethod
    def _sha256_text(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def _compute_fingerprint(
        self,
        *,
        collection: CollectionRecord,
        collection_generation: int,
        extracted: bool = False,
    ) -> str:
        chunker = self._structure_chunker if extracted else self._chunker
        chunker_fp = (
            chunker.fingerprint_payload()
            if hasattr(chunker, "fingerprint_payload")
            else {"type": type(chunker).__qualname__}
        )
        payload = {
            "identity_version": DOCUMENT_IDENTITY_VERSION,
            "collection_id": str(collection.id),
            "collection_generation": collection_generation,
            "embedding_provider": collection.embedding_provider,
            "embedding_model": collection.embedding_model,
            "vector_dimension": collection.vector_dimension,
            "chunker": chunker_fp,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    async def ingest_text_document(
        self,
        *,
        tenant_id: UUID,
        collection_id: UUID,
        canonical_source_path: str,
        content: str,
        title: str | None = None,
        mime_type: MimeType = MimeType.MARKDOWN,
        metadata: dict[str, Any] | None = None,
        correlation_id: UUID | None = None,
        force: bool = False,
        collection_generation: int | None = None,
        auto_provision: bool = False,
        tenant_slug: str | None = None,
        collection_name: str = "ragforge_chunks",
        embedding_provider_name: str = "deterministic",
        embedding_model: str = "deterministic-64",
        vector_dimension: int = 64,
        extracted: ExtractedDocument | None = None,
        source_metadata: dict[str, Any] | None = None,
    ) -> DistributedIngestReceipt:
        """Persist document, version, chunks, job, and outbox event in one PostgreSQL TX.

        ``extracted`` and ``source_metadata`` are set by :meth:`ingest_file` only: the
        structure of ``content`` and what identifies the file it came from.
        """
        corr_id = correlation_id or new_correlation_id()
        norm_source = canonical_source_path.strip()
        if not norm_source:
            raise ValueError("canonical_source_path must not be empty.")
        doc_title = (
            title.strip() if title and title.strip() else Path(norm_source).name or norm_source
        )
        doc_id = derive_scoped_document_id(tenant_id, collection_id, norm_source)
        content_hash = self._sha256_text(content)
        if extracted is not None:
            # Pages and headings are part of what is indexed, not only the words.
            content_hash = self._sha256_text(
                content_hash + doc_title + extracted.layout.model_dump_json()
            )
        source_bytes = len(content.encode("utf-8"))
        chunker = self._chunker if extracted is None else self._structure_chunker

        # Chunk strictly OUTSIDE the database transaction
        transient_doc = Document(
            id=doc_id,
            title=doc_title,
            source_type=mime_type,
            content_hash=content_hash,
            raw_content=content,
            layout=extracted.layout if extracted is not None else None,
            file_path=norm_source,
            metadata=dict(metadata or {}),
        )
        # CPU-bound (seconds for the largest accepted documents): keep the event loop free.
        raw_chunks = await asyncio.to_thread(chunker.chunk, transient_doc)

        async with self._uow_factory() as uow:
            # FOR SHARE: parallel ingestions are fine, but a migration start/finalize
            # (FOR UPDATE) cannot interleave with this transaction, so the collection
            # status/generation we stage against stays true until commit.
            collection = await get_collection(
                uow.session, tenant_id=tenant_id, collection_id=collection_id, lock="share"
            )
            if collection is None:
                if not auto_provision:
                    raise TenantScopeError(
                        f"Collection {collection_id} does not exist for tenant {tenant_id}."
                    )
                # Concurrent first ingestions would otherwise deadlock creating the row.
                await acquire_collection_provisioning_lock(
                    uow.session, tenant_id=tenant_id, collection_id=collection_id
                )
                await ensure_tenant_and_collection(
                    uow.session,
                    tenant_id=tenant_id,
                    tenant_slug=tenant_slug or f"tenant-{tenant_id.hex[:8]}",
                    tenant_name=tenant_slug or f"tenant-{tenant_id.hex[:8]}",
                    collection_id=collection_id,
                    collection_name=collection_name,
                    qdrant_collection=collection_name,
                    embedding_provider=embedding_provider_name,
                    embedding_model=embedding_model,
                    vector_dimension=vector_dimension,
                )
                collection = await get_collection(
                    uow.session, tenant_id=tenant_id, collection_id=collection_id, lock="share"
                )
                if collection is None:
                    # ON CONFLICT (id) DO NOTHING hit a collection owned by another tenant
                    # (or a tenant slug collision). Never fall through to its records.
                    raise TenantScopeError(
                        f"Collection {collection_id} could not be provisioned for tenant "
                        f"{tenant_id}."
                    )
                if (
                    self._provisioning_space is not None
                    and collection.embedding_space_id is None
                    and collection.active_generation == 1
                ):
                    space = await ensure_provisioning_space(uow, self._provisioning_space)
                    if space.dimension != collection.vector_dimension:
                        raise VectorDimensionMismatchError(
                            f"Collection dimension {collection.vector_dimension} does not match "
                            f"embedding space '{space.name}' dimension {space.dimension}."
                        )
                    await uow.embedding_spaces.bind_generation(
                        tenant_id, collection_id, collection.active_generation, space.id
                    )
                    await uow.embedding_spaces.set_collection_space(tenant_id, collection_id, space)
                    # What the row now holds. The fingerprint below is made from it, and the
                    # next ingestion compares its own, made from the row, with this one.
                    collection = collection.model_copy(
                        update={
                            "embedding_space_id": space.id,
                            "embedding_provider": space.spec.provider,
                            "embedding_model": space.spec.model,
                        }
                    )

            target_col_gen = (
                collection_generation
                if collection_generation is not None
                else collection.active_generation
            )
            if (
                collection_generation is None
                and collection.status != "migrating"
                # A bound collection's dimension is decided by its embedding space (the
                # caller's own embedding configuration is irrelevant: workers embed).
                and collection.embedding_space_id is None
                and collection.vector_dimension != vector_dimension
            ):
                raise VectorDimensionMismatchError(
                    f"Configured vector dimension {vector_dimension} does not match collection "
                    f"dimension {collection.vector_dimension}."
                )

            await acquire_document_lock(
                uow.session,
                tenant_id=tenant_id,
                collection_id=collection_id,
                source_key=norm_source,
            )

            fingerprint = self._compute_fingerprint(
                collection=collection,
                collection_generation=target_col_gen,
                extracted=extracted is not None,
            )

            existing = await uow.documents.get_by_source(tenant_id, collection_id, norm_source)
            if (
                not force
                and existing is not None
                and existing.deleted_at is None
                and existing.current_version_id is not None
                and existing.status == DocumentLifecycleStatus.ACTIVE
            ):
                active_ver = await uow.versions.get_by_id(tenant_id, existing.current_version_id)
                if (
                    active_ver is not None
                    and active_ver.collection_generation == target_col_gen
                    and active_ver.content_hash == content_hash
                    and active_ver.indexing_fingerprint == fingerprint
                ):
                    await uow.commit()
                    return DistributedIngestReceipt(
                        job_id=None,
                        document_id=existing.id,
                        version_id=active_ver.id,
                        collection_generation=target_col_gen,
                        document_generation=existing.active_generation,
                        event_id=None,
                        correlation_id=corr_id,
                        status="skipped",
                        chunk_count=active_ver.chunk_count,
                    )

            effective_doc_id = existing.id if existing is not None else doc_id
            next_doc_gen = await get_next_document_generation(
                uow.session,
                tenant_id=tenant_id,
                document_id=effective_doc_id,
            )

            now = datetime.now(UTC)
            doc_record = StoredDocumentRecord(
                id=effective_doc_id,
                tenant_id=tenant_id,
                collection_id=collection_id,
                canonical_source_path=norm_source,
                title=doc_title,
                mime_type=mime_type,
                status=(
                    DocumentLifecycleStatus.UPDATING
                    if existing is not None and existing.active_generation >= 1
                    else DocumentLifecycleStatus.ACTIVE
                ),
                current_version_id=existing.current_version_id if existing is not None else None,
                active_generation=existing.active_generation if existing is not None else 0,
                metadata=dict(metadata or {}),
                deleted_at=None,
                created_at=existing.created_at if existing is not None else now,
                updated_at=now,
            )
            saved_doc = await uow.documents.upsert(doc_record)

            version_id = uuid4()
            version_record = DocumentVersionRecord(
                id=version_id,
                tenant_id=tenant_id,
                collection_id=collection_id,
                document_id=saved_doc.id,
                collection_generation=target_col_gen,
                generation=next_doc_gen,
                content_hash=content_hash,
                indexing_fingerprint=fingerprint,
                identity_version=DOCUMENT_IDENTITY_VERSION,
                chunk_count=len(raw_chunks),
                status=DocumentVersionStatus.STAGED,
                source_size_bytes=source_bytes,
                metadata={
                    "embedding_provider": collection.embedding_provider,
                    "embedding_model": collection.embedding_model,
                    "vector_dimension": collection.vector_dimension,
                    **({_SOURCE_KEY: source_metadata} if source_metadata else {}),
                },
                created_at=now,
            )
            await uow.versions.create(version_record)

            stored_chunks = [
                StoredChunkRecord(
                    id=derive_versioned_chunk_id(
                        saved_doc.id, next_doc_gen, chunk.chunk_index, chunk.content_hash
                    ),
                    tenant_id=tenant_id,
                    collection_id=collection_id,
                    document_id=saved_doc.id,
                    version_id=version_id,
                    collection_generation=target_col_gen,
                    generation=next_doc_gen,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    content_hash=chunk.content_hash,
                    token_count=chunk.token_count,
                    metadata=chunk.metadata,
                    created_at=now,
                )
                for chunk in raw_chunks
            ]
            await uow.chunks.upsert_version_chunks(stored_chunks)

            job_id = uuid4()
            job_idemp_key = (
                f"ingest:{tenant_id}:{collection_id}:{saved_doc.id}:"
                f"cg:{target_col_gen}:dg:{next_doc_gen}"
            )
            await uow.jobs.create(
                IndexingJobRecord(
                    id=job_id,
                    tenant_id=tenant_id,
                    collection_id=collection_id,
                    job_type=IndexingJobType.INDEX_PATH,
                    status=IndexingJobStatus.PENDING,
                    target_path=norm_source,
                    idempotency_key=job_idemp_key,
                    options={
                        "collection_generation": target_col_gen,
                        "document_generation": next_doc_gen,
                        "document_id": str(saved_doc.id),
                        "version_id": str(version_id),
                    },
                    correlation_id=corr_id,
                    created_at=now,
                )
            )

            event_idemp_key = (
                f"upsert:{tenant_id}:{collection_id}:{saved_doc.id}:"
                f"cg:{target_col_gen}:dg:{next_doc_gen}"
            )
            event_id = uuid5(RAGFORGE_TENANT_NAMESPACE, f"urn:ragforge:event:{event_idemp_key}")
            envelope = EventEnvelope(
                schema_version=1,
                event_id=event_id,
                event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
                aggregate_type="document",
                aggregate_id=saved_doc.id,
                tenant_id=tenant_id,
                collection_id=collection_id,
                collection_generation=target_col_gen,
                generation=next_doc_gen,
                idempotency_key=event_idemp_key,
                correlation_id=corr_id,
                occurred_at=now,
                payload={
                    "version_id": str(version_id),
                    "job_id": str(job_id),
                    "collection_generation": target_col_gen,
                    "document_generation": next_doc_gen,
                    "chunk_count": len(stored_chunks),
                },
            )
            await uow.outbox.append(OutboxEventRecord(envelope=envelope, created_at=now))

            # While a migration is open and the caller ingested into the live epoch, also
            # stage an up-to-date version for the other generation (the target being built,
            # or the retained source kept current for rollback) so concurrent updates are
            # never lost on cutover or rollback.
            mig_meta = dict(collection.metadata.get("migration") or {})
            mig_target_cg = migration_shadow_generation(collection)
            if collection_generation is None and mig_target_cg is not None:
                mig_col_proxy = collection.model_copy(
                    update={
                        "embedding_provider": str(
                            mig_meta.get("target_embedding_provider")
                            or collection.embedding_provider
                        ),
                        "embedding_model": str(
                            mig_meta.get("target_embedding_model") or collection.embedding_model
                        ),
                        "vector_dimension": int(
                            mig_meta.get("target_vector_dimension") or collection.vector_dimension
                        ),
                    }
                )
                mig_dg = next_doc_gen + 1
                mig_ver_id = uuid4()
                mig_fp = self._compute_fingerprint(
                    collection=mig_col_proxy,
                    collection_generation=mig_target_cg,
                    extracted=extracted is not None,
                )
                await uow.versions.create(
                    DocumentVersionRecord(
                        id=mig_ver_id,
                        tenant_id=tenant_id,
                        collection_id=collection_id,
                        document_id=saved_doc.id,
                        collection_generation=mig_target_cg,
                        generation=mig_dg,
                        content_hash=content_hash,
                        indexing_fingerprint=mig_fp,
                        identity_version=DOCUMENT_IDENTITY_VERSION,
                        chunk_count=len(raw_chunks),
                        status=DocumentVersionStatus.STAGED,
                        source_size_bytes=source_bytes,
                        metadata={
                            "embedding_provider": mig_col_proxy.embedding_provider,
                            "embedding_model": mig_col_proxy.embedding_model,
                            "vector_dimension": mig_col_proxy.vector_dimension,
                            **({_SOURCE_KEY: source_metadata} if source_metadata else {}),
                        },
                        created_at=now,
                    )
                )
                mig_chunks = [
                    StoredChunkRecord(
                        id=derive_versioned_chunk_id(
                            saved_doc.id, mig_dg, chunk.chunk_index, chunk.content_hash
                        ),
                        tenant_id=tenant_id,
                        collection_id=collection_id,
                        document_id=saved_doc.id,
                        version_id=mig_ver_id,
                        collection_generation=mig_target_cg,
                        generation=mig_dg,
                        chunk_index=chunk.chunk_index,
                        content=chunk.content,
                        content_hash=chunk.content_hash,
                        token_count=chunk.token_count,
                        metadata=chunk.metadata,
                        created_at=now,
                    )
                    for chunk in raw_chunks
                ]
                await uow.chunks.upsert_version_chunks(mig_chunks)
                mig_ev_idemp = (
                    f"upsert:{tenant_id}:{collection_id}:{saved_doc.id}:"
                    f"cg:{mig_target_cg}:dg:{mig_dg}"
                )
                mig_ev_id = uuid5(RAGFORGE_TENANT_NAMESPACE, f"urn:ragforge:event:{mig_ev_idemp}")
                mig_env = EventEnvelope(
                    schema_version=1,
                    event_id=mig_ev_id,
                    event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
                    aggregate_type="document",
                    aggregate_id=saved_doc.id,
                    tenant_id=tenant_id,
                    collection_id=collection_id,
                    collection_generation=mig_target_cg,
                    generation=mig_dg,
                    idempotency_key=mig_ev_idemp,
                    correlation_id=corr_id,
                    occurred_at=now,
                    payload={
                        "version_id": str(mig_ver_id),
                        "collection_generation": mig_target_cg,
                        "document_generation": mig_dg,
                        "chunk_count": len(mig_chunks),
                    },
                )
                await uow.outbox.append(OutboxEventRecord(envelope=mig_env, created_at=now))

            await uow.commit()

            logger.info(
                "Committed distributed ingestion document=%s version=%s cg=%d dg=%d "
                "event=%s correlation_id=%s",
                saved_doc.id,
                version_id,
                target_col_gen,
                next_doc_gen,
                event_id,
                corr_id,
            )
            return DistributedIngestReceipt(
                job_id=job_id,
                document_id=saved_doc.id,
                version_id=version_id,
                collection_generation=target_col_gen,
                document_generation=next_doc_gen,
                event_id=event_id,
                correlation_id=corr_id,
                status="pending",
                chunk_count=len(stored_chunks),
            )

    async def ingest_file(
        self,
        *,
        tenant_id: UUID,
        collection_id: UUID,
        canonical_source_path: str,
        data: bytes,
        file_name: str | None = None,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        force: bool = False,
        abandoned: Abandoned | None = None,
        **options: Any,
    ) -> DistributedIngestReceipt:
        """Extract a file and ingest it with its pages, sections and tables.

        An unchanged file is recognized by its hash and not even parsed again. When
        ``abandoned`` returns before the file is extracted, nothing is stored. ``options`` are
        those of :meth:`ingest_text_document`.

        Raises:
            DocumentExtractionError: the file cannot be read (see its subclasses).
        """
        if self._extractor is None:
            raise ConfigurationError("Document extraction is not configured.")
        source = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "extraction": self._extractor.fingerprint_payload(),
        }
        if not force:
            unchanged = await self._unchanged_file(
                tenant_id,
                collection_id,
                canonical_source_path.strip(),
                source,
                title,
                options.get("correlation_id"),
            )
            if unchanged is not None:
                return unchanged
        name = file_name or canonical_source_path
        extracted = await self._extractor.extract(
            name, data, tenant_id=tenant_id, abandoned=abandoned
        )
        report = extracted.report
        info: dict[str, Any] = {
            "format": report.format,
            "file_bytes": len(data),
            "pages": report.pages,
            "tables": report.tables,
            "ocr_pages": len(report.ocr_pages),
            "pages_without_text": len(report.pages_without_text),
            "properties": extracted.properties,
        }
        return await self.ingest_text_document(
            tenant_id=tenant_id,
            collection_id=collection_id,
            canonical_source_path=canonical_source_path,
            content=extracted.text,
            title=title or extracted.title or Path(name).name,
            mime_type=detect_format(name, data),
            metadata={
                **(metadata or {}),
                "extraction": {k: v for k, v in info.items() if v is not None},
                **document_date(extracted.properties),
            },
            force=force,
            extracted=extracted,
            source_metadata=source,
            **options,
        )

    async def _unchanged_file(
        self,
        tenant_id: UUID,
        collection_id: UUID,
        source_path: str,
        source: dict[str, Any],
        title: str | None,
        correlation_id: UUID | None,
    ) -> DistributedIngestReceipt | None:
        """Receipt for a file whose current version came from the same bytes and settings."""
        async with self._uow_factory() as uow:
            collection = await get_collection(
                uow.session, tenant_id=tenant_id, collection_id=collection_id
            )
            document = await uow.documents.get_by_source(tenant_id, collection_id, source_path)
            if (
                collection is None
                or document is None
                or document.deleted_at is not None
                or document.current_version_id is None
                or document.status != DocumentLifecycleStatus.ACTIVE
                or (title and title.strip() != document.title)
            ):
                return None
            version = await uow.versions.get_by_id(tenant_id, document.current_version_id)
            if (
                version is None
                or version.collection_generation != collection.active_generation
                or version.metadata.get(_SOURCE_KEY) != source
                or version.indexing_fingerprint
                != self._compute_fingerprint(
                    collection=collection,
                    collection_generation=collection.active_generation,
                    extracted=True,
                )
            ):
                return None
            return DistributedIngestReceipt(
                job_id=None,
                document_id=document.id,
                version_id=version.id,
                collection_generation=version.collection_generation,
                document_generation=document.active_generation,
                event_id=None,
                correlation_id=correlation_id or new_correlation_id(),
                status="skipped",
                chunk_count=version.chunk_count,
            )

    async def ingest_path(
        self,
        path: str | Path,
        *,
        tenant_id: UUID,
        collection_id: UUID,
        force: bool = False,
        correlation_id: UUID | None = None,
        auto_provision: bool = False,
        tenant_slug: str | None = None,
        collection_name: str = "ragforge_chunks",
        embedding_provider_name: str = "deterministic",
        embedding_model: str = "deterministic-64",
        vector_dimension: int = 64,
        on_failure: Callable[[Path, str], None] | None = None,
    ) -> list[DistributedIngestReceipt]:
        """Discover local files and enqueue each into PostgreSQL + outbox cleanly.

        A file that cannot be extracted is reported to ``on_failure`` and skipped; without
        it the error is raised.
        """
        extensions = set(self._loaders)
        if self._extractor is not None:
            extensions |= set(EXTENSIONS)
        files = discover_documents(path, supported_extensions=extensions)
        receipts: list[DistributedIngestReceipt] = []
        base_corr = correlation_id or new_correlation_id()

        for fpath in files:
            loader = self._loaders.get(fpath.suffix.lower())
            if loader is None:
                try:
                    receipt = await self.ingest_file(
                        tenant_id=tenant_id,
                        collection_id=collection_id,
                        canonical_source_path=canonicalize_source_path(fpath),
                        data=await asyncio.to_thread(fpath.read_bytes),
                        file_name=fpath.name,
                        correlation_id=base_corr,
                        force=force,
                        auto_provision=auto_provision,
                        tenant_slug=tenant_slug,
                        collection_name=collection_name,
                        embedding_provider_name=embedding_provider_name,
                        embedding_model=embedding_model,
                        vector_dimension=vector_dimension,
                    )
                except (DocumentExtractionError, OSError) as exc:
                    # One unreadable file must not keep the rest of a directory out.
                    logger.error("Skipped file=%s: %s", fpath.name, exc)
                    if on_failure is None:
                        raise
                    on_failure(fpath, str(exc))
                    continue
                receipts.append(receipt)
                continue
            loaded = await loader.load(fpath)
            canon = canonicalize_source_path(fpath)
            receipt = await self.ingest_text_document(
                tenant_id=tenant_id,
                collection_id=collection_id,
                canonical_source_path=canon,
                content=loaded.raw_content or "",
                title=loaded.title,
                mime_type=loaded.source_type,
                metadata=loaded.metadata,
                correlation_id=base_corr,
                force=force,
                auto_provision=auto_provision,
                tenant_slug=tenant_slug,
                collection_name=collection_name,
                embedding_provider_name=embedding_provider_name,
                embedding_model=embedding_model,
                vector_dimension=vector_dimension,
            )
            receipts.append(receipt)
        return receipts

    async def delete_document(
        self,
        *,
        tenant_id: UUID,
        collection_id: UUID,
        document_id: UUID,
        correlation_id: UUID | None = None,
    ) -> DistributedIngestReceipt:
        """Tombstone document and append delete_document outbox event atomically."""
        corr_id = correlation_id or new_correlation_id()
        now = datetime.now(UTC)

        async with self._uow_factory() as uow:
            collection = await get_collection(
                uow.session, tenant_id=tenant_id, collection_id=collection_id, lock="share"
            )
            if collection is None:
                raise DocumentNotFoundError(
                    f"Collection {collection_id} not found for tenant {tenant_id}."
                )
            doc = await uow.documents.get_by_id(tenant_id, collection_id, document_id)
            if doc is None:
                raise DocumentNotFoundError(
                    f"Document {document_id} not found for tenant {tenant_id}."
                )
            # Same advisory lock as ingestion and worker activation: the generation we
            # read below cannot advance underneath this tombstone.
            await acquire_document_lock(
                uow.session,
                tenant_id=tenant_id,
                collection_id=collection_id,
                source_key=doc.canonical_source_path,
            )
            refresh_after_lock(uow)
            doc = await uow.documents.get_by_id(tenant_id, collection_id, document_id)
            if doc is None:
                raise DocumentNotFoundError(
                    f"Document {document_id} not found for tenant {tenant_id}."
                )
            if doc.deleted_at is not None:
                # Idempotent: the earlier tombstone already enqueued vector cleanup.
                await uow.commit()
                return DistributedIngestReceipt(
                    job_id=None,
                    document_id=doc.id,
                    version_id=doc.current_version_id,
                    collection_generation=collection.active_generation,
                    document_generation=doc.active_generation,
                    event_id=None,
                    correlation_id=corr_id,
                    status="deleted",
                    chunk_count=0,
                )
            # Highest generation ever staged (not just the active one): staged-but-not-yet
            # activated generations must be covered by the cleanup bound too, and the key
            # stays unique across delete -> re-ingest -> delete cycles.
            delete_gen = max(
                doc.active_generation,
                await get_next_document_generation(
                    uow.session, tenant_id=tenant_id, document_id=doc.id
                )
                - 1,
            )
            await uow.documents.soft_delete(tenant_id, collection_id, document_id, now)

            job_id = uuid4()
            await uow.jobs.create(
                IndexingJobRecord(
                    id=job_id,
                    tenant_id=tenant_id,
                    collection_id=collection_id,
                    job_type=IndexingJobType.DELETE_DOC,
                    status=IndexingJobStatus.PENDING,
                    target_path=doc.canonical_source_path,
                    idempotency_key=f"delete:{tenant_id}:{collection_id}:{doc.id}:dg:{delete_gen}",
                    correlation_id=corr_id,
                    created_at=now,
                )
            )
            event_idemp = (
                f"delete:{tenant_id}:{collection_id}:{doc.id}:"
                f"cg:{collection.active_generation}:dg:{delete_gen}"
            )
            event_id = uuid5(RAGFORGE_TENANT_NAMESPACE, f"urn:ragforge:event:{event_idemp}")
            envelope = EventEnvelope(
                schema_version=1,
                event_id=event_id,
                event_type=OutboxEventType.DELETE_DOCUMENT,
                aggregate_type="document",
                aggregate_id=doc.id,
                tenant_id=tenant_id,
                collection_id=collection_id,
                collection_generation=collection.active_generation,
                generation=delete_gen,
                idempotency_key=event_idemp,
                correlation_id=corr_id,
                occurred_at=now,
                payload={"job_id": str(job_id)},
            )
            await uow.outbox.append(OutboxEventRecord(envelope=envelope, created_at=now))
            await uow.commit()

            return DistributedIngestReceipt(
                job_id=job_id,
                document_id=doc.id,
                version_id=doc.current_version_id,
                collection_generation=collection.active_generation,
                document_generation=delete_gen,
                event_id=event_id,
                correlation_id=corr_id,
                status="deleting",
                chunk_count=0,
            )

    async def start_collection_migration(
        self,
        *,
        tenant_id: UUID,
        collection_id: UUID,
        target_embedding_provider: str,
        target_embedding_model: str,
        target_vector_dimension: int,
        correlation_id: UUID | None = None,
    ) -> list[DistributedIngestReceipt]:
        """Stage new collection_generation versions + outbox events for all active docs."""
        async with self._uow_factory() as uow:
            col = await get_collection(
                uow.session, tenant_id=tenant_id, collection_id=collection_id, lock="update"
            )
            if col is None:
                raise ConfigurationError(f"Collection {collection_id} not found.")
            target_cg = col.active_generation + 1
            if col.embedding_space_id is not None:
                bound = await uow.embedding_spaces.get(col.embedding_space_id)
                if bound is not None and (
                    bound.spec.provider,
                    bound.spec.model,
                    bound.dimension,
                ) == (target_embedding_provider, target_embedding_model, target_vector_dimension):
                    # Same-space rebuild: the new epoch lives in the same space and index.
                    # Skip generations left behind by aborted embedding migrations (their
                    # bindings to other spaces are immutable).
                    target_cg = 1 + max(
                        col.active_generation,
                        await max_collection_generation(
                            uow.session, tenant_id=tenant_id, collection_id=collection_id
                        ),
                        await uow.embedding_migrations.max_target_generation(
                            tenant_id, collection_id
                        ),
                    )
                    await uow.embedding_spaces.bind_generation(
                        tenant_id, collection_id, target_cg, bound.id
                    )
                else:
                    raise ConfigurationError(
                        "Collection is bound to an embedding space; change its embedding "
                        "space with 'ragforge embeddings start' instead."
                    )
            receipts = await self.stage_collection_migration(
                uow,
                collection=col,
                target_generation=target_cg,
                target_embedding_provider=target_embedding_provider,
                target_embedding_model=target_embedding_model,
                target_vector_dimension=target_vector_dimension,
                correlation_id=correlation_id,
            )
            await uow.commit()
            return receipts

    async def enter_collection_migration(
        self,
        uow: PostgresUnitOfWork,
        *,
        collection: CollectionRecord,
        target_generation: int,
        target_embedding_provider: str,
        target_embedding_model: str,
        target_vector_dimension: int,
        migration_metadata: dict[str, Any] | None = None,
    ) -> CollectionRecord:
        """Within the caller's transaction, switch the collection to ``migrating``.

        From the commit of this transaction on, every ingestion, update and deletion
        observes the marker (it reads the collection FOR SHARE in its own transaction) and
        dual-stages into ``target_generation``. ``collection`` must have been read with
        ``lock="update"`` in ``uow``, which waits out in-flight ingestions. Nothing is
        copied here: the M1.8 online backfill stages pre-existing documents afterwards in
        bounded batches, without the collection-wide exclusive lock.
        """
        migrating = await begin_collection_migration(
            uow.session,
            tenant_id=collection.tenant_id,
            collection_id=collection.id,
            expected_generation=collection.active_generation,
            target_generation=target_generation,
            target_embedding_provider=target_embedding_provider,
            target_embedding_model=target_embedding_model,
            target_vector_dimension=target_vector_dimension,
            extra_metadata=migration_metadata,
        )
        if migrating is None:
            raise ConfigurationError(f"Collection {collection.id} could not enter migrating state.")
        return migrating

    async def stage_collection_migration(
        self,
        uow: PostgresUnitOfWork,
        *,
        collection: CollectionRecord,
        target_generation: int,
        target_embedding_provider: str,
        target_embedding_model: str,
        target_vector_dimension: int,
        migration_metadata: dict[str, Any] | None = None,
        correlation_id: UUID | None = None,
    ) -> list[DistributedIngestReceipt]:
        """Within the caller's transaction, enter ``migrating`` and stage the new epoch.

        ``collection`` must have been read with ``lock="update"`` in ``uow``: FOR UPDATE
        waits out in-flight ingestions (FOR SHARE) and blocks new ones until commit, so
        every live-epoch version that exists is visible to the copy below and every later
        ingestion observes status='migrating' and dual-stages.
        """
        corr_id = correlation_id or new_correlation_id()
        col = collection
        tenant_id = col.tenant_id
        collection_id = col.id
        target_cg = target_generation
        migrating = await self.enter_collection_migration(
            uow,
            collection=col,
            target_generation=target_cg,
            target_embedding_provider=target_embedding_provider,
            target_embedding_model=target_embedding_model,
            target_vector_dimension=target_vector_dimension,
            migration_metadata=migration_metadata,
        )

        docs = await uow.documents.list_active(tenant_id, collection_id)
        receipts: list[DistributedIngestReceipt] = []
        now = datetime.now(UTC)

        for doc in docs:
            # Source = newest live-epoch content, not merely the active version: a doc
            # whose update (or very first version) is still in flight must carry that
            # content into the new epoch, or finalize would silently revert/drop it.
            active_ver = await get_latest_version_for_collection_generation(
                uow.session,
                tenant_id=tenant_id,
                document_id=doc.id,
                collection_generation=col.active_generation,
                statuses=(DocumentVersionStatus.STAGED, DocumentVersionStatus.ACTIVE),
            )
            if active_ver is None:
                continue
            receipts.append(
                await self.stage_document_copy(
                    uow,
                    collection=migrating,
                    document_id=doc.id,
                    source_version=active_ver,
                    target_generation=target_cg,
                    target_embedding_provider=target_embedding_provider,
                    target_embedding_model=target_embedding_model,
                    target_vector_dimension=target_vector_dimension,
                    correlation_id=corr_id,
                    now=now,
                )
            )

        return receipts

    async def stage_document_copy(
        self,
        uow: PostgresUnitOfWork,
        *,
        collection: CollectionRecord,
        document_id: UUID,
        source_version: DocumentVersionRecord,
        target_generation: int,
        target_embedding_provider: str,
        target_embedding_model: str,
        target_vector_dimension: int,
        correlation_id: UUID,
        now: datetime,
    ) -> DistributedIngestReceipt:
        """Copy one document version's chunks into ``target_generation`` as a STAGED version.

        Appends the upsert event to the outbox in the caller's transaction. The caller must
        hold the collection lock (and, outside of migration staging, the document lock) so
        the document generation allocated here cannot race another writer.
        """
        tenant_id = collection.tenant_id
        collection_id = collection.id
        target_cg = target_generation
        corr_id = correlation_id
        doc_id = document_id
        active_ver = source_version
        active_chunks = await uow.chunks.list_by_version(tenant_id, active_ver.id)
        next_doc_gen = await get_next_document_generation(
            uow.session, tenant_id=tenant_id, document_id=doc_id
        )

        new_version_id = uuid4()
        fingerprint = self._compute_fingerprint(
            collection=collection.model_copy(
                update={
                    "embedding_provider": target_embedding_provider,
                    "embedding_model": target_embedding_model,
                    "vector_dimension": target_vector_dimension,
                }
            ),
            collection_generation=target_cg,
            extracted=_SOURCE_KEY in active_ver.metadata,
        )
        await uow.versions.create(
            DocumentVersionRecord(
                id=new_version_id,
                tenant_id=tenant_id,
                collection_id=collection_id,
                document_id=doc_id,
                collection_generation=target_cg,
                generation=next_doc_gen,
                content_hash=active_ver.content_hash,
                indexing_fingerprint=fingerprint,
                identity_version=active_ver.identity_version,
                chunk_count=len(active_chunks),
                status=DocumentVersionStatus.STAGED,
                source_size_bytes=active_ver.source_size_bytes,
                metadata={
                    "embedding_provider": target_embedding_provider,
                    "embedding_model": target_embedding_model,
                    "vector_dimension": target_vector_dimension,
                    **{k: v for k, v in active_ver.metadata.items() if k == _SOURCE_KEY},
                },
                created_at=now,
            )
        )
        migrated_chunks = [
            StoredChunkRecord(
                id=derive_versioned_chunk_id(doc_id, next_doc_gen, c.chunk_index, c.content_hash),
                tenant_id=tenant_id,
                collection_id=collection_id,
                document_id=doc_id,
                version_id=new_version_id,
                collection_generation=target_cg,
                generation=next_doc_gen,
                chunk_index=c.chunk_index,
                content=c.content,
                content_hash=c.content_hash,
                token_count=c.token_count,
                metadata=c.metadata,
                created_at=now,
            )
            for c in active_chunks
        ]
        await uow.chunks.upsert_version_chunks(migrated_chunks)

        event_idemp = (
            f"upsert:{tenant_id}:{collection_id}:{doc_id}:cg:{target_cg}:dg:{next_doc_gen}"
        )
        event_id = uuid5(RAGFORGE_TENANT_NAMESPACE, f"urn:ragforge:event:{event_idemp}")
        envelope = EventEnvelope(
            schema_version=1,
            event_id=event_id,
            event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
            aggregate_type="document",
            aggregate_id=doc_id,
            tenant_id=tenant_id,
            collection_id=collection_id,
            collection_generation=target_cg,
            generation=next_doc_gen,
            idempotency_key=event_idemp,
            correlation_id=corr_id,
            occurred_at=now,
            payload={
                "version_id": str(new_version_id),
                "collection_generation": target_cg,
                "document_generation": next_doc_gen,
                "chunk_count": len(migrated_chunks),
            },
        )
        await uow.outbox.append(OutboxEventRecord(envelope=envelope, created_at=now))
        return DistributedIngestReceipt(
            job_id=None,
            document_id=doc_id,
            version_id=new_version_id,
            collection_generation=target_cg,
            document_generation=next_doc_gen,
            event_id=event_id,
            correlation_id=corr_id,
            status="staged",
            chunk_count=len(migrated_chunks),
        )

    async def finalize_collection_migration(
        self,
        *,
        tenant_id: UUID,
        collection_id: UUID,
        expected_generation: int,
        target_generation: int,
        correlation_id: UUID | None = None,
    ) -> bool:
        """Promote collection active_generation and emit cleanup event for prior epoch."""
        corr_id = correlation_id or new_correlation_id()
        now = datetime.now(UTC)
        async with self._uow_factory() as uow:
            # FOR UPDATE: no ingestion can stage new versions while readiness is evaluated.
            col = await get_collection(
                uow.session, tenant_id=tenant_id, collection_id=collection_id, lock="update"
            )
            if col is None:
                return False
            if (
                col.status != "migrating"
                or col.active_generation != expected_generation
                or (col.metadata.get("migration") or {}).get("target_generation")
                != target_generation
                # Embedding-space migrations are activated by EmbeddingMigrationService
                # (verified completeness, retained rollback index, no eager cleanup).
                or (col.metadata.get("migration") or {}).get("migration_id") is not None
            ):
                logger.warning(
                    "Refusing migration finalize collection=%s: status=%s active_cg=%d "
                    "expected_cg=%d target_cg=%d",
                    collection_id,
                    col.status,
                    col.active_generation,
                    expected_generation,
                    target_generation,
                )
                return False
            pending = await self._unready_migration_documents(
                uow,
                tenant_id=tenant_id,
                collection_id=collection_id,
                live_generation=expected_generation,
                target_generation=target_generation,
            )
            if pending:
                # Promoting now would point documents at versions whose vectors do not
                # exist yet and then purge the old epoch: retrieval loss.
                logger.warning(
                    "Refusing migration finalize collection=%s: %d document(s) not yet "
                    "indexed in target cg=%d (e.g. %s)",
                    collection_id,
                    len(pending),
                    target_generation,
                    pending[0],
                )
                return False
            mig = dict(col.metadata.get("migration") or {})
            promoted = await complete_collection_migration(
                uow.session,
                tenant_id=tenant_id,
                collection_id=collection_id,
                expected_generation=expected_generation,
                new_generation=target_generation,
                embedding_provider=mig.get("target_embedding_provider"),
                embedding_model=mig.get("target_embedding_model"),
                vector_dimension=mig.get("target_vector_dimension"),
            )
            if not promoted:
                return False

            docs = await uow.documents.list_active(tenant_id, collection_id)
            for doc in docs:
                ver_target = await uow.versions.get_by_generation(
                    tenant_id,
                    doc.id,
                    generation=doc.active_generation,
                )
                if ver_target is None or ver_target.collection_generation < target_generation:
                    candidate = await get_latest_version_for_collection_generation(
                        uow.session,
                        tenant_id=tenant_id,
                        document_id=doc.id,
                        collection_generation=target_generation,
                        statuses=(DocumentVersionStatus.ACTIVE,),
                    )
                    if candidate is not None:
                        await uow.versions.mark_status(
                            tenant_id,
                            candidate.id,
                            DocumentVersionStatus.ACTIVE,
                            activated_at=now,
                        )
                        await uow.versions.supersede_prior_versions(
                            tenant_id, doc.id, candidate.generation
                        )
                        await uow.documents.mark_status(
                            tenant_id,
                            collection_id,
                            doc.id,
                            DocumentLifecycleStatus.ACTIVE,
                            active_generation=candidate.generation,
                            current_version_id=candidate.id,
                        )

            event_idemp = f"col-cleanup:{tenant_id}:{collection_id}:cg:{target_generation}"
            envelope = EventEnvelope(
                schema_version=1,
                event_id=uuid5(RAGFORGE_TENANT_NAMESPACE, f"urn:ragforge:event:{event_idemp}"),
                event_type=OutboxEventType.DELETE_STALE_GENERATION,
                aggregate_type="collection",
                aggregate_id=collection_id,
                tenant_id=tenant_id,
                collection_id=collection_id,
                collection_generation=target_generation,
                generation=0,
                idempotency_key=event_idemp,
                correlation_id=corr_id,
                occurred_at=now,
                payload={"active_collection_generation": target_generation},
            )
            await uow.outbox.append(OutboxEventRecord(envelope=envelope, created_at=now))
            await uow.commit()
            return True

    async def _unready_migration_documents(
        self,
        uow: PostgresUnitOfWork,
        *,
        tenant_id: UUID,
        collection_id: UUID,
        live_generation: int,
        target_generation: int,
    ) -> list[UUID]:
        """Return live documents whose newest target-epoch version is not yet ACTIVE.

        A worker marks a version ACTIVE only after its Qdrant points are upserted and
        verified, so ACTIVE is the durable "vectors exist" signal.
        """
        pending: list[UUID] = []
        for doc in await uow.documents.list_active(tenant_id, collection_id):
            newest_target = await get_latest_version_for_collection_generation(
                uow.session,
                tenant_id=tenant_id,
                document_id=doc.id,
                collection_generation=target_generation,
            )
            if newest_target is not None:
                if newest_target.status != DocumentVersionStatus.ACTIVE:
                    pending.append(doc.id)
                continue
            live_content = await get_latest_version_for_collection_generation(
                uow.session,
                tenant_id=tenant_id,
                document_id=doc.id,
                collection_generation=live_generation,
                statuses=(DocumentVersionStatus.STAGED, DocumentVersionStatus.ACTIVE),
            )
            if live_content is not None:
                pending.append(doc.id)
        return pending

    async def get_job_status(self, tenant_id: UUID, job_id: UUID) -> IndexingJobRecord | None:
        """Fetch current persistent job status scoped by tenant_id."""
        async with self._uow_factory() as uow:
            return await uow.jobs.get_by_id(tenant_id, job_id)

    async def replay_dead_letter(self, tenant_id: UUID, event_id: UUID) -> bool:
        """Manually requeue a dead-lettered outbox event back to pending."""
        now = datetime.now(UTC)
        async with self._uow_factory() as uow:
            replayed = await uow.outbox.replay_dead_letter(tenant_id, event_id, now)
            await uow.commit()
            return replayed

    async def replay_dead_letters(
        self,
        *,
        tenant_id: UUID | None = None,
        batch_size: int = 100,
        max_events: int | None = None,
        after_sequence_id: int = 0,
    ) -> dict[str, Any]:
        """Bulk-requeue dead-lettered outbox events, bounded and resumable (M1.8).

        Each batch commits on its own, in sequence order, so an interrupted replay is
        resumed by running it again (replayed events are no longer dead-lettered) or from
        the returned ``cursor``. Requeued events go through the normal publisher, so the
        publisher's fair claim and admission cap pace them: a large replay cannot flood the
        broker or starve other tenants, and workers drop stale generations idempotently.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if max_events is not None and max_events <= 0:
            raise ValueError("max_events must be positive")
        cursor = max(0, int(after_sequence_id))
        replayed = batches = 0
        while max_events is None or replayed < max_events:
            limit = batch_size if max_events is None else min(batch_size, max_events - replayed)
            async with self._uow_factory() as uow:
                seq_ids = await uow.outbox.replay_dead_letters(
                    now=datetime.now(UTC),
                    limit=limit,
                    tenant_id=tenant_id,
                    after_sequence_id=cursor,
                )
                await uow.commit()
            if not seq_ids:
                break
            batches += 1
            replayed += len(seq_ids)
            cursor = seq_ids[-1]
            logger.info(
                "Replayed dead-letter batch=%d events=%d total=%d cursor=%d tenant=%s",
                batches,
                len(seq_ids),
                replayed,
                cursor,
                tenant_id,
            )
            if len(seq_ids) < limit:
                break
        return {
            "replayed": replayed,
            "batches": batches,
            "cursor": cursor,
            "tenant_id": str(tenant_id) if tenant_id is not None else None,
            "reached_max_events": max_events is not None and replayed >= max_events,
        }
