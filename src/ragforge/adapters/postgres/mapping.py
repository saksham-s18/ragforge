from datetime import UTC, datetime
from typing import Any

from ragforge.adapters.postgres.models import (
    ChunkORM,
    CollectionORM,
    DocumentORM,
    DocumentVersionORM,
    IndexingJobORM,
    OutboxEventORM,
)
from ragforge.domain.enums import (
    DocumentLifecycleStatus,
    DocumentVersionStatus,
    IndexingJobStatus,
    IndexingJobType,
    MimeType,
    OutboxEventStatus,
)
from ragforge.domain.models import (
    ChunkMetadata,
    CollectionRecord,
    DocumentVersionRecord,
    EventEnvelope,
    IndexingJobRecord,
    OutboxEventRecord,
    StoredChunkRecord,
    StoredDocumentRecord,
)


def ensure_utc(dt: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def ensure_optional_utc(dt: datetime | None) -> datetime | None:
    """Normalize an optional datetime to timezone-aware UTC."""
    return ensure_utc(dt) if dt is not None else None


def collection_from_orm(row: CollectionORM) -> CollectionRecord:
    """Convert a CollectionORM row into an authoritative CollectionRecord."""
    return CollectionRecord(
        id=row.id,
        tenant_id=row.tenant_id,
        name=row.name,
        qdrant_collection=row.qdrant_collection,
        embedding_provider=row.embedding_provider,
        embedding_model=row.embedding_model,
        vector_dimension=row.vector_dimension,
        active_generation=row.active_generation,
        status=row.status,
        metadata=dict(row.metadata_json or {}),
        embedding_space_id=row.embedding_space_id,
        serving_epoch=row.serving_epoch,
        created_at=ensure_utc(row.created_at),
        updated_at=ensure_utc(row.updated_at),
    )


def document_from_orm(row: DocumentORM) -> StoredDocumentRecord:
    """Convert a DocumentORM row into an authoritative StoredDocumentRecord."""
    return StoredDocumentRecord(
        id=row.id,
        tenant_id=row.tenant_id,
        collection_id=row.collection_id,
        canonical_source_path=row.canonical_source_path,
        title=row.title,
        mime_type=MimeType(row.mime_type),
        status=DocumentLifecycleStatus(row.status),
        current_version_id=row.current_version_id,
        active_generation=row.active_generation,
        metadata=dict(row.metadata_json or {}),
        deleted_at=ensure_optional_utc(row.deleted_at),
        created_at=ensure_utc(row.created_at),
        updated_at=ensure_utc(row.updated_at),
    )


def version_from_orm(row: DocumentVersionORM) -> DocumentVersionRecord:
    """Convert a DocumentVersionORM row into a DocumentVersionRecord."""
    return DocumentVersionRecord(
        id=row.id,
        tenant_id=row.tenant_id,
        collection_id=row.collection_id,
        document_id=row.document_id,
        collection_generation=row.collection_generation,
        generation=row.generation,
        content_hash=row.content_hash,
        indexing_fingerprint=row.indexing_fingerprint,
        identity_version=row.identity_version,
        chunk_count=row.chunk_count,
        status=DocumentVersionStatus(row.status),
        source_size_bytes=row.source_size_bytes,
        metadata=dict(row.metadata_json or {}),
        created_at=ensure_utc(row.created_at),
        activated_at=ensure_optional_utc(row.activated_at),
    )


def chunk_from_orm(row: ChunkORM) -> StoredChunkRecord:
    """Convert a ChunkORM row into a StoredChunkRecord without derived dense vectors."""
    return StoredChunkRecord(
        id=row.id,
        tenant_id=row.tenant_id,
        collection_id=row.collection_id,
        document_id=row.document_id,
        version_id=row.version_id,
        collection_generation=row.collection_generation,
        generation=row.generation,
        chunk_index=row.chunk_index,
        content=row.content,
        content_hash=row.content_hash,
        token_count=row.token_count,
        metadata=ChunkMetadata(
            page_number=row.page_number,
            section_header=row.section_header,
            start_char_idx=row.start_char_idx,
            end_char_idx=row.end_char_idx,
            extra=dict(row.extra or {}),
        ),
        created_at=ensure_utc(row.created_at),
    )


def job_from_orm(row: IndexingJobORM) -> IndexingJobRecord:
    """Convert an IndexingJobORM row into an IndexingJobRecord."""
    return IndexingJobRecord(
        id=row.id,
        tenant_id=row.tenant_id,
        collection_id=row.collection_id,
        job_type=IndexingJobType(row.job_type),
        status=IndexingJobStatus(row.status),
        target_path=row.target_path,
        idempotency_key=row.idempotency_key,
        options=dict(row.options or {}),
        stats=dict(row.stats or {}),
        error_message=row.error_message,
        attempts=row.attempts,
        max_attempts=row.max_attempts,
        next_attempt_at=ensure_utc(row.next_attempt_at),
        locked_by=row.locked_by,
        locked_until=ensure_optional_utc(row.locked_until),
        correlation_id=row.correlation_id,
        created_at=ensure_utc(row.created_at),
        started_at=ensure_optional_utc(row.started_at),
        completed_at=ensure_optional_utc(row.completed_at),
    )


def outbox_from_orm(row: OutboxEventORM) -> OutboxEventRecord:
    """Convert an OutboxEventORM row into an OutboxEventRecord with EventEnvelope."""
    envelope = EventEnvelope(
        schema_version=row.schema_version,
        event_id=row.event_id,
        event_type=row.event_type,
        aggregate_type=row.aggregate_type,
        aggregate_id=row.aggregate_id,
        tenant_id=row.tenant_id,
        collection_id=row.collection_id,
        collection_generation=row.collection_generation,
        generation=row.generation,
        idempotency_key=row.idempotency_key,
        correlation_id=row.correlation_id,
        causation_id=row.causation_id,
        occurred_at=ensure_utc(row.occurred_at),
        payload=dict(row.payload or {}),
    )
    return OutboxEventRecord(
        sequence_id=row.sequence_id,
        envelope=envelope,
        status=OutboxEventStatus(row.status),
        attempts=row.attempts,
        max_attempts=row.max_attempts,
        next_attempt_at=ensure_utc(row.next_attempt_at),
        locked_by=row.locked_by,
        locked_until=ensure_optional_utc(row.locked_until),
        last_error=row.last_error,
        created_at=ensure_utc(row.created_at),
        processed_at=ensure_optional_utc(row.processed_at),
    )


def envelope_payload_to_dict(envelope: EventEnvelope) -> dict[str, Any]:
    """Serialize frozen EventEnvelope payload to plain JSON-compatible dict for JSONB storage."""
    dumped = envelope.model_dump(mode="json")
    return dict(dumped.get("payload", {}))
