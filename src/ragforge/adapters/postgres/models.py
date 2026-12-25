from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Computed,
    DateTime,
    Double,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    MetaData,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from ragforge.domain.enums import (
    ApiCredentialEventType,
    ApiScope,
    EmbeddingDistance,
    EmbeddingMigrationStatus,
    EmbeddingSpaceStatus,
)
from ragforge.domain.usage import LATENCY_BUCKETS

NAMING_CONVENTION: dict[str, str] = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_N_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Declarative base for PostgreSQL ORM models."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class TenantORM(Base):
    """Authoritative tenant account record."""

    __tablename__ = "tenants"
    __table_args__ = (
        CheckConstraint("status IN ('active', 'suspended', 'deleted')", name="status_valid"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    slug: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'active'"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class CollectionORM(Base):
    """Tenant-scoped collection metadata and embedding configuration."""

    __tablename__ = "collections"
    __table_args__ = (
        CheckConstraint("vector_dimension > 0", name="vector_dimension_positive"),
        CheckConstraint("active_generation >= 1", name="active_generation_positive"),
        CheckConstraint("status IN ('active', 'migrating', 'deleting')", name="status_valid"),
        CheckConstraint("serving_epoch >= 0", name="serving_epoch_non_negative"),
        UniqueConstraint("tenant_id", "name", name="uq_collections_tenant_name"),
        UniqueConstraint("tenant_id", "id", name="uq_collections_tenant_id"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    tenant_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="RESTRICT"),
        nullable=False,
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    qdrant_collection: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_provider: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_model: Mapped[str] = mapped_column(Text, nullable=False)
    vector_dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    active_generation: Mapped[int] = mapped_column(
        BigInteger, nullable=False, server_default=text("1")
    )
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'active'"))
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    # Embedding space serving active_generation (NULL: legacy, deployment-configured).
    embedding_space_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("embedding_spaces.id", ondelete="RESTRICT"),
        nullable=True,
        index=True,
    )
    # Incremented by a database trigger (migration 20261221_0005) whenever the serving
    # generation or embedding space changes; never written by the application.
    serving_epoch: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default=text("0"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class DocumentORM(Base):
    """Authoritative document aggregate scoped by tenant and collection."""

    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint(
            "status IN ('active', 'updating', 'deleting', 'deleted')",
            name="status_valid",
        ),
        CheckConstraint("active_generation >= 0", name="active_generation_non_negative"),
        CheckConstraint(
            "(status = 'deleted') = (deleted_at IS NOT NULL)",
            name="deleted_status_consistency",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "collection_id"],
            ["collections.tenant_id", "collections.id"],
            ondelete="RESTRICT",
            name="fk_documents_tenant_collection",
        ),
        UniqueConstraint(
            "tenant_id",
            "collection_id",
            "canonical_source_path",
            name="uq_documents_tenant_collection_source",
        ),
        UniqueConstraint(
            "tenant_id",
            "collection_id",
            "id",
            name="uq_documents_tenant_collection_id",
        ),
        Index(
            "idx_documents_active_collection",
            "tenant_id",
            "collection_id",
            "status",
            postgresql_where=text("deleted_at IS NULL"),
        ),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    tenant_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    collection_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    canonical_source_path: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    mime_type: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'active'"))
    current_version_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey(
            "document_versions.id",
            ondelete="SET NULL",
            use_alter=True,
            name="fk_documents_current_version",
        ),
        nullable=True,
    )
    active_generation: Mapped[int] = mapped_column(
        BigInteger, nullable=False, server_default=text("0")
    )
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class DocumentVersionORM(Base):
    """Immutable version snapshot for a stored document generation."""

    __tablename__ = "document_versions"
    __table_args__ = (
        CheckConstraint("collection_generation >= 1", name="collection_generation_positive"),
        CheckConstraint("generation >= 1", name="generation_positive"),
        CheckConstraint("identity_version >= 1", name="identity_version_positive"),
        CheckConstraint("chunk_count >= 0", name="chunk_count_non_negative"),
        CheckConstraint(
            "status IN ('staged', 'active', 'superseded', 'failed')",
            name="status_valid",
        ),
        CheckConstraint(
            "source_size_bytes IS NULL OR source_size_bytes >= 0",
            name="source_size_non_negative",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "collection_id", "document_id"],
            ["documents.tenant_id", "documents.collection_id", "documents.id"],
            ondelete="CASCADE",
            name="fk_doc_versions_document",
        ),
        UniqueConstraint("tenant_id", "document_id", "generation", name="uq_doc_versions_doc_gen"),
        UniqueConstraint("tenant_id", "id", name="uq_doc_versions_tenant_id"),
        Index("idx_doc_versions_doc_status", "tenant_id", "document_id", "status"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    tenant_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    collection_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    document_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    collection_generation: Mapped[int] = mapped_column(
        BigInteger, nullable=False, server_default=text("1")
    )
    generation: Mapped[int] = mapped_column(BigInteger, nullable=False)
    content_hash: Mapped[str] = mapped_column(Text, nullable=False)
    indexing_fingerprint: Mapped[str] = mapped_column(Text, nullable=False)
    identity_version: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("2"))
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'staged'"))
    source_size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ChunkORM(Base):
    """Authoritative text and metadata chunk stored without derived dense vectors."""

    __tablename__ = "chunks"
    __table_args__ = (
        CheckConstraint("collection_generation >= 1", name="collection_generation_positive"),
        CheckConstraint("generation >= 1", name="generation_positive"),
        CheckConstraint("chunk_index >= 0", name="chunk_index_non_negative"),
        CheckConstraint("token_count >= 0", name="token_count_non_negative"),
        ForeignKeyConstraint(
            ["tenant_id", "collection_id", "document_id"],
            ["documents.tenant_id", "documents.collection_id", "documents.id"],
            ondelete="CASCADE",
            name="fk_chunks_document",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "version_id"],
            ["document_versions.tenant_id", "document_versions.id"],
            ondelete="CASCADE",
            name="fk_chunks_version",
        ),
        UniqueConstraint("version_id", "chunk_index", name="uq_chunks_version_index"),
        Index("idx_chunks_search_tsv", "search_tsv", postgresql_using="gin"),
        Index(
            "idx_chunks_active_doc_gen",
            "tenant_id",
            "collection_id",
            "document_id",
            "generation",
        ),
        Index(
            "idx_chunks_tenant_doc_gen",
            "tenant_id",
            "document_id",
            "generation",
        ),
        Index(
            "idx_chunks_collection_gen",
            "tenant_id",
            "collection_id",
            "collection_generation",
        ),
        Index(
            "idx_chunks_extra_gin",
            "extra",
            postgresql_using="gin",
            postgresql_ops={"extra": "jsonb_path_ops"},
        ),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    tenant_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    collection_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    document_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    version_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    collection_generation: Mapped[int] = mapped_column(
        BigInteger, nullable=False, server_default=text("1")
    )
    generation: Mapped[int] = mapped_column(BigInteger, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    section_header: Mapped[str | None] = mapped_column(Text, nullable=True)
    start_char_idx: Mapped[int | None] = mapped_column(Integer, nullable=True)
    end_char_idx: Mapped[int | None] = mapped_column(Integer, nullable=True)
    extra: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    search_tsv: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed(
            "setweight(to_tsvector('english', COALESCE(section_header, '')), 'A') || "
            "setweight(to_tsvector('english', content), 'B')",
            persisted=True,
        ),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class IndexingJobORM(Base):
    """Persistent collection-scoped indexing job queue with single-runner constraint."""

    __tablename__ = "indexing_jobs"
    __table_args__ = (
        CheckConstraint(
            "job_type IN ('index_path', 'prune', 'delete_doc', 'migrate_collection')",
            name="job_type_valid",
        ),
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed', 'cancelled')",
            name="status_valid",
        ),
        CheckConstraint("attempts >= 0", name="attempts_non_negative"),
        CheckConstraint("max_attempts >= 1", name="max_attempts_positive"),
        ForeignKeyConstraint(
            ["tenant_id", "collection_id"],
            ["collections.tenant_id", "collections.id"],
            ondelete="CASCADE",
            name="fk_indexing_jobs_tenant_collection",
        ),
        Index(
            "uq_indexing_jobs_idempotency",
            "tenant_id",
            "collection_id",
            "idempotency_key",
            unique=True,
            postgresql_where=text("idempotency_key IS NOT NULL"),
        ),
        Index(
            "idx_indexing_jobs_one_running_per_collection",
            "collection_id",
            unique=True,
            postgresql_where=text("status = 'running'"),
        ),
        Index(
            "idx_indexing_jobs_claimable",
            "status",
            "next_attempt_at",
            "created_at",
            postgresql_where=text("status IN ('pending', 'running')"),
        ),
        Index(
            "idx_indexing_jobs_failed",
            "created_at",
            postgresql_where=text("status = 'failed'"),
        ),
        Index(
            "idx_indexing_jobs_finished_at",
            "completed_at",
            postgresql_where=text("status IN ('completed', 'cancelled')"),
        ),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    tenant_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    collection_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    job_type: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'pending'"))
    target_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    idempotency_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    options: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    stats: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("3"))
    next_attempt_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    locked_by: Mapped[str | None] = mapped_column(Text, nullable=True)
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    correlation_id: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class OutboxEventORM(Base):
    """Transactional outbox table persisting versioned EventEnvelope records atomically."""

    __tablename__ = "outbox_events"
    __table_args__ = (
        CheckConstraint("schema_version >= 1", name="schema_version_positive"),
        CheckConstraint("collection_generation >= 1", name="collection_generation_positive"),
        CheckConstraint("generation >= 0", name="generation_non_negative"),
        CheckConstraint("attempts >= 0", name="attempts_non_negative"),
        CheckConstraint("max_attempts >= 1", name="max_attempts_positive"),
        CheckConstraint(
            "status IN ('pending', 'processing', 'completed', 'dead_letter')",
            name="status_valid",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "collection_id"],
            ["collections.tenant_id", "collections.id"],
            ondelete="RESTRICT",
            name="fk_outbox_events_tenant_collection",
        ),
        UniqueConstraint("event_id", name="uq_outbox_events_event_id"),
        UniqueConstraint(
            "tenant_id", "idempotency_key", name="uq_outbox_events_tenant_idempotency"
        ),
        Index(
            "idx_outbox_events_claimable",
            "status",
            "next_attempt_at",
            "sequence_id",
            postgresql_where=text("status IN ('pending', 'processing')"),
        ),
        Index(
            "idx_outbox_events_tenant_open",
            "tenant_id",
            "sequence_id",
            postgresql_where=text("status IN ('pending', 'processing')"),
        ),
        Index(
            "idx_outbox_events_dead_letter",
            "tenant_id",
            "sequence_id",
            postgresql_where=text("status = 'dead_letter'"),
        ),
        Index(
            "idx_outbox_events_completed_at",
            "processed_at",
            postgresql_where=text("status = 'completed'"),
        ),
    )

    sequence_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    event_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("1"))
    tenant_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    collection_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    aggregate_type: Mapped[str] = mapped_column(Text, nullable=False)
    aggregate_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    collection_generation: Mapped[int] = mapped_column(
        BigInteger, nullable=False, server_default=text("1")
    )
    generation: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default=text("0"))
    event_type: Mapped[str] = mapped_column(Text, nullable=False)
    idempotency_key: Mapped[str] = mapped_column(Text, nullable=False)
    correlation_id: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), nullable=True)
    causation_id: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), nullable=True)
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'pending'"))
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("5"))
    next_attempt_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    locked_by: Mapped[str | None] = mapped_column(Text, nullable=True)
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


def _sql_in(values: list[str]) -> str:
    return ", ".join(f"'{v}'" for v in values)


API_SCOPE_VALUES = sorted(scope.value for scope in ApiScope)
API_CREDENTIAL_EVENT_VALUES = sorted(event.value for event in ApiCredentialEventType)


class ApiCredentialORM(Base):
    """Tenant API credential. Stores only a SHA-256 digest of the key, never the key."""

    __tablename__ = "api_credentials"
    __table_args__ = (
        UniqueConstraint("key_id", name="uq_api_credentials_key_id"),
        UniqueConstraint("secret_hash", name="uq_api_credentials_secret_hash"),
        UniqueConstraint("tenant_id", "id", name="uq_api_credentials_tenant_id"),
        CheckConstraint("key_id ~ '^[0-9a-f]{16}$'", name="key_id_format"),
        CheckConstraint("secret_hash ~ '^[0-9a-f]{64}$'", name="secret_hash_format"),
        CheckConstraint("hash_algorithm IN ('sha256')", name="hash_algorithm_valid"),
        CheckConstraint("char_length(name) BETWEEN 1 AND 200", name="name_length"),
        CheckConstraint(
            f"cardinality(scopes) >= 1 AND scopes <@ ARRAY[{_sql_in(API_SCOPE_VALUES)}]::text[]",
            name="scopes_valid",
        ),
        CheckConstraint("status IN ('active', 'revoked')", name="status_valid"),
        CheckConstraint(
            "(status = 'revoked') = (revoked_at IS NOT NULL)", name="revoked_consistency"
        ),
        CheckConstraint(
            "expires_at IS NULL OR expires_at > created_at", name="expiry_after_creation"
        ),
        CheckConstraint(
            "rotated_from_id IS NULL OR rotated_from_id <> id", name="no_self_rotation"
        ),
        # A rotation chain never crosses tenants.
        ForeignKeyConstraint(
            ["tenant_id", "rotated_from_id"],
            ["api_credentials.tenant_id", "api_credentials.id"],
            name="fk_api_credentials_rotated_from_same_tenant",
            ondelete="RESTRICT",
        ),
        # At most one live successor per rotated credential.
        Index(
            "uq_api_credentials_active_successor",
            "rotated_from_id",
            unique=True,
            postgresql_where=text("status = 'active' AND rotated_from_id IS NOT NULL"),
        ),
        Index("idx_api_credentials_tenant_status", "tenant_id", "status"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    tenant_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="RESTRICT"),
        nullable=False,
    )
    key_id: Mapped[str] = mapped_column(Text, nullable=False)
    secret_hash: Mapped[str] = mapped_column(Text, nullable=False)
    hash_algorithm: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'sha256'")
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    scopes: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'active'"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    created_by: Mapped[str] = mapped_column(Text, nullable=False)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    rotated_from_id: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), nullable=True)


class ApiCredentialEventORM(Base):
    """Append-only credential audit trail (no key material, ever).

    ``tenant_id``/``credential_id`` are deliberately not foreign keys: audit history must
    outlive the rows it describes.
    """

    __tablename__ = "api_credential_events"
    __table_args__ = (
        CheckConstraint(
            f"event_type IN ({_sql_in(API_CREDENTIAL_EVENT_VALUES)})", name="event_type_valid"
        ),
        Index("idx_api_credential_events_tenant_time", "tenant_id", "occurred_at"),
        Index("idx_api_credential_events_credential", "credential_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    event_type: Mapped[str] = mapped_column(Text, nullable=False)
    tenant_id: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), nullable=True)
    credential_id: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), nullable=True)
    key_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    actor: Mapped[str | None] = mapped_column(Text, nullable=True)
    details: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )


class UsageRollupORM(Base):
    """Aggregated usage. No foreign keys: static API keys may name a tenant without a row."""

    __tablename__ = "usage_rollups"
    __table_args__ = (
        CheckConstraint("granularity IN ('hour', 'day')", name="granularity_valid"),
        CheckConstraint(
            f"cardinality(latency_buckets) = {LATENCY_BUCKETS}", name="latency_buckets_length"
        ),
        Index("idx_usage_rollups_age", "granularity", "bucket_start"),
    )

    tenant_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    granularity: Mapped[str] = mapped_column(Text, primary_key=True)
    bucket_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    operation: Mapped[str] = mapped_column(Text, primary_key=True)
    outcome: Mapped[str] = mapped_column(Text, primary_key=True, server_default=text("''"))
    key_id: Mapped[str] = mapped_column(Text, primary_key=True, server_default=text("''"))
    scope: Mapped[str] = mapped_column(Text, primary_key=True, server_default=text("''"))
    provider: Mapped[str] = mapped_column(Text, primary_key=True, server_default=text("''"))
    model: Mapped[str] = mapped_column(Text, primary_key=True, server_default=text("''"))
    count: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default=text("0"))
    latency_seconds: Mapped[float] = mapped_column(Double, nullable=False, server_default=text("0"))
    latency_max_seconds: Mapped[float] = mapped_column(
        Double, nullable=False, server_default=text("0")
    )
    latency_buckets: Mapped[list[int]] = mapped_column(ARRAY(BigInteger), nullable=False)
    items: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default=text("0"))
    input_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default=text("0"))
    output_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default=text("0"))
    cost_nano_usd: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default=text("0"))
    unpriced: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default=text("0"))


EMBEDDING_DISTANCE_VALUES = sorted(d.value for d in EmbeddingDistance)
EMBEDDING_SPACE_STATUS_VALUES = sorted(s.value for s in EmbeddingSpaceStatus)
EMBEDDING_MIGRATION_STATUS_VALUES = sorted(s.value for s in EmbeddingMigrationStatus)
OPEN_EMBEDDING_MIGRATION_STATUSES = ["activated", "rolled_back", "running"]


class EmbeddingSpaceORM(Base):
    """Registered embedding space. Immutable except for its retirement.

    ``qdrant_collection`` is unique: one vector index never holds two spaces, so vectors
    of different dimensions or distance metrics can never be mixed in an index.
    """

    __tablename__ = "embedding_spaces"
    __table_args__ = (
        UniqueConstraint("name", name="uq_embedding_spaces_name"),
        UniqueConstraint("qdrant_collection", name="uq_embedding_spaces_qdrant_collection"),
        CheckConstraint("char_length(name) BETWEEN 1 AND 255", name="name_length"),
        CheckConstraint("provider ~ '^[a-z0-9_.-]{1,64}$'", name="provider_format"),
        CheckConstraint("char_length(model) BETWEEN 1 AND 512", name="model_length"),
        CheckConstraint("char_length(model_revision) <= 128", name="model_revision_length"),
        CheckConstraint("dimension BETWEEN 1 AND 65536", name="dimension_range"),
        CheckConstraint(
            f"distance IN ({_sql_in(EMBEDDING_DISTANCE_VALUES)})", name="distance_valid"
        ),
        CheckConstraint("fingerprint ~ '^[0-9a-f]{64}$'", name="fingerprint_format"),
        CheckConstraint(
            "qdrant_collection ~ '^[A-Za-z0-9_.-]{1,255}$'", name="qdrant_collection_format"
        ),
        CheckConstraint(
            f"status IN ({_sql_in(EMBEDDING_SPACE_STATUS_VALUES)})", name="status_valid"
        ),
        CheckConstraint(
            "(status = 'retired') = (retired_at IS NOT NULL)", name="retired_consistency"
        ),
        Index("idx_embedding_spaces_fingerprint", "fingerprint"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    provider: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    model_revision: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("''"))
    dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    distance: Mapped[str] = mapped_column(Text, nullable=False)
    fingerprint: Mapped[str] = mapped_column(Text, nullable=False)
    qdrant_collection: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'active'"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    retired_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class CollectionGenerationSpaceORM(Base):
    """Immutable binding: which embedding space holds a collection generation's vectors."""

    __tablename__ = "collection_generation_spaces"
    __table_args__ = (
        CheckConstraint("collection_generation >= 1", name="collection_generation_positive"),
        ForeignKeyConstraint(
            ["tenant_id", "collection_id"],
            ["collections.tenant_id", "collections.id"],
            ondelete="CASCADE",
            name="fk_collection_generation_spaces_collection",
        ),
        ForeignKeyConstraint(
            ["embedding_space_id"],
            ["embedding_spaces.id"],
            ondelete="RESTRICT",
            name="fk_collection_generation_spaces_space",
        ),
        Index("idx_collection_generation_spaces_space", "embedding_space_id"),
    )

    tenant_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    collection_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    collection_generation: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    embedding_space_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class EmbeddingMigrationORM(Base):
    """Durable lifecycle of one collection's migration between embedding spaces."""

    __tablename__ = "embedding_migrations"
    __table_args__ = (
        CheckConstraint(
            f"status IN ({_sql_in(EMBEDDING_MIGRATION_STATUS_VALUES)})", name="status_valid"
        ),
        CheckConstraint("source_space_id <> target_space_id", name="spaces_distinct"),
        CheckConstraint("source_generation >= 1", name="source_generation_positive"),
        CheckConstraint("target_generation > source_generation", name="target_after_source"),
        CheckConstraint("char_length(requested_by) BETWEEN 1 AND 200", name="requested_by_length"),
        CheckConstraint(
            "status NOT IN ('activated', 'completed') OR activated_at IS NOT NULL",
            name="activated_consistency",
        ),
        CheckConstraint(
            "status NOT IN ('rolled_back', 'aborted') OR rolled_back_at IS NOT NULL",
            name="rolled_back_consistency",
        ),
        CheckConstraint(
            "(status IN ('completed', 'aborted')) = (finished_at IS NOT NULL)",
            name="finished_consistency",
        ),
        CheckConstraint(
            "cleanup_completed_at IS NULL OR finished_at IS NOT NULL",
            name="cleanup_after_finish",
        ),
        # M1.8 (revision 0007): activation fails closed until the backfill covered every
        # document that existed when the migration was initialized.
        CheckConstraint("backfill_staged >= 0", name="backfill_staged_non_negative"),
        CheckConstraint(
            "status NOT IN ('activated', 'completed') OR backfill_completed_at IS NOT NULL",
            name="activated_after_backfill",
        ),
        ForeignKeyConstraint(
            ["tenant_id", "collection_id"],
            ["collections.tenant_id", "collections.id"],
            ondelete="CASCADE",
            name="fk_embedding_migrations_collection",
        ),
        UniqueConstraint(
            "tenant_id",
            "collection_id",
            "target_generation",
            name="uq_embedding_migrations_target_generation",
        ),
        # At most one open (unfinished) migration per collection.
        Index(
            "uq_embedding_migrations_open",
            "tenant_id",
            "collection_id",
            unique=True,
            postgresql_where=text(f"status IN ({_sql_in(OPEN_EMBEDDING_MIGRATION_STATUSES)})"),
        ),
        Index("idx_embedding_migrations_status", "status"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    tenant_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    collection_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    source_space_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("embedding_spaces.id", ondelete="RESTRICT"),
        nullable=False,
    )
    target_space_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("embedding_spaces.id", ondelete="RESTRICT"),
        nullable=False,
    )
    source_generation: Mapped[int] = mapped_column(BigInteger, nullable=False)
    target_generation: Mapped[int] = mapped_column(BigInteger, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    requested_by: Mapped[str] = mapped_column(Text, nullable=False)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    verification: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    rolled_back_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    cleanup_completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_verified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    backfill_cursor: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), nullable=True)
    backfill_staged: Mapped[int] = mapped_column(
        BigInteger, nullable=False, server_default=text("0")
    )
    backfill_completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
