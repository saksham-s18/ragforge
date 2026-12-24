"""Initial M1.1 PostgreSQL schema for tenants, collections, documents, chunks, jobs, and outbox.

Revision ID: 20261211_0001
Revises:
Create Date: 2026-12-11
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20261211_0001"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "tenants",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("slug", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), server_default=sa.text("'active'"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('active', 'suspended', 'deleted')",
            name="ck_tenants_status_valid",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_tenants"),
        sa.UniqueConstraint("slug", name="uq_tenants_slug"),
    )

    op.create_table(
        "collections",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("qdrant_collection", sa.Text(), nullable=False),
        sa.Column("embedding_provider", sa.Text(), nullable=False),
        sa.Column("embedding_model", sa.Text(), nullable=False),
        sa.Column("vector_dimension", sa.Integer(), nullable=False),
        sa.Column(
            "active_generation", sa.BigInteger(), server_default=sa.text("1"), nullable=False
        ),
        sa.Column("status", sa.Text(), server_default=sa.text("'active'"), nullable=False),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("vector_dimension > 0", name="ck_collections_vector_dimension_positive"),
        sa.CheckConstraint(
            "active_generation >= 1",
            name="ck_collections_active_generation_positive",
        ),
        sa.CheckConstraint(
            "status IN ('active', 'migrating', 'deleting')",
            name="ck_collections_status_valid",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_collections_tenant_id_tenants",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_collections"),
        sa.UniqueConstraint("tenant_id", "id", name="uq_collections_tenant_id"),
        sa.UniqueConstraint("tenant_id", "name", name="uq_collections_tenant_name"),
    )

    op.create_table(
        "documents",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("collection_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("canonical_source_path", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("mime_type", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), server_default=sa.text("'active'"), nullable=False),
        sa.Column("current_version_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column(
            "active_generation", sa.BigInteger(), server_default=sa.text("0"), nullable=False
        ),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('active', 'updating', 'deleting', 'deleted')",
            name="ck_documents_status_valid",
        ),
        sa.CheckConstraint(
            "active_generation >= 0",
            name="ck_documents_active_generation_non_negative",
        ),
        sa.CheckConstraint(
            "(status = 'deleted') = (deleted_at IS NOT NULL)",
            name="ck_documents_deleted_status_consistency",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "collection_id"],
            ["collections.tenant_id", "collections.id"],
            name="fk_documents_tenant_collection",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_documents"),
        sa.UniqueConstraint(
            "tenant_id",
            "collection_id",
            "id",
            name="uq_documents_tenant_collection_id",
        ),
        sa.UniqueConstraint(
            "tenant_id",
            "collection_id",
            "canonical_source_path",
            name="uq_documents_tenant_collection_source",
        ),
    )
    op.create_index(
        "idx_documents_active_collection",
        "documents",
        ["tenant_id", "collection_id", "status"],
        unique=False,
        postgresql_where=sa.text("deleted_at IS NULL"),
    )

    op.create_table(
        "document_versions",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("collection_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("generation", sa.BigInteger(), nullable=False),
        sa.Column("content_hash", sa.Text(), nullable=False),
        sa.Column("indexing_fingerprint", sa.Text(), nullable=False),
        sa.Column("identity_version", sa.Integer(), server_default=sa.text("2"), nullable=False),
        sa.Column("chunk_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("status", sa.Text(), server_default=sa.text("'staged'"), nullable=False),
        sa.Column("source_size_bytes", sa.Integer(), nullable=True),
        sa.Column(
            "metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("activated_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("generation >= 1", name="ck_document_versions_generation_positive"),
        sa.CheckConstraint(
            "identity_version >= 1",
            name="ck_document_versions_identity_version_positive",
        ),
        sa.CheckConstraint(
            "chunk_count >= 0",
            name="ck_document_versions_chunk_count_non_negative",
        ),
        sa.CheckConstraint(
            "status IN ('staged', 'active', 'superseded', 'failed')",
            name="ck_document_versions_status_valid",
        ),
        sa.CheckConstraint(
            "source_size_bytes IS NULL OR source_size_bytes >= 0",
            name="ck_document_versions_source_size_non_negative",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "collection_id", "document_id"],
            ["documents.tenant_id", "documents.collection_id", "documents.id"],
            name="fk_doc_versions_document",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_document_versions"),
        sa.UniqueConstraint(
            "tenant_id", "document_id", "generation", name="uq_doc_versions_doc_gen"
        ),
        sa.UniqueConstraint("tenant_id", "id", name="uq_doc_versions_tenant_id"),
    )
    op.create_index(
        "idx_doc_versions_doc_status",
        "document_versions",
        ["tenant_id", "document_id", "status"],
        unique=False,
    )

    op.create_foreign_key(
        "fk_documents_current_version",
        "documents",
        "document_versions",
        ["current_version_id"],
        ["id"],
        ondelete="SET NULL",
    )

    op.create_table(
        "chunks",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("collection_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("version_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("generation", sa.BigInteger(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=True),
        sa.Column("section_header", sa.Text(), nullable=True),
        sa.Column("start_char_idx", sa.Integer(), nullable=True),
        sa.Column("end_char_idx", sa.Integer(), nullable=True),
        sa.Column(
            "extra",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "search_tsv",
            postgresql.TSVECTOR(),
            sa.Computed(
                "setweight(to_tsvector('english', COALESCE(section_header, '')), 'A') || "
                "setweight(to_tsvector('english', content), 'B')",
                persisted=True,
            ),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("generation >= 1", name="ck_chunks_generation_positive"),
        sa.CheckConstraint("chunk_index >= 0", name="ck_chunks_chunk_index_non_negative"),
        sa.CheckConstraint("token_count >= 0", name="ck_chunks_token_count_non_negative"),
        sa.ForeignKeyConstraint(
            ["tenant_id", "collection_id", "document_id"],
            ["documents.tenant_id", "documents.collection_id", "documents.id"],
            name="fk_chunks_document",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "version_id"],
            ["document_versions.tenant_id", "document_versions.id"],
            name="fk_chunks_version",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_chunks"),
        sa.UniqueConstraint("version_id", "chunk_index", name="uq_chunks_version_index"),
    )
    op.create_index(
        "idx_chunks_search_tsv", "chunks", ["search_tsv"], unique=False, postgresql_using="gin"
    )
    op.create_index(
        "idx_chunks_active_doc_gen",
        "chunks",
        ["tenant_id", "collection_id", "document_id", "generation"],
        unique=False,
    )
    op.create_index(
        "idx_chunks_tenant_doc_gen",
        "chunks",
        ["tenant_id", "document_id", "generation"],
        unique=False,
    )
    op.create_index(
        "idx_chunks_extra_gin",
        "chunks",
        ["extra"],
        unique=False,
        postgresql_using="gin",
        postgresql_ops={"extra": "jsonb_path_ops"},
    )

    op.create_table(
        "indexing_jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("collection_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("job_type", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), server_default=sa.text("'pending'"), nullable=False),
        sa.Column("target_path", sa.Text(), nullable=True),
        sa.Column("idempotency_key", sa.Text(), nullable=True),
        sa.Column(
            "options",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "stats",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("attempts", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("max_attempts", sa.Integer(), server_default=sa.text("3"), nullable=False),
        sa.Column(
            "next_attempt_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("locked_by", sa.Text(), nullable=True),
        sa.Column("locked_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("correlation_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "job_type IN ('index_path', 'prune', 'delete_doc', 'migrate_collection')",
            name="ck_indexing_jobs_job_type_valid",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed', 'cancelled')",
            name="ck_indexing_jobs_status_valid",
        ),
        sa.CheckConstraint("attempts >= 0", name="ck_indexing_jobs_attempts_non_negative"),
        sa.CheckConstraint("max_attempts >= 1", name="ck_indexing_jobs_max_attempts_positive"),
        sa.ForeignKeyConstraint(
            ["tenant_id", "collection_id"],
            ["collections.tenant_id", "collections.id"],
            name="fk_indexing_jobs_tenant_collection",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_indexing_jobs"),
    )
    op.create_index(
        "uq_indexing_jobs_idempotency",
        "indexing_jobs",
        ["tenant_id", "collection_id", "idempotency_key"],
        unique=True,
        postgresql_where=sa.text("idempotency_key IS NOT NULL"),
    )
    op.create_index(
        "idx_indexing_jobs_one_running_per_collection",
        "indexing_jobs",
        ["collection_id"],
        unique=True,
        postgresql_where=sa.text("status = 'running'"),
    )
    op.create_index(
        "idx_indexing_jobs_claimable",
        "indexing_jobs",
        ["status", "next_attempt_at", "created_at"],
        unique=False,
        postgresql_where=sa.text("status IN ('pending', 'running')"),
    )

    op.create_table(
        "outbox_events",
        sa.Column("sequence_id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("event_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("schema_version", sa.Integer(), server_default=sa.text("1"), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("collection_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("aggregate_type", sa.Text(), nullable=False),
        sa.Column("aggregate_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("generation", sa.BigInteger(), server_default=sa.text("0"), nullable=False),
        sa.Column("event_type", sa.Text(), nullable=False),
        sa.Column("idempotency_key", sa.Text(), nullable=False),
        sa.Column("correlation_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("causation_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column(
            "occurred_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "payload",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("status", sa.Text(), server_default=sa.text("'pending'"), nullable=False),
        sa.Column("attempts", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("max_attempts", sa.Integer(), server_default=sa.text("5"), nullable=False),
        sa.Column(
            "next_attempt_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("locked_by", sa.Text(), nullable=True),
        sa.Column("locked_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("processed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("schema_version >= 1", name="ck_outbox_events_schema_version_positive"),
        sa.CheckConstraint("generation >= 0", name="ck_outbox_events_generation_non_negative"),
        sa.CheckConstraint("attempts >= 0", name="ck_outbox_events_attempts_non_negative"),
        sa.CheckConstraint("max_attempts >= 1", name="ck_outbox_events_max_attempts_positive"),
        sa.CheckConstraint(
            "status IN ('pending', 'processing', 'completed', 'dead_letter')",
            name="ck_outbox_events_status_valid",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "collection_id"],
            ["collections.tenant_id", "collections.id"],
            name="fk_outbox_events_tenant_collection",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("sequence_id", name="pk_outbox_events"),
        sa.UniqueConstraint("event_id", name="uq_outbox_events_event_id"),
        sa.UniqueConstraint(
            "tenant_id", "idempotency_key", name="uq_outbox_events_tenant_idempotency"
        ),
    )
    op.create_index(
        "idx_outbox_events_claimable",
        "outbox_events",
        ["status", "next_attempt_at", "sequence_id"],
        unique=False,
        postgresql_where=sa.text("status IN ('pending', 'processing')"),
    )


def downgrade() -> None:
    op.drop_index("idx_outbox_events_claimable", table_name="outbox_events")
    op.drop_table("outbox_events")

    op.drop_index("idx_indexing_jobs_claimable", table_name="indexing_jobs")
    op.drop_index("idx_indexing_jobs_one_running_per_collection", table_name="indexing_jobs")
    op.drop_index("uq_indexing_jobs_idempotency", table_name="indexing_jobs")
    op.drop_table("indexing_jobs")

    op.drop_index("idx_chunks_extra_gin", table_name="chunks")
    op.drop_index("idx_chunks_tenant_doc_gen", table_name="chunks")
    op.drop_index("idx_chunks_active_doc_gen", table_name="chunks")
    op.drop_index("idx_chunks_search_tsv", table_name="chunks")
    op.drop_table("chunks")

    op.drop_constraint("fk_documents_current_version", "documents", type_="foreignkey")
    op.drop_index("idx_doc_versions_doc_status", table_name="document_versions")
    op.drop_table("document_versions")

    op.drop_index("idx_documents_active_collection", table_name="documents")
    op.drop_table("documents")

    op.drop_table("collections")
    op.drop_table("tenants")
