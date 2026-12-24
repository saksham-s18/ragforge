"""Add versioned embedding spaces, generation bindings and embedding migrations.

Additive only: three new tables plus one nullable column (``collections.embedding_space_id``).
No existing row is read, rewritten or deleted, so upgrade and downgrade preserve tenants,
documents, versions, chunks and every vector in Qdrant.

There is deliberately no automatic backfill: ``collections.qdrant_collection`` historically
recorded the *logical* collection name, which is not necessarily the Qdrant index the
workers wrote to. Existing collections therefore stay unbound and keep the pre-M1.5
behaviour (deployment-configured provider and index) until an operator registers their
embedding space and adopts them with ``ragforge embeddings adopt``, which verifies that
every active chunk's point really exists in that space's index before binding.

Downgrade drops only the objects added here. A partial downgrade (to 20261214_0003, data
kept) is refused while it would leave pre-M1.5 code unable to serve a collection: an
embedding migration is open or awaiting cleanup, or a collection is served by a
generation that a completed migration moved into another embedding space's index.
Override with ``alembic -x allow_lossy_embedding_downgrade=true downgrade ...`` or
``RAGFORGE_ALLOW_LOSSY_EMBEDDING_DOWNGRADE=1``. Downgrading to ``base`` drops all data
anyway and is not guarded.

Revision ID: 20261220_0004
Revises: 20261214_0003
Create Date: 2026-12-20
"""

import os
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import context, op
from sqlalchemy.dialects import postgresql

revision: str = "20261220_0004"
down_revision: str | Sequence[str] | None = "20261214_0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Frozen at this revision on purpose (migrations must not import mutable app code).
_DISTANCES = "'cosine', 'dot', 'euclid'"
_SPACE_STATUSES = "'active', 'retired'"
_MIGRATION_STATUSES = "'aborted', 'activated', 'completed', 'rolled_back', 'running'"
_OPEN_MIGRATION_STATUSES = "'activated', 'rolled_back', 'running'"


def upgrade() -> None:
    op.create_table(
        "embedding_spaces",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("model_revision", sa.Text(), server_default=sa.text("''"), nullable=False),
        sa.Column("dimension", sa.Integer(), nullable=False),
        sa.Column("distance", sa.Text(), nullable=False),
        sa.Column("fingerprint", sa.Text(), nullable=False),
        sa.Column("qdrant_collection", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), server_default=sa.text("'active'"), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("retired_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_embedding_spaces"),
        sa.UniqueConstraint("name", name="uq_embedding_spaces_name"),
        sa.UniqueConstraint("qdrant_collection", name="uq_embedding_spaces_qdrant_collection"),
        sa.CheckConstraint(
            "char_length(name) BETWEEN 1 AND 255", name="ck_embedding_spaces_name_length"
        ),
        sa.CheckConstraint(
            "provider ~ '^[a-z0-9_.-]{1,64}$'", name="ck_embedding_spaces_provider_format"
        ),
        sa.CheckConstraint(
            "char_length(model) BETWEEN 1 AND 512", name="ck_embedding_spaces_model_length"
        ),
        sa.CheckConstraint(
            "char_length(model_revision) <= 128",
            name="ck_embedding_spaces_model_revision_length",
        ),
        sa.CheckConstraint(
            "dimension BETWEEN 1 AND 65536", name="ck_embedding_spaces_dimension_range"
        ),
        sa.CheckConstraint(
            f"distance IN ({_DISTANCES})", name="ck_embedding_spaces_distance_valid"
        ),
        sa.CheckConstraint(
            "fingerprint ~ '^[0-9a-f]{64}$'", name="ck_embedding_spaces_fingerprint_format"
        ),
        sa.CheckConstraint(
            "qdrant_collection ~ '^[A-Za-z0-9_.-]{1,255}$'",
            name="ck_embedding_spaces_qdrant_collection_format",
        ),
        sa.CheckConstraint(
            f"status IN ({_SPACE_STATUSES})", name="ck_embedding_spaces_status_valid"
        ),
        sa.CheckConstraint(
            "(status = 'retired') = (retired_at IS NOT NULL)",
            name="ck_embedding_spaces_retired_consistency",
        ),
    )
    op.create_index("idx_embedding_spaces_fingerprint", "embedding_spaces", ["fingerprint"])

    op.add_column(
        "collections",
        sa.Column("embedding_space_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.create_foreign_key(
        "fk_collections_embedding_space_id_embedding_spaces",
        "collections",
        "embedding_spaces",
        ["embedding_space_id"],
        ["id"],
        ondelete="RESTRICT",
    )
    op.create_index("ix_collections_embedding_space_id", "collections", ["embedding_space_id"])

    op.create_table(
        "collection_generation_spaces",
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("collection_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("collection_generation", sa.BigInteger(), nullable=False),
        sa.Column("embedding_space_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint(
            "tenant_id",
            "collection_id",
            "collection_generation",
            name="pk_collection_generation_spaces",
        ),
        sa.CheckConstraint(
            "collection_generation >= 1",
            name="ck_collection_generation_spaces_collection_generation_positive",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "collection_id"],
            ["collections.tenant_id", "collections.id"],
            name="fk_collection_generation_spaces_collection",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["embedding_space_id"],
            ["embedding_spaces.id"],
            name="fk_collection_generation_spaces_space",
            ondelete="RESTRICT",
        ),
    )
    op.create_index(
        "idx_collection_generation_spaces_space",
        "collection_generation_spaces",
        ["embedding_space_id"],
    )

    op.create_table(
        "embedding_migrations",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("collection_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("source_space_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("target_space_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("source_generation", sa.BigInteger(), nullable=False),
        sa.Column("target_generation", sa.BigInteger(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("requested_by", sa.Text(), nullable=False),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column(
            "verification",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("activated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("rolled_back_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("cleanup_completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_verified_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_embedding_migrations"),
        sa.CheckConstraint(
            f"status IN ({_MIGRATION_STATUSES})", name="ck_embedding_migrations_status_valid"
        ),
        sa.CheckConstraint(
            "source_space_id <> target_space_id", name="ck_embedding_migrations_spaces_distinct"
        ),
        sa.CheckConstraint(
            "source_generation >= 1", name="ck_embedding_migrations_source_generation_positive"
        ),
        sa.CheckConstraint(
            "target_generation > source_generation",
            name="ck_embedding_migrations_target_after_source",
        ),
        sa.CheckConstraint(
            "char_length(requested_by) BETWEEN 1 AND 200",
            name="ck_embedding_migrations_requested_by_length",
        ),
        sa.CheckConstraint(
            "status NOT IN ('activated', 'completed') OR activated_at IS NOT NULL",
            name="ck_embedding_migrations_activated_consistency",
        ),
        sa.CheckConstraint(
            "status NOT IN ('rolled_back', 'aborted') OR rolled_back_at IS NOT NULL",
            name="ck_embedding_migrations_rolled_back_consistency",
        ),
        sa.CheckConstraint(
            "(status IN ('completed', 'aborted')) = (finished_at IS NOT NULL)",
            name="ck_embedding_migrations_finished_consistency",
        ),
        sa.CheckConstraint(
            "cleanup_completed_at IS NULL OR finished_at IS NOT NULL",
            name="ck_embedding_migrations_cleanup_after_finish",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "collection_id"],
            ["collections.tenant_id", "collections.id"],
            name="fk_embedding_migrations_collection",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["source_space_id"],
            ["embedding_spaces.id"],
            name="fk_embedding_migrations_source_space_id_embedding_spaces",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["target_space_id"],
            ["embedding_spaces.id"],
            name="fk_embedding_migrations_target_space_id_embedding_spaces",
            ondelete="RESTRICT",
        ),
        sa.UniqueConstraint(
            "tenant_id",
            "collection_id",
            "target_generation",
            name="uq_embedding_migrations_target_generation",
        ),
    )
    op.create_index(
        "uq_embedding_migrations_open",
        "embedding_migrations",
        ["tenant_id", "collection_id"],
        unique=True,
        postgresql_where=sa.text(f"status IN ({_OPEN_MIGRATION_STATUSES})"),
    )
    op.create_index("idx_embedding_migrations_status", "embedding_migrations", ["status"])


def _lossy_downgrade_allowed() -> bool:
    flag = context.get_x_argument(as_dictionary=True).get("allow_lossy_embedding_downgrade", "")
    env_flag = os.environ.get("RAGFORGE_ALLOW_LOSSY_EMBEDDING_DOWNGRADE", "")
    return flag.lower() in ("1", "true", "yes") or env_flag.lower() in ("1", "true", "yes")


def _refuse_unservable_downgrade() -> None:
    # Alembic resolves a "base" destination to None: everything is dropped, no guard.
    if context.get_revision_argument() is None or _lossy_downgrade_allowed():
        return
    bind = op.get_bind()
    unfinished: int = bind.execute(
        sa.text(
            f"SELECT count(*) FROM embedding_migrations WHERE status IN "
            f"({_OPEN_MIGRATION_STATUSES}) OR (finished_at IS NOT NULL "
            "AND cleanup_completed_at IS NULL)"
        )
    ).scalar_one()
    moved: int = bind.execute(
        sa.text(
            "SELECT count(*) FROM collections c WHERE EXISTS (SELECT 1 FROM "
            "embedding_migrations m WHERE m.tenant_id = c.tenant_id AND "
            "m.collection_id = c.id AND m.status = 'completed' AND "
            "m.target_generation = c.active_generation)"
        )
    ).scalar_one()
    if unfinished or moved:
        raise RuntimeError(
            f"Refusing to downgrade below 20261220_0004: {unfinished} embedding migration(s) "
            f"open or awaiting cleanup and {moved} collection(s) served from a migrated "
            "embedding space; pre-M1.5 code could not serve them. Roll back / retire the "
            "migrations first, or pass -x allow_lossy_embedding_downgrade=true."
        )


def downgrade() -> None:
    _refuse_unservable_downgrade()
    op.drop_index("idx_embedding_migrations_status", table_name="embedding_migrations")
    op.drop_index("uq_embedding_migrations_open", table_name="embedding_migrations")
    op.drop_table("embedding_migrations")
    op.drop_index(
        "idx_collection_generation_spaces_space", table_name="collection_generation_spaces"
    )
    op.drop_table("collection_generation_spaces")
    op.drop_index("ix_collections_embedding_space_id", table_name="collections")
    op.drop_constraint(
        "fk_collections_embedding_space_id_embedding_spaces", "collections", type_="foreignkey"
    )
    op.drop_column("collections", "embedding_space_id")
    op.drop_index("idx_embedding_spaces_fingerprint", table_name="embedding_spaces")
    op.drop_table("embedding_spaces")
