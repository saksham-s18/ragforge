"""M1.6 integrity guards: serving epoch, immutable embedding spaces and migration lifecycle.

Why a new revision instead of amending 20261220_0004: databases (including the shared
test database) are already at 0004, and Alembic never re-runs an applied revision, so
amending it would silently leave those databases without these guards.

* ``collections.serving_epoch``: a counter maintained ONLY by PostgreSQL. A trigger
  increments it whenever the serving generation or embedding space of a collection
  changes, and refuses any direct write. Retrieval pins the epoch at scope resolution and
  re-checks it, so an activation followed by a rollback (A -> B -> A) is still detected.
* ``embedding_spaces``: provider, model, revision, dimension, distance, fingerprint, index
  name, id and created_at are immutable; the only permitted transition is
  active -> retired (with ``retired_at``), which is final.
* ``collection_generation_spaces``: bindings are insert-only (rows may still be removed
  by the collection's ON DELETE CASCADE).
* ``embedding_migrations``: identity columns are immutable, status follows the lifecycle
  graph (running -> activated | rolled_back; activated -> rolled_back | completed;
  rolled_back -> aborted), and lifecycle timestamps are write-once.

Violations raise SQLSTATE 23514 (check_violation), translated by the application into a
sanitized integrity error. Existing rows are not modified (serving_epoch starts at 0).

Downgrade drops exactly these objects; no data needed by older code is removed.

Revision ID: 20261221_0005
Revises: 20261220_0004
Create Date: 2026-12-21
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261221_0005"
down_revision: str | Sequence[str] | None = "20261220_0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_SERVING_EPOCH_FN = """
CREATE OR REPLACE FUNCTION ragforge_collections_serving_epoch() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.active_generation IS DISTINCT FROM OLD.active_generation
       OR NEW.embedding_space_id IS DISTINCT FROM OLD.embedding_space_id THEN
        NEW.serving_epoch := OLD.serving_epoch + 1;
    ELSIF NEW.serving_epoch IS DISTINCT FROM OLD.serving_epoch THEN
        RAISE EXCEPTION 'collections.serving_epoch is maintained by the database'
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END;
$$;
"""

_SPACE_GUARD_FN = """
CREATE OR REPLACE FUNCTION ragforge_embedding_spaces_guard() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.id IS DISTINCT FROM OLD.id
       OR NEW.provider IS DISTINCT FROM OLD.provider
       OR NEW.model IS DISTINCT FROM OLD.model
       OR NEW.model_revision IS DISTINCT FROM OLD.model_revision
       OR NEW.dimension IS DISTINCT FROM OLD.dimension
       OR NEW.distance IS DISTINCT FROM OLD.distance
       OR NEW.fingerprint IS DISTINCT FROM OLD.fingerprint
       OR NEW.qdrant_collection IS DISTINCT FROM OLD.qdrant_collection
       OR NEW.created_at IS DISTINCT FROM OLD.created_at THEN
        RAISE EXCEPTION 'embedding space identity is immutable'
            USING ERRCODE = 'check_violation';
    END IF;
    IF OLD.status = 'retired'
       AND (NEW.status IS DISTINCT FROM OLD.status
            OR NEW.retired_at IS DISTINCT FROM OLD.retired_at) THEN
        RAISE EXCEPTION 'embedding space retirement is final'
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END;
$$;
"""

_BINDING_GUARD_FN = """
CREATE OR REPLACE FUNCTION ragforge_generation_bindings_guard() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'collection generation bindings are immutable'
        USING ERRCODE = 'check_violation';
END;
$$;
"""

_MIGRATION_GUARD_FN = """
CREATE OR REPLACE FUNCTION ragforge_embedding_migrations_guard() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.id IS DISTINCT FROM OLD.id
       OR NEW.tenant_id IS DISTINCT FROM OLD.tenant_id
       OR NEW.collection_id IS DISTINCT FROM OLD.collection_id
       OR NEW.source_space_id IS DISTINCT FROM OLD.source_space_id
       OR NEW.target_space_id IS DISTINCT FROM OLD.target_space_id
       OR NEW.source_generation IS DISTINCT FROM OLD.source_generation
       OR NEW.target_generation IS DISTINCT FROM OLD.target_generation
       OR NEW.requested_by IS DISTINCT FROM OLD.requested_by
       OR NEW.created_at IS DISTINCT FROM OLD.created_at THEN
        RAISE EXCEPTION 'embedding migration identity is immutable'
            USING ERRCODE = 'check_violation';
    END IF;
    IF NEW.status IS DISTINCT FROM OLD.status AND NOT (
           (OLD.status = 'running' AND NEW.status IN ('activated', 'rolled_back'))
        OR (OLD.status = 'activated' AND NEW.status IN ('rolled_back', 'completed'))
        OR (OLD.status = 'rolled_back' AND NEW.status = 'aborted')
    ) THEN
        RAISE EXCEPTION 'illegal embedding migration transition % -> %', OLD.status, NEW.status
            USING ERRCODE = 'check_violation';
    END IF;
    IF (OLD.activated_at IS NOT NULL AND NEW.activated_at IS DISTINCT FROM OLD.activated_at)
       OR (OLD.rolled_back_at IS NOT NULL
           AND NEW.rolled_back_at IS DISTINCT FROM OLD.rolled_back_at)
       OR (OLD.finished_at IS NOT NULL AND NEW.finished_at IS DISTINCT FROM OLD.finished_at)
       OR (OLD.cleanup_completed_at IS NOT NULL
           AND NEW.cleanup_completed_at IS DISTINCT FROM OLD.cleanup_completed_at) THEN
        RAISE EXCEPTION 'embedding migration lifecycle timestamps are write-once'
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END;
$$;
"""


def upgrade() -> None:
    op.add_column(
        "collections",
        sa.Column("serving_epoch", sa.BigInteger(), server_default=sa.text("0"), nullable=False),
    )
    op.create_check_constraint(
        "ck_collections_serving_epoch_non_negative", "collections", "serving_epoch >= 0"
    )
    op.execute(_SERVING_EPOCH_FN)
    op.execute(
        "CREATE TRIGGER trg_collections_serving_epoch BEFORE UPDATE ON collections "
        "FOR EACH ROW EXECUTE FUNCTION ragforge_collections_serving_epoch()"
    )
    op.execute(_SPACE_GUARD_FN)
    op.execute(
        "CREATE TRIGGER trg_embedding_spaces_guard BEFORE UPDATE ON embedding_spaces "
        "FOR EACH ROW EXECUTE FUNCTION ragforge_embedding_spaces_guard()"
    )
    op.execute(_BINDING_GUARD_FN)
    op.execute(
        "CREATE TRIGGER trg_generation_bindings_guard BEFORE UPDATE "
        "ON collection_generation_spaces "
        "FOR EACH ROW EXECUTE FUNCTION ragforge_generation_bindings_guard()"
    )
    op.execute(_MIGRATION_GUARD_FN)
    op.execute(
        "CREATE TRIGGER trg_embedding_migrations_guard BEFORE UPDATE ON embedding_migrations "
        "FOR EACH ROW EXECUTE FUNCTION ragforge_embedding_migrations_guard()"
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_embedding_migrations_guard ON embedding_migrations")
    op.execute("DROP FUNCTION IF EXISTS ragforge_embedding_migrations_guard()")
    op.execute(
        "DROP TRIGGER IF EXISTS trg_generation_bindings_guard ON collection_generation_spaces"
    )
    op.execute("DROP FUNCTION IF EXISTS ragforge_generation_bindings_guard()")
    op.execute("DROP TRIGGER IF EXISTS trg_embedding_spaces_guard ON embedding_spaces")
    op.execute("DROP FUNCTION IF EXISTS ragforge_embedding_spaces_guard()")
    op.execute("DROP TRIGGER IF EXISTS trg_collections_serving_epoch ON collections")
    op.execute("DROP FUNCTION IF EXISTS ragforge_collections_serving_epoch()")
    op.drop_constraint("ck_collections_serving_epoch_non_negative", "collections", type_="check")
    op.drop_column("collections", "serving_epoch")
