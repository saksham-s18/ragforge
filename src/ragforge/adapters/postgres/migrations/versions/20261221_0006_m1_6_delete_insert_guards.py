"""M1.6 audit: close the DELETE/INSERT paths around the 0005 integrity guards.

Revision 0005 guards UPDATE only, which left three bypasses (found by the M1.6 audit):

* ``collection_generation_spaces``: DELETE + INSERT re-binds a generation, even the
  serving one, to another embedding space (and so another dimension and index).
* ``embedding_migrations``: deleting an open migration leaves its collection
  ``migrating`` with a marker naming a migration that no longer exists. Deleting closed
  ones loses the history that keeps target generation numbers (whose bindings are
  immutable) from being reused for a different space.
* ``embedding_migrations``: a row inserted directly in a later lifecycle state skips the
  lifecycle entirely.

Rows of both tables may now be deleted only by their collection's ON DELETE CASCADE
(the trigger checks that the parent collection is already gone), and migrations must be
created ``running`` with no lifecycle timestamps. Violations raise SQLSTATE 23514.

A new revision rather than an amendment of 0005: databases already at 0005 would never
re-run it. Downgrade drops exactly these objects.

Revision ID: 20261221_0006
Revises: 20261221_0005
Create Date: 2026-12-21
"""

from collections.abc import Sequence

from alembic import op

revision: str = "20261221_0006"
down_revision: str | Sequence[str] | None = "20261221_0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_CHILD_DELETE_GUARD_FN = """
CREATE OR REPLACE FUNCTION ragforge_collection_child_delete_guard() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    -- During ON DELETE CASCADE the parent row is already deleted (and invisible here).
    IF EXISTS (
        SELECT 1 FROM collections c
        WHERE c.tenant_id = OLD.tenant_id AND c.id = OLD.collection_id
    ) THEN
        RAISE EXCEPTION '% rows are removed only together with their collection',
            TG_TABLE_NAME
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN OLD;
END;
$$;
"""

_MIGRATION_INSERT_GUARD_FN = """
CREATE OR REPLACE FUNCTION ragforge_embedding_migrations_insert_guard() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.status IS DISTINCT FROM 'running'
       OR NEW.activated_at IS NOT NULL
       OR NEW.rolled_back_at IS NOT NULL
       OR NEW.finished_at IS NOT NULL
       OR NEW.cleanup_completed_at IS NOT NULL THEN
        RAISE EXCEPTION 'embedding migrations are created running'
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END;
$$;
"""


def upgrade() -> None:
    op.execute(_CHILD_DELETE_GUARD_FN)
    op.execute(
        "CREATE TRIGGER trg_generation_bindings_delete_guard BEFORE DELETE "
        "ON collection_generation_spaces "
        "FOR EACH ROW EXECUTE FUNCTION ragforge_collection_child_delete_guard()"
    )
    op.execute(
        "CREATE TRIGGER trg_embedding_migrations_delete_guard BEFORE DELETE "
        "ON embedding_migrations "
        "FOR EACH ROW EXECUTE FUNCTION ragforge_collection_child_delete_guard()"
    )
    op.execute(_MIGRATION_INSERT_GUARD_FN)
    op.execute(
        "CREATE TRIGGER trg_embedding_migrations_insert_guard BEFORE INSERT "
        "ON embedding_migrations "
        "FOR EACH ROW EXECUTE FUNCTION ragforge_embedding_migrations_insert_guard()"
    )


def downgrade() -> None:
    op.execute(
        "DROP TRIGGER IF EXISTS trg_embedding_migrations_insert_guard ON embedding_migrations"
    )
    op.execute("DROP FUNCTION IF EXISTS ragforge_embedding_migrations_insert_guard()")
    op.execute(
        "DROP TRIGGER IF EXISTS trg_embedding_migrations_delete_guard ON embedding_migrations"
    )
    op.execute(
        "DROP TRIGGER IF EXISTS trg_generation_bindings_delete_guard "
        "ON collection_generation_spaces"
    )
    op.execute("DROP FUNCTION IF EXISTS ragforge_collection_child_delete_guard()")
