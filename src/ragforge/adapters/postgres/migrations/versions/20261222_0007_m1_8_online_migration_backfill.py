"""M1.8: online, batched embedding-migration backfill.

Until M1.7, ``start`` staged a copy of every live document while holding the collection
``FOR UPDATE``. Ingestion into the collection was blocked for the whole time (measured at
about 28 ms per document: 27.8 s for 1,000 documents). M1.8 splits ``start`` into a short
initialization transaction and a resumable backfill of bounded batches. This revision adds
the durable backfill state:

* ``backfill_cursor``: the last document id covered by a committed batch. A crash resumes
  after it, and a batch moves it atomically with the copies it staged.
* ``backfill_staged``: number of document copies staged by the backfill (observability).
* ``backfill_completed_at``: set once every document existing at initialization has been
  covered. Documents created or changed afterwards are dual-staged by ingestion.

Guards (SQLSTATE 23514 on violation):

* a migration may become ``activated`` or ``completed`` only after its backfill
  completed. Activation fails closed even if application checks were bypassed;
* the backfill state changes only while the migration is ``running``, the staged count
  never decreases, and once completed the state is frozen;
* migrations are created with an empty backfill.

Existing rows were fully staged by the old ``start``, so the upgrade marks their backfill
completed at ``created_at``. The downgrade drops exactly these objects. A migration that is
mid-backfill at downgrade time stays safe: verification still reports every document
without a target copy as pending, so activation keeps refusing, and the pre-M1.8 ``retry``
stages the missing copies.

Revision ID: 20261222_0007
Revises: 20261221_0006
Create Date: 2026-12-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID as PG_UUID

revision: str = "20261222_0007"
down_revision: str | Sequence[str] | None = "20261221_0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "embedding_migrations"
# Exactly the names the ORM's naming convention produces for these constraints.
_STAGED_CK = "ck_embedding_migrations_backfill_staged_non_negative"
_ACTIVATED_CK = "ck_embedding_migrations_activated_after_backfill"

_BACKFILL_GUARD_FN = """
CREATE OR REPLACE FUNCTION ragforge_embedding_migrations_backfill_guard() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'INSERT' THEN
        IF NEW.backfill_cursor IS NOT NULL
           OR NEW.backfill_staged <> 0
           OR NEW.backfill_completed_at IS NOT NULL THEN
            RAISE EXCEPTION 'embedding migrations are created with an empty backfill'
                USING ERRCODE = 'check_violation';
        END IF;
        RETURN NEW;
    END IF;
    IF NEW.backfill_cursor IS DISTINCT FROM OLD.backfill_cursor
       OR NEW.backfill_staged IS DISTINCT FROM OLD.backfill_staged
       OR NEW.backfill_completed_at IS DISTINCT FROM OLD.backfill_completed_at THEN
        IF OLD.status <> 'running' OR NEW.status <> 'running' THEN
            RAISE EXCEPTION 'embedding migration backfill changes only while running'
                USING ERRCODE = 'check_violation';
        END IF;
        IF OLD.backfill_completed_at IS NOT NULL THEN
            RAISE EXCEPTION 'embedding migration backfill is complete and frozen'
                USING ERRCODE = 'check_violation';
        END IF;
        IF NEW.backfill_staged < OLD.backfill_staged THEN
            RAISE EXCEPTION 'embedding migration backfill count cannot decrease'
                USING ERRCODE = 'check_violation';
        END IF;
    END IF;
    RETURN NEW;
END;
$$;
"""


def upgrade() -> None:
    op.add_column(_TABLE, sa.Column("backfill_cursor", PG_UUID(as_uuid=True), nullable=True))
    op.add_column(
        _TABLE,
        sa.Column("backfill_staged", sa.BigInteger(), server_default=sa.text("0"), nullable=False),
    )
    op.add_column(
        _TABLE, sa.Column("backfill_completed_at", sa.DateTime(timezone=True), nullable=True)
    )
    # Pre-M1.8 migrations staged everything inside ``start``. No trigger exists yet for
    # these columns, and the M1.6 guard allows this update (identity/status unchanged).
    op.execute(f"UPDATE {_TABLE} SET backfill_completed_at = created_at")
    # op.f(): the names are final. Without it the metadata naming convention would be
    # applied a second time (as happened to revision 0005's constraint).
    op.create_check_constraint(op.f(_STAGED_CK), _TABLE, "backfill_staged >= 0")
    op.create_check_constraint(
        op.f(_ACTIVATED_CK),
        _TABLE,
        "status NOT IN ('activated', 'completed') OR backfill_completed_at IS NOT NULL",
    )
    op.execute(_BACKFILL_GUARD_FN)
    op.execute(
        f"CREATE TRIGGER trg_embedding_migrations_backfill_guard BEFORE INSERT OR UPDATE "
        f"ON {_TABLE} FOR EACH ROW EXECUTE FUNCTION ragforge_embedding_migrations_backfill_guard()"
    )


def downgrade() -> None:
    op.execute(f"DROP TRIGGER IF EXISTS trg_embedding_migrations_backfill_guard ON {_TABLE}")
    op.execute("DROP FUNCTION IF EXISTS ragforge_embedding_migrations_backfill_guard()")
    op.drop_constraint(op.f(_ACTIVATED_CK), _TABLE, type_="check")
    op.drop_constraint(op.f(_STAGED_CK), _TABLE, type_="check")
    op.drop_column(_TABLE, "backfill_completed_at")
    op.drop_column(_TABLE, "backfill_staged")
    op.drop_column(_TABLE, "backfill_cursor")
