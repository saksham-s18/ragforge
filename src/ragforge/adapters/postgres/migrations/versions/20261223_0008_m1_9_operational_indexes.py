"""M1.9/M2.0: partial indexes for fair claiming, tenant quotas, backlog gauges, retention.

* ``idx_outbox_events_tenant_open``: unpublished events per tenant. The fair claim reads
  the head of each tenant's queue from it instead of ranking every claimable row, and the
  per-tenant backlog quota counts from it.
* ``idx_outbox_events_dead_letter`` / ``idx_outbox_events_completed_at`` /
  ``idx_indexing_jobs_failed`` / ``idx_indexing_jobs_finished_at``: dead-letter and failure
  gauges, and retention, without scanning finished history.

Indexes only: no table, column or row changes, so the previous application version keeps
working before, during and after both directions. They are built ``CONCURRENTLY`` so that
ingestion is not blocked while a large table is indexed. A concurrent build cannot run in a
transaction; an interrupted one leaves an INVALID index behind, therefore each index is
dropped first and rerunning the upgrade repairs it.

Revision ID: 20261223_0008
Revises: 20261222_0007
Create Date: 2026-12-23
"""

from collections.abc import Sequence

from alembic import op

revision: str = "20261223_0008"
down_revision: str | Sequence[str] | None = "20261222_0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_INDEXES: dict[str, str] = {
    "idx_outbox_events_tenant_open": (
        "outbox_events (tenant_id, sequence_id) WHERE status IN ('pending', 'processing')"
    ),
    "idx_outbox_events_dead_letter": (
        "outbox_events (tenant_id, sequence_id) WHERE status = 'dead_letter'"
    ),
    "idx_outbox_events_completed_at": "outbox_events (processed_at) WHERE status = 'completed'",
    "idx_indexing_jobs_failed": "indexing_jobs (created_at) WHERE status = 'failed'",
    "idx_indexing_jobs_finished_at": (
        "indexing_jobs (completed_at) WHERE status IN ('completed', 'cancelled')"
    ),
}


def upgrade() -> None:
    with op.get_context().autocommit_block():
        for name, definition in _INDEXES.items():
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}")
            op.execute(f"CREATE INDEX CONCURRENTLY {name} ON {definition}")


def downgrade() -> None:
    with op.get_context().autocommit_block():
        for name in reversed(_INDEXES):
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}")
