"""M2.5: aggregated usage statistics and the ``usage:read`` scope.

* ``usage_rollups``: one row per tenant, hour (later day), operation, outcome, API key and
  model. Without a foreign key to ``tenants``: static API keys may name a tenant that has no
  row, and statistics must never be the reason why something fails.
* The check on the scopes of API credentials also accepts ``usage:read``.

The previous application version ignores the table and never writes the new scope, so it keeps
working after the upgrade.

The downgrade drops the statistics and takes ``usage:read`` from the credentials. A credential
that has no other scope is revoked: a key without a scope is not allowed, and giving it another
one would extend its rights.

Revision ID: 20261225_0009
Revises: 20261223_0008
Create Date: 2026-12-25
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20261225_0009"
down_revision: str | Sequence[str] | None = "20261223_0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_BUCKETS = 15
# The naming convention put its prefix before the name given in revision 20261214_0003.
_SCOPE_CHECK = "ck_api_credentials_ck_api_credentials_scopes_valid"
_OLD_SCOPES = "'delete', 'ingest', 'jobs:read', 'jobs:replay', 'query'"
_NEW_SCOPES = f"{_OLD_SCOPES}, 'usage:read'"


def _replace_scope_check(scopes: str) -> None:
    op.execute(f"ALTER TABLE api_credentials DROP CONSTRAINT {_SCOPE_CHECK}")
    op.execute(
        f"ALTER TABLE api_credentials ADD CONSTRAINT {_SCOPE_CHECK} CHECK "
        f"(cardinality(scopes) >= 1 AND scopes <@ ARRAY[{scopes}]::text[])"
    )


def _counter(name: str) -> sa.Column[int]:
    return sa.Column(name, sa.BigInteger(), server_default=sa.text("0"), nullable=False)


def _name(name: str) -> sa.Column[str]:
    return sa.Column(name, sa.Text(), server_default=sa.text("''"), nullable=False)


def upgrade() -> None:
    op.create_table(
        "usage_rollups",
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("granularity", sa.Text(), nullable=False),
        sa.Column("bucket_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("operation", sa.Text(), nullable=False),
        _name("outcome"),
        _name("key_id"),
        _name("scope"),
        _name("provider"),
        _name("model"),
        _counter("count"),
        sa.Column(
            "latency_seconds", sa.Double(), server_default=sa.text("0"), nullable=False
        ),
        sa.Column(
            "latency_max_seconds", sa.Double(), server_default=sa.text("0"), nullable=False
        ),
        sa.Column("latency_buckets", postgresql.ARRAY(sa.BigInteger()), nullable=False),
        _counter("items"),
        _counter("input_tokens"),
        _counter("output_tokens"),
        _counter("cost_nano_usd"),
        _counter("unpriced"),
        sa.PrimaryKeyConstraint(
            "tenant_id", "granularity", "bucket_start", "operation", "outcome", "key_id",
            "scope", "provider", "model",
            name="pk_usage_rollups",
        ),
        sa.CheckConstraint(
            "granularity IN ('hour', 'day')", name=op.f("ck_usage_rollups_granularity_valid")
        ),
        sa.CheckConstraint(
            f"cardinality(latency_buckets) = {_BUCKETS}",
            name=op.f("ck_usage_rollups_latency_buckets_length"),
        ),
    )  # fmt: skip
    # Retention looks for old rows of all tenants.
    op.create_index("idx_usage_rollups_age", "usage_rollups", ["granularity", "bucket_start"])
    # The runtime role of deploy/postgres/roles.sql may not delete rows, but it applies the
    # retention of this table. Without the right the table would grow for ever.
    op.execute(
        "DO $$ BEGIN IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'ragforge_app') THEN "
        "GRANT DELETE ON usage_rollups TO ragforge_app; END IF; END $$"
    )
    _replace_scope_check(_NEW_SCOPES)


def downgrade() -> None:
    op.execute(
        "UPDATE api_credentials SET scopes = ARRAY['jobs:read']::text[], "
        "revoked_reason = CASE WHEN status = 'revoked' THEN revoked_reason "
        "ELSE 'scope usage:read removed by a schema downgrade' END, "
        "revoked_at = coalesce(revoked_at, now()), status = 'revoked' "
        "WHERE scopes = ARRAY['usage:read']::text[]"
    )
    op.execute(
        "UPDATE api_credentials SET scopes = array_remove(scopes, 'usage:read') "
        "WHERE 'usage:read' = ANY (scopes)"
    )
    _replace_scope_check(_OLD_SCOPES)
    op.drop_index("idx_usage_rollups_age", table_name="usage_rollups")
    op.drop_table("usage_rollups")
