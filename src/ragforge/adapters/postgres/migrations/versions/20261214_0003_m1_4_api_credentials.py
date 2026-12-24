"""Add database-backed API credentials and their audit trail.

Additive only: no existing table, row or column is touched, so upgrade and downgrade
both preserve tenants and all document data. Authentication behaviour does not change
when this revision is applied; see the README for the static-key transition procedure.

Revision ID: 20261214_0003
Revises: 20261211_0002
Create Date: 2026-12-14
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20261214_0003"
down_revision: str | Sequence[str] | None = "20261211_0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Frozen at this revision on purpose (migrations must not import mutable app enums).
_SCOPES = "'delete', 'ingest', 'jobs:read', 'jobs:replay', 'query'"
_EVENTS = (
    "'auth_rejected_expired', 'auth_rejected_invalid_secret', 'auth_rejected_revoked', "
    "'auth_rejected_scope', 'auth_rejected_tenant_inactive', 'auth_rejected_tenant_mismatch', "
    "'created', 'revoked', 'rotated', 'rotation_completed'"
)


def upgrade() -> None:
    op.create_table(
        "api_credentials",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("key_id", sa.Text(), nullable=False),
        sa.Column("secret_hash", sa.Text(), nullable=False),
        sa.Column("hash_algorithm", sa.Text(), server_default=sa.text("'sha256'"), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("scopes", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("status", sa.Text(), server_default=sa.text("'active'"), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("created_by", sa.Text(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_reason", sa.Text(), nullable=True),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("rotated_from_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_api_credentials"),
        sa.ForeignKeyConstraint(
            ["tenant_id"],
            ["tenants.id"],
            name="fk_api_credentials_tenant_id_tenants",
            ondelete="RESTRICT",
        ),
        sa.UniqueConstraint("key_id", name="uq_api_credentials_key_id"),
        sa.UniqueConstraint("secret_hash", name="uq_api_credentials_secret_hash"),
        sa.UniqueConstraint("tenant_id", "id", name="uq_api_credentials_tenant_id"),
        sa.ForeignKeyConstraint(
            ["tenant_id", "rotated_from_id"],
            ["api_credentials.tenant_id", "api_credentials.id"],
            name="fk_api_credentials_rotated_from_same_tenant",
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint("key_id ~ '^[0-9a-f]{16}$'", name="ck_api_credentials_key_id_format"),
        sa.CheckConstraint(
            "secret_hash ~ '^[0-9a-f]{64}$'", name="ck_api_credentials_secret_hash_format"
        ),
        sa.CheckConstraint(
            "hash_algorithm IN ('sha256')", name="ck_api_credentials_hash_algorithm_valid"
        ),
        sa.CheckConstraint(
            "char_length(name) BETWEEN 1 AND 200", name="ck_api_credentials_name_length"
        ),
        sa.CheckConstraint(
            f"cardinality(scopes) >= 1 AND scopes <@ ARRAY[{_SCOPES}]::text[]",
            name="ck_api_credentials_scopes_valid",
        ),
        sa.CheckConstraint(
            "status IN ('active', 'revoked')", name="ck_api_credentials_status_valid"
        ),
        sa.CheckConstraint(
            "(status = 'revoked') = (revoked_at IS NOT NULL)",
            name="ck_api_credentials_revoked_consistency",
        ),
        sa.CheckConstraint(
            "expires_at IS NULL OR expires_at > created_at",
            name="ck_api_credentials_expiry_after_creation",
        ),
        sa.CheckConstraint(
            "rotated_from_id IS NULL OR rotated_from_id <> id",
            name="ck_api_credentials_no_self_rotation",
        ),
    )
    op.create_index(
        "uq_api_credentials_active_successor",
        "api_credentials",
        ["rotated_from_id"],
        unique=True,
        postgresql_where=sa.text("status = 'active' AND rotated_from_id IS NOT NULL"),
    )
    op.create_index("idx_api_credentials_tenant_status", "api_credentials", ["tenant_id", "status"])

    op.create_table(
        "api_credential_events",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column(
            "occurred_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("event_type", sa.Text(), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("credential_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("key_id", sa.Text(), nullable=True),
        sa.Column("actor", sa.Text(), nullable=True),
        sa.Column(
            "details",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_api_credential_events"),
        sa.CheckConstraint(
            f"event_type IN ({_EVENTS})", name="ck_api_credential_events_event_type_valid"
        ),
    )
    op.create_index(
        "idx_api_credential_events_tenant_time",
        "api_credential_events",
        ["tenant_id", "occurred_at"],
    )
    op.create_index(
        "idx_api_credential_events_credential", "api_credential_events", ["credential_id"]
    )


def downgrade() -> None:
    # Drops credentials and their audit trail only; tenants and documents are untouched.
    op.drop_index("idx_api_credential_events_credential", table_name="api_credential_events")
    op.drop_index("idx_api_credential_events_tenant_time", table_name="api_credential_events")
    op.drop_table("api_credential_events")
    op.drop_index("idx_api_credentials_tenant_status", table_name="api_credentials")
    op.drop_index("uq_api_credentials_active_successor", table_name="api_credentials")
    op.drop_table("api_credentials")
