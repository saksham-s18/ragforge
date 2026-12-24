"""Add collection_generation columns and index across versions, chunks, and outbox.

Revision ID: 20261211_0002
Revises: 20261211_0001
Create Date: 2026-12-11
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261211_0002"
down_revision: str | Sequence[str] | None = "20261211_0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "document_versions",
        sa.Column(
            "collection_generation",
            sa.BigInteger(),
            server_default=sa.text("1"),
            nullable=False,
        ),
    )
    op.create_check_constraint(
        "ck_document_versions_collection_generation_positive",
        "document_versions",
        "collection_generation >= 1",
    )

    op.add_column(
        "chunks",
        sa.Column(
            "collection_generation",
            sa.BigInteger(),
            server_default=sa.text("1"),
            nullable=False,
        ),
    )
    op.create_check_constraint(
        "ck_chunks_collection_generation_positive",
        "chunks",
        "collection_generation >= 1",
    )
    op.create_index(
        "idx_chunks_collection_gen",
        "chunks",
        ["tenant_id", "collection_id", "collection_generation"],
        unique=False,
    )

    op.add_column(
        "outbox_events",
        sa.Column(
            "collection_generation",
            sa.BigInteger(),
            server_default=sa.text("1"),
            nullable=False,
        ),
    )
    op.create_check_constraint(
        "ck_outbox_events_collection_generation_positive",
        "outbox_events",
        "collection_generation >= 1",
    )


def downgrade() -> None:
    op.drop_constraint(
        "ck_outbox_events_collection_generation_positive",
        "outbox_events",
        type_="check",
    )
    op.drop_column("outbox_events", "collection_generation")

    op.drop_index("idx_chunks_collection_gen", table_name="chunks")
    op.drop_constraint("ck_chunks_collection_generation_positive", "chunks", type_="check")
    op.drop_column("chunks", "collection_generation")

    op.drop_constraint(
        "ck_document_versions_collection_generation_positive",
        "document_versions",
        type_="check",
    )
    op.drop_column("document_versions", "collection_generation")
