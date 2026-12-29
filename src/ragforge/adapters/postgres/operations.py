"""Operational PostgreSQL queries: pipeline backlog, tenant usage, bounded retention.

None of these belong to a request's business transaction. Each call opens its own short
transaction, and every query is served by an index (migration 20261223_0008), so they stay
cheap when the outbox and job history hold millions of finished rows.
"""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragforge.adapters.postgres.exceptions import translate_postgres_error


@dataclass(frozen=True)
class PipelineBacklog:
    """Unfinished work across all tenants (aggregates only, no tenant identity)."""

    outbox_pending: int
    outbox_processing: int
    outbox_dead_letter: int
    # Age of the oldest event nobody has published: grows when the publisher is down.
    outbox_oldest_pending_seconds: float
    # Claims whose lease ran out: a publisher died and nobody has reclaimed them yet.
    outbox_expired_leases: int
    jobs_unfinished: int
    # Age of the oldest document accepted but not searchable: grows when any part of the
    # pipeline (publisher, Kafka, worker, Qdrant) stops, whatever the cause.
    jobs_oldest_unfinished_seconds: float
    jobs_failed: int
    migrations_open: int
    # Resources of the server: its connections (all databases) and the size of this database.
    database_connections: int = 0
    database_max_connections: int = 0
    database_size_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TenantUsage:
    documents: int
    collections: int
    pending_events: int


@dataclass(frozen=True)
class RetentionResult:
    """Rows removed (or, in a dry run, eligible for removal)."""

    superseded_chunks: int
    deleted_document_chunks: int
    outbox_events: int
    jobs: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


_BACKLOG_SQL = text(
    """
    SELECT
      (SELECT count(*) FROM outbox_events WHERE status = 'pending'),
      (SELECT count(*) FROM outbox_events WHERE status = 'processing'),
      (SELECT count(*) FROM outbox_events WHERE status = 'dead_letter'),
      (SELECT coalesce(extract(epoch FROM now() - min(created_at)), 0)
         FROM outbox_events WHERE status = 'pending'),
      (SELECT count(*) FROM outbox_events
        WHERE status = 'processing' AND locked_until < now()),
      (SELECT count(*) FROM indexing_jobs WHERE status IN ('pending', 'running')),
      (SELECT coalesce(extract(epoch FROM now() - min(created_at)), 0)
         FROM indexing_jobs WHERE status IN ('pending', 'running')),
      (SELECT count(*) FROM indexing_jobs WHERE status = 'failed'),
      (SELECT count(*) FROM embedding_migrations WHERE status IN ('running', 'activated')),
      (SELECT coalesce(sum(numbackends), 0) FROM pg_stat_database),
      current_setting('max_connections')::int,
      pg_database_size(current_database())
    """
)

_USAGE_SQL = text(
    """
    SELECT
      (SELECT count(*) FROM documents WHERE tenant_id = :tenant AND deleted_at IS NULL),
      (SELECT count(*) FROM collections WHERE tenant_id = :tenant),
      (SELECT count(*) FROM outbox_events
        WHERE tenant_id = :tenant AND status IN ('pending', 'processing'))
    """
)

# Collections with an open embedding migration are never touched: verification, retry and
# rollback read version, job and outbox history of both generations.
_NO_OPEN_MIGRATION = """
  NOT EXISTS (
    SELECT 1 FROM embedding_migrations m
     WHERE m.tenant_id = t.tenant_id AND m.collection_id = t.collection_id
       AND m.status IN ('running', 'activated'))
"""

# What each retention step may remove. Version rows and document tombstones always stay:
# the next document generation is derived from them, and reusing a generation would let a
# late event or stale vector be mistaken for current content.
_RETENTION_TARGETS: dict[str, str] = {
    "superseded_chunks": f"""
        FROM chunks t
        JOIN document_versions v ON v.tenant_id = t.tenant_id AND v.id = t.version_id
       WHERE v.status IN ('superseded', 'failed') AND v.created_at < :cutoff
         AND {_NO_OPEN_MIGRATION}
    """,
    "deleted_document_chunks": f"""
        FROM chunks t
        JOIN documents d ON d.tenant_id = t.tenant_id AND d.id = t.document_id
       WHERE d.deleted_at < :cutoff AND {_NO_OPEN_MIGRATION}
    """,
    # Dead letters are never removed: they are unresolved work an operator must replay.
    "outbox_events": f"""
        FROM outbox_events t
       WHERE t.status = 'completed' AND t.processed_at < :cutoff AND {_NO_OPEN_MIGRATION}
    """,
    "jobs": f"""
        FROM indexing_jobs t
       WHERE t.status IN ('completed', 'cancelled') AND t.completed_at < :cutoff
         AND {_NO_OPEN_MIGRATION}
    """,
}
_RETENTION_KEYS = {
    "superseded_chunks": ("chunks", "id"),
    "deleted_document_chunks": ("chunks", "id"),
    "outbox_events": ("outbox_events", "sequence_id"),
    "jobs": ("indexing_jobs", "id"),
}


class PostgresOperations:
    """Backlog, usage and retention queries over a session factory."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def pipeline_backlog(self) -> PipelineBacklog:
        try:
            async with self._session_factory() as session:
                row = (await session.execute(_BACKLOG_SQL)).one()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="operations.backlog") from exc
        return PipelineBacklog(
            outbox_pending=int(row[0]),
            outbox_processing=int(row[1]),
            outbox_dead_letter=int(row[2]),
            outbox_oldest_pending_seconds=max(0.0, float(row[3])),
            outbox_expired_leases=int(row[4]),
            jobs_unfinished=int(row[5]),
            jobs_oldest_unfinished_seconds=max(0.0, float(row[6])),
            jobs_failed=int(row[7]),
            migrations_open=int(row[8]),
            database_connections=int(row[9]),
            database_max_connections=int(row[10]),
            database_size_bytes=int(row[11]),
        )

    async def tenant_usage(self, tenant_id: UUID) -> TenantUsage:
        try:
            async with self._session_factory() as session:
                row = (await session.execute(_USAGE_SQL, {"tenant": tenant_id})).one()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="operations.tenant_usage") from exc
        return TenantUsage(
            documents=int(row[0]), collections=int(row[1]), pending_events=int(row[2])
        )

    async def live_document_exists(
        self, tenant_id: UUID, collection_id: UUID, source_path: str
    ) -> bool:
        stmt = text(
            "SELECT 1 FROM documents WHERE tenant_id = :tenant AND collection_id = :collection "
            "AND canonical_source_path = :path AND deleted_at IS NULL"
        )
        params = {"tenant": tenant_id, "collection": collection_id, "path": source_path}
        return await self._exists(stmt, params)

    async def collection_exists(self, tenant_id: UUID, collection_id: UUID) -> bool:
        stmt = text("SELECT 1 FROM collections WHERE tenant_id = :tenant AND id = :collection")
        return await self._exists(stmt, {"tenant": tenant_id, "collection": collection_id})

    async def _exists(self, stmt: Any, params: dict[str, Any]) -> bool:
        try:
            async with self._session_factory() as session:
                return (await session.execute(stmt, params)).first() is not None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="operations.exists") from exc

    async def list_collections(self) -> list[tuple[UUID, UUID]]:
        """(tenant_id, collection_id) of every collection that should be searchable."""
        try:
            async with self._session_factory() as session:
                rows = await session.execute(
                    text(
                        "SELECT tenant_id, id FROM collections WHERE status <> 'deleting' "
                        "ORDER BY tenant_id, id"
                    )
                )
                return [(row[0], row[1]) for row in rows]
        except Exception as exc:
            raise translate_postgres_error(exc, operation="operations.list_collections") from exc

    async def requeue_unfinished(self, older_than: datetime, *, batch_size: int = 500) -> int:
        """Publish again the events of unfinished jobs that were handed over long ago.

        For the loss of the event transport's data: such an event counts as published, but
        no worker will ever receive it. Publishing one that is merely delayed is harmless,
        because workers recognize work that is already applied. Returns the event count.
        """
        stmt = text(
            """
            UPDATE outbox_events SET status = 'pending', attempts = 0, next_attempt_at = now(),
                   processed_at = NULL, last_error = 'requeued: job unfinished'
             WHERE sequence_id IN (
               SELECT o.sequence_id
                 FROM indexing_jobs j
                 JOIN outbox_events o
                   ON o.tenant_id = j.tenant_id AND o.collection_id = j.collection_id
                  AND o.payload ->> 'job_id' = j.id::text
                WHERE j.status IN ('pending', 'running')
                  AND o.status = 'completed' AND o.processed_at < :older_than
                ORDER BY o.sequence_id LIMIT :batch
                  FOR UPDATE OF o SKIP LOCKED)
            """
        )
        total = 0
        try:
            while True:
                async with self._session_factory() as session:
                    result: Any = await session.execute(
                        stmt, {"older_than": older_than, "batch": batch_size}
                    )
                    await session.commit()
                total += int(result.rowcount)
                if result.rowcount < batch_size:
                    return total
        except Exception as exc:
            raise translate_postgres_error(exc, operation="operations.requeue") from exc

    async def apply_retention(
        self,
        cutoff: datetime,
        *,
        dry_run: bool = True,
        batch_size: int = 1_000,
        on_batch: Callable[[str, int], None] | None = None,
    ) -> RetentionResult:
        """Remove history older than ``cutoff`` that nothing can read any more.

        Each batch commits on its own, so the command can be interrupted and rerun, and
        never holds locks for long.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        totals: dict[str, int] = {}
        try:
            for step, target in _RETENTION_TARGETS.items():
                table, key = _RETENTION_KEYS[step]
                if dry_run:
                    async with self._session_factory() as session:
                        count = await session.execute(
                            text(f"SELECT count(*) {target}"), {"cutoff": cutoff}
                        )
                        totals[step] = int(count.scalar_one())
                    continue
                stmt = text(
                    f"DELETE FROM {table} WHERE {key} IN "
                    f"(SELECT t.{key} {target} LIMIT :batch) RETURNING 1"
                )
                totals[step] = 0
                while True:
                    async with self._session_factory() as session:
                        result = await session.execute(
                            stmt, {"cutoff": cutoff, "batch": batch_size}
                        )
                        removed = len(result.fetchall())
                        await session.commit()
                    totals[step] += removed
                    if removed and on_batch is not None:
                        on_batch(step, totals[step])
                    if removed < batch_size:
                        break
        except Exception as exc:
            raise translate_postgres_error(exc, operation="operations.retention") from exc
        return RetentionResult(**totals)


__all__ = ["PipelineBacklog", "PostgresOperations", "RetentionResult", "TenantUsage"]
