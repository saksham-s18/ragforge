"""Usage statistics in PostgreSQL.

Every process adds to the same rows, so there is one row per tenant, hour and combination of
operation, outcome, key and model, however many requests there were. Old hours are merged into
days and old days are deleted; the table is bounded by configuration, not by traffic.
"""

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragforge.adapters.postgres.exceptions import translate_postgres_error
from ragforge.domain.usage import (
    LATENCY_BUCKETS,
    REQUESTS,
    TenantPipelineStatus,
    UsageCounters,
    UsageKey,
    UsageReportRow,
)
from ragforge.ports.usage import GROUPINGS, BaseUsageStore

_DIMENSIONS = ("operation", "outcome", "key_id", "scope", "provider", "model")
_SUMS = (
    "count",
    "latency_seconds",
    "items",
    "input_tokens",
    "output_tokens",
    "cost_nano_usd",
    "unpriced",
)
_KEY = "tenant_id, granularity, bucket_start, " + ", ".join(_DIMENSIONS)
_COLUMNS = f"{_KEY}, {', '.join(_SUMS)}, latency_max_seconds, latency_buckets"
_SLOTS = range(1, LATENCY_BUCKETS + 1)  # PostgreSQL arrays start at 1

_ADD_TO_ROW = f"""
    ON CONFLICT ({_KEY}) DO UPDATE SET
      {", ".join(f"{c} = u.{c} + EXCLUDED.{c}" for c in _SUMS)},
      latency_max_seconds = greatest(u.latency_max_seconds, EXCLUDED.latency_max_seconds),
      latency_buckets = ARRAY[{
    ", ".join(f"u.latency_buckets[{i}] + EXCLUDED.latency_buckets[{i}]" for i in _SLOTS)
}]
"""
_SUM_OF_ROWS = (
    ", ".join(f"sum({c})" for c in _SUMS)
    + ", max(latency_max_seconds), ARRAY["
    + ", ".join(f"sum(latency_buckets[{i}])::bigint" for i in _SLOTS)
    + "]"
)

_ADD_SQL = text(
    f"""
    INSERT INTO usage_rollups AS u ({_COLUMNS})
    VALUES (:tenant_id, 'hour', :bucket_start, {", ".join(f":{d}" for d in _DIMENSIONS)},
            {", ".join(f":{c}" for c in _SUMS)}, :latency_max_seconds,
            CAST(:latency_buckets AS bigint[]))
    {_ADD_TO_ROW}
    """
)

# One statement: an hour is either still a row of its own or part of its day.
_MERGE_SQL = text(
    f"""
    WITH old AS (
      DELETE FROM usage_rollups
       WHERE granularity = 'hour' AND bucket_start < :before RETURNING *
    ), merged AS (
      INSERT INTO usage_rollups AS u ({_COLUMNS})
      SELECT tenant_id, 'day', date_trunc('day', bucket_start, 'UTC'),
             {", ".join(_DIMENSIONS)}, {_SUM_OF_ROWS}
        FROM old GROUP BY tenant_id, date_trunc('day', bucket_start, 'UTC'),
             {", ".join(_DIMENSIONS)}
      {_ADD_TO_ROW}
      RETURNING 1
    )
    SELECT (SELECT count(*) FROM old), (SELECT count(*) FROM merged)
    """
)
_LOCK_SQL = text("SELECT pg_try_advisory_xact_lock(hashtext('ragforge:usage-retention'))")

_PIPELINE_SQL = text(
    """
    SELECT
      (SELECT count(*) FROM collections WHERE tenant_id = :tenant),
      d.documents, d.searchable, d.chunks, d.last_indexed,
      j.pending, j.running, j.oldest,
      (SELECT count(*) FROM indexing_jobs WHERE tenant_id = :tenant AND status = 'failed'),
      (SELECT count(*) FROM outbox_events
        WHERE tenant_id = :tenant AND status = 'dead_letter'),
      f.documents, f.chunks
    FROM
      (SELECT count(*) AS documents, count(d.current_version_id) AS searchable,
              coalesce(sum(v.chunk_count), 0) AS chunks, max(v.activated_at) AS last_indexed
         FROM documents d
         LEFT JOIN document_versions v
           ON v.tenant_id = d.tenant_id AND v.id = d.current_version_id
        WHERE d.tenant_id = :tenant AND d.deleted_at IS NULL) d,
      (SELECT count(*) FILTER (WHERE status = 'pending') AS pending,
              count(*) FILTER (WHERE status = 'running') AS running,
              coalesce(extract(epoch FROM now() - min(created_at)), 0) AS oldest
         FROM indexing_jobs
        WHERE tenant_id = :tenant AND status IN ('pending', 'running')) j,
      (SELECT count(*) AS documents,
              coalesce(sum((stats ->> 'chunks_upserted')::bigint), 0) AS chunks
         FROM indexing_jobs
        WHERE tenant_id = :tenant AND status IN ('completed', 'cancelled')
          AND completed_at > now() - interval '24 hours' AND stats ? 'chunks_upserted') f
    """
)


class PostgresUsageStore(BaseUsageStore):
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def add(self, counters: Mapping[UsageKey, UsageCounters]) -> None:
        if not counters:
            return
        rows = [
            {
                "tenant_id": key.tenant_id,
                "bucket_start": key.bucket_start,
                **{name: getattr(key, name) for name in _DIMENSIONS},
                **{name: getattr(value, name) for name in _SUMS},
                "latency_max_seconds": value.latency_max_seconds,
                "latency_buckets": value.latency_buckets,
            }
            # All processes lock the rows in the same order, so they cannot deadlock.
            for key, value in sorted(counters.items(), key=lambda pair: pair[0])
        ]
        try:
            async with self._session_factory() as session:
                await session.execute(_ADD_SQL, rows)
                await session.commit()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="usage.add") from exc

    async def report(
        self,
        tenant_id: UUID,
        start: datetime,
        end: datetime,
        *,
        group_by: Sequence[str] = ("operation",),
        interval: str | None = None,
        operation: str | None = None,
        limit: int = 1000,
    ) -> list[UsageReportRow]:
        unknown = set(group_by) - set(GROUPINGS)
        if unknown or interval not in (None, "hour", "day"):
            raise ValueError(f"Unknown grouping: {', '.join(sorted(unknown)) or interval}")
        # Only names from the fixed list above reach the statement.
        dimensions = [name for name in GROUPINGS if name in group_by]
        groups = list(dimensions)
        if interval is not None:
            groups.insert(0, f"date_trunc('{interval}', bucket_start, 'UTC')")
        columns = ", ".join([*groups, _SUM_OF_ROWS])
        grouping = f"GROUP BY {', '.join(groups)} ORDER BY {', '.join(groups)}" if groups else ""
        statement = text(
            f"SELECT {columns} FROM usage_rollups WHERE tenant_id = :tenant "
            "AND granularity IN ('hour', 'day') "
            "AND bucket_start >= :start AND bucket_start < :end "
            + ("AND operation = :operation " if operation is not None else "")
            + f"{grouping} LIMIT :limit"
        )
        parameters: dict[str, Any] = {
            "tenant": tenant_id, "start": start, "end": end, "limit": limit,
        }  # fmt: skip
        if operation is not None:
            parameters["operation"] = operation
        try:
            async with self._session_factory() as session:
                rows = (await session.execute(statement, parameters)).all()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="usage.report") from exc
        result: list[UsageReportRow] = []
        for row in rows:
            values = list(row)
            bucket = values.pop(0) if interval is not None else None
            names = {name: values.pop(0) for name in dimensions}
            if values[0] is None:
                continue  # a total over nothing
            sums = dict(zip(_SUMS, values, strict=False))
            result.append(
                UsageReportRow(
                    counters=UsageCounters(
                        latency_seconds=float(sums.pop("latency_seconds")),
                        latency_max_seconds=float(values[len(_SUMS)]),
                        latency_buckets=[int(n) for n in values[len(_SUMS) + 1]],
                        **{name: int(value) for name, value in sums.items()},
                    ),
                    bucket=bucket,
                    **names,
                )
            )
        return result

    async def cost_since(self, start: datetime, tenant_id: UUID | None) -> int:
        statement = text(
            "SELECT coalesce(sum(cost_nano_usd), 0) FROM usage_rollups "
            "WHERE granularity = 'hour' AND bucket_start >= :start"
            + ("" if tenant_id is None else " AND tenant_id = :tenant")
        )
        parameters: dict[str, Any] = {"start": start}
        if tenant_id is not None:
            parameters["tenant"] = tenant_id
        try:
            async with self._session_factory() as session:
                return int((await session.execute(statement, parameters)).scalar_one())
        except Exception as exc:
            raise translate_postgres_error(exc, operation="usage.cost_since") from exc

    async def top_tenants(
        self, start: datetime, end: datetime, *, limit: int
    ) -> list[dict[str, Any]]:
        """Tenants with the most requests and highest cost, for operators only."""
        statement = text(
            """
            SELECT tenant_id, coalesce(sum(count) FILTER (WHERE operation = ANY (:requests)), 0),
                   sum(input_tokens), sum(output_tokens), sum(cost_nano_usd), sum(unpriced)
              FROM usage_rollups WHERE bucket_start >= :start AND bucket_start < :end
             GROUP BY tenant_id ORDER BY 5 DESC, 2 DESC, 1 LIMIT :limit
            """
        )
        parameters = {"requests": list(REQUESTS), "start": start, "end": end, "limit": limit}
        try:
            async with self._session_factory() as session:
                rows = (await session.execute(statement, parameters)).all()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="usage.top_tenants") from exc
        return [
            {
                "tenant_id": str(row[0]),
                "requests": int(row[1]),
                "input_tokens": int(row[2]),
                "output_tokens": int(row[3]),
                "estimated_cost_usd": round(int(row[4]) / 1e9, 6),
                "calls_without_price": int(row[5]),
            }
            for row in rows
        ]

    async def compact(self, hourly_before: datetime, daily_before: datetime) -> tuple[int, int]:
        # Whole days only: a day is never split between its row and rows of its hours.
        def midnight(moment: datetime) -> datetime:
            return moment.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)

        try:
            async with self._session_factory() as session:
                if not (await session.execute(_LOCK_SQL)).scalar_one():
                    return 0, 0
                merged = (
                    await session.execute(_MERGE_SQL, {"before": midnight(hourly_before)})
                ).one()[0]
                deleted: Any = await session.execute(
                    text(
                        "DELETE FROM usage_rollups WHERE granularity = 'day' "
                        "AND bucket_start < :before"
                    ),
                    {"before": midnight(daily_before)},
                )
                await session.commit()
                return int(merged), int(deleted.rowcount)
        except Exception as exc:
            raise translate_postgres_error(exc, operation="usage.compact") from exc

    async def pipeline(self, tenant_id: UUID) -> TenantPipelineStatus:
        try:
            async with self._session_factory() as session:
                row = (await session.execute(_PIPELINE_SQL, {"tenant": tenant_id})).one()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="usage.pipeline") from exc
        return TenantPipelineStatus(
            collections=int(row[0]),
            documents=int(row[1]),
            documents_searchable=int(row[2]),
            chunks=int(row[3]),
            last_indexed_at=row[4],
            jobs_pending=int(row[5]),
            jobs_running=int(row[6]),
            oldest_unfinished_seconds=max(0.0, float(row[7])),
            jobs_failed=int(row[8]),
            dead_letters=int(row[9]),
            documents_indexed_24h=int(row[10]),
            chunks_indexed_24h=int(row[11]),
        )


__all__ = ["PostgresUsageStore"]
