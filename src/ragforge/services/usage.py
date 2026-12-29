"""Collects usage in memory and writes it to the store in intervals.

A row per request would make the statistics grow with traffic and add a database write to
every answer. Instead each process counts by tenant, hour, operation and API key, and adds
its counts to shared rows every few seconds. A process that is killed loses the counts since
its last write; a database outage delays them. That is right for analytics and capacity
planning, not for invoices.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime, timedelta
from threading import Lock

from ragforge.core.config import Settings
from ragforge.core.context import current_context
from ragforge.core.metrics import OperationEvent, PipelineMetrics
from ragforge.domain.exceptions import RAGForgeError
from ragforge.domain.usage import UsageCounters, UsageKey
from ragforge.ports.usage import BaseUsageStore

logger = logging.getLogger(__name__)

# Distinct rows held in memory, reached only when the database is away for hours.
MAX_PENDING_ROWS = 20_000


def _hour(moment: datetime) -> datetime:
    return moment.astimezone(UTC).replace(minute=0, second=0, microsecond=0)


class UsageRecorder:
    """Aggregates the operations that ``metrics`` observes for authenticated tenants."""

    def __init__(
        self,
        store: BaseUsageStore,
        metrics: PipelineMetrics,
        *,
        hourly_retention: timedelta = timedelta(days=30),
        daily_retention: timedelta = timedelta(days=400),
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        max_pending: int = MAX_PENDING_ROWS,
    ) -> None:
        self._store = store
        self._metrics = metrics
        self._hourly_retention = hourly_retention
        self._daily_retention = daily_retention
        self._clock = clock
        self._max_pending = max_pending
        self._pending: dict[UsageKey, UsageCounters] = {}
        self._lock = Lock()
        self._flushing = asyncio.Lock()
        self._compacted: datetime | None = None
        self._task: asyncio.Task[None] | None = None
        # Told after every periodic write, whether it succeeded or not.
        self.after_flush: Callable[[], Awaitable[None]] | None = None
        metrics.set_usage_listener(self.observe)

    @classmethod
    def from_settings(
        cls, settings: Settings, store: BaseUsageStore, metrics: PipelineMetrics
    ) -> "UsageRecorder":
        return cls(
            store,
            metrics,
            hourly_retention=timedelta(days=settings.usage_hourly_retention_days),
            daily_retention=timedelta(days=settings.usage_daily_retention_days),
        )

    @property
    def pending_rows(self) -> int:
        with self._lock:
            return len(self._pending)

    def observe(self, event: OperationEvent) -> None:
        """Count one operation of the current tenant; without a tenant it is not counted."""
        context = current_context()
        if context is None or context.tenant_id is None:
            return
        key = UsageKey(
            tenant_id=context.tenant_id,
            bucket_start=_hour(self._clock()),
            operation=event.operation,
            outcome=event.outcome,
            key_id=context.key_id,
            scope=context.scope,
            provider=event.provider,
            model=event.model,
        )
        with self._lock:
            counters = self._pending.get(key)
            if counters is None:
                if len(self._pending) >= self._max_pending:
                    self._metrics.inc_usage_dropped()
                    return
                counters = self._pending[key] = UsageCounters()
            counters.observe(
                event.seconds,
                items=event.items,
                input_tokens=event.input_tokens,
                output_tokens=event.output_tokens,
                cost_nano_usd=event.cost_nano_usd,
            )

    def _merge(self, counters: Mapping[UsageKey, UsageCounters]) -> None:
        with self._lock:
            for key, value in counters.items():
                known = self._pending.get(key)
                if known is not None:
                    known.add(value)
                elif len(self._pending) < self._max_pending:
                    self._pending[key] = value
                else:
                    self._metrics.inc_usage_dropped(value.count)

    async def flush(self) -> int:
        """Write what was counted; on failure it is kept for the next time."""
        return await self._flush() or 0

    async def write(self) -> bool:
        """Whether everything counted until now is in the store."""
        return await self._flush() is not None

    async def _flush(self) -> int | None:
        """Rows written, or None if the store is unavailable."""
        async with self._flushing:
            with self._lock:
                batch, self._pending = self._pending, {}
            if not batch:
                return 0
            try:
                await self._store.add(batch)
            except BaseException as exc:
                self._merge(batch)
                self._metrics.inc_usage_flush_failures()
                if not isinstance(exc, (RAGForgeError, OSError, TimeoutError)):
                    raise
                logger.warning(
                    "Usage statistics could not be written (%s); %d row(s) kept in memory",
                    type(exc).__name__,
                    self.pending_rows,
                )
                return None
            return len(batch)

    async def compact_if_due(self) -> None:
        """Apply the retention once per hour and process."""
        now = self._clock()
        if self._compacted is not None and now - self._compacted < timedelta(hours=1):
            return
        self._compacted = now
        try:
            merged, deleted = await self._store.compact(
                now - self._hourly_retention, now - self._daily_retention
            )
        except (RAGForgeError, OSError, TimeoutError) as exc:
            logger.warning("Usage retention failed (%s); retrying later", type(exc).__name__)
            return
        if merged or deleted:
            logger.info("Usage retention merged=%d deleted=%d", merged, deleted)

    async def run(self, interval_seconds: float) -> None:
        """Write periodically until cancelled."""
        while True:
            await asyncio.sleep(interval_seconds)
            await self.flush()
            if self.after_flush is not None:
                await self.after_flush()
            await self.compact_if_due()

    def start(self, interval_seconds: float) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self.run(interval_seconds), name="usage-recorder")

    async def close(self) -> None:
        """Stop and write the rest."""
        if self._task is not None:
            self._task.cancel()
            await asyncio.wait([self._task])
            self._task = None
        try:
            async with asyncio.timeout(5):
                await self.flush()
        except TimeoutError:
            logger.warning("Usage statistics of the last seconds were lost at shutdown")


__all__ = ["UsageRecorder"]
