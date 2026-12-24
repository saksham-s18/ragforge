import asyncio
import logging
import random
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from ragforge.adapters.postgres.unit_of_work import PostgresUnitOfWork
from ragforge.core.heartbeat import HeartbeatFile
from ragforge.core.metrics import MetricsSnapshotLogger, PipelineMetrics
from ragforge.domain.exceptions import EventTransportUnavailableError
from ragforge.domain.models import OutboxEventRecord
from ragforge.ports.messaging import BaseBacklogProbe, BaseEventPublisher

logger = logging.getLogger(__name__)


def compute_backoff_seconds(
    attempt: int,
    *,
    base_seconds: float = 1.0,
    max_seconds: float = 60.0,
    jitter_ratio: float = 0.25,
) -> float:
    """Compute bounded exponential backoff with random jitter for retry scheduling."""
    exp_delay = min(max_seconds, base_seconds * (2 ** max(0, attempt - 1)))
    jitter_span = exp_delay * max(0.0, jitter_ratio)
    jitter = random.uniform(-jitter_span, jitter_span)
    return float(max(0.05, min(max_seconds, exp_delay + jitter)))


class OutboxPublisher:
    """Asynchronously claims PostgreSQL outbox events and publishes them to Kafka.

    Scheduling (M1.8):

    * ``fair_scheduling`` claims tenants round-robin instead of in global FIFO order, so a
      tenant with a large backlog cannot fill every batch (per-tenant order is kept).
    * ``max_inflight_events`` with a ``backlog_probe`` is admission control: events are
      only handed to the transport while fewer than that many published events are still
      unprocessed by the indexing workers. The rest of the backlog waits in PostgreSQL,
      where the fair claim can still reorder it; without the cap a burst is published at
      once and then drained in the broker's FIFO order, which no claim policy can change.
      An unknown backlog (probe failure) admits the batch: liveness over strictness.

    Transport outages: an ``EventTransportUnavailableError`` aborts the cycle, hands the
    unpublished part of the batch back to pending without spending attempts, and the run
    loop backs off (capped at ``outage_backoff_max_seconds``). Only failures attributable to the
    event itself spend attempts and can dead-letter it, so a broker outage of any length
    loses nothing and dead-letters nothing.
    """

    def __init__(
        self,
        uow_factory: Callable[[], PostgresUnitOfWork],
        publisher: BaseEventPublisher,
        *,
        topic: str = "ragforge.indexing.events.v1",
        dlq_topic: str = "ragforge.indexing.dlq.v1",
        worker_id: str | None = None,
        batch_size: int = 32,
        lease_seconds: float = 30.0,
        poll_interval_seconds: float = 0.5,
        retry_base_seconds: float = 1.0,
        retry_max_seconds: float = 60.0,
        metrics: PipelineMetrics | None = None,
        metrics_log_interval_seconds: float = 0.0,
        fair_scheduling: bool = True,
        max_inflight_events: int = 0,
        backlog_probe: BaseBacklogProbe | None = None,
        backlog_probe_interval_seconds: float = 0.5,
        outage_backoff_max_seconds: float = 10.0,
        clock: Callable[[], float] | None = None,
        heartbeat: HeartbeatFile | None = None,
    ) -> None:
        self._uow_factory = uow_factory
        self._publisher = publisher
        self._topic = topic
        self._dlq_topic = dlq_topic
        self._worker_id = worker_id or f"outbox-{uuid4().hex[:10]}"
        self._batch_size = batch_size
        self._lease_seconds = lease_seconds
        self._poll_interval_seconds = poll_interval_seconds
        self._retry_base_seconds = retry_base_seconds
        self._retry_max_seconds = retry_max_seconds
        self._metrics = metrics or PipelineMetrics()
        self._heartbeat = heartbeat or HeartbeatFile(None)
        self._metrics_logger = MetricsSnapshotLogger(
            self._metrics, role="outbox_publisher", interval_seconds=metrics_log_interval_seconds
        )
        self._fair_scheduling = fair_scheduling
        self._max_inflight_events = max(0, int(max_inflight_events))
        self._backlog_probe = backlog_probe if self._max_inflight_events > 0 else None
        self._probe_interval = max(0.0, float(backlog_probe_interval_seconds))
        # Probing a broker that is down is cheap, and every second of backoff after it
        # returns is added latency for the whole backlog: cap outage backoff lower.
        self._outage_backoff_max = max(0.05, float(outage_backoff_max_seconds))
        self._clock = clock or time.monotonic
        # Last measured backlog, when, and events handed to the transport since then.
        self._probed_backlog: int | None = None
        self._probed_at = float("-inf")
        self._published_since_probe = 0
        self._started = False

    @property
    def worker_id(self) -> str:
        return self._worker_id

    async def _admitted_batch_size(self) -> int:
        """Batch size allowed by admission control (0 = the backlog is at its cap)."""
        if self._backlog_probe is None:
            return self._batch_size
        now = self._clock()
        if now - self._probed_at < self._probe_interval:
            # Between probes (each costs several broker requests, measured as noticeable
            # broker CPU when done every cycle) admit against an upper bound: the last
            # measured backlog plus everything published since. Consumption is ignored
            # until the next probe, so the cap can be under-used briefly, never exceeded.
            # A failed probe (None) is also not repeated before the interval elapses.
            backlog: int | None = (
                None
                if self._probed_backlog is None
                else self._probed_backlog + self._published_since_probe
            )
        else:
            backlog = await self._backlog_probe.backlog()
            self._probed_backlog, self._probed_at = backlog, now
            self._published_since_probe = 0
        if backlog is None:
            self._metrics.record_admission(None, deferred=False)
            return self._batch_size
        room = self._max_inflight_events - backlog
        self._metrics.record_admission(backlog, deferred=room <= 0)
        if room <= 0:
            logger.debug(
                "Outbox admission deferred: backlog=%d cap=%d", backlog, self._max_inflight_events
            )
            return 0
        return min(self._batch_size, room)

    async def publish_once(self) -> int:
        """Claim one batch from PostgreSQL, publish to Kafka, and update states cleanly."""
        limit = await self._admitted_batch_size()
        if limit <= 0:
            self._metrics.record_heartbeat(healthy=True)
            return 0
        now = datetime.now(UTC)
        lease_until = now + timedelta(seconds=self._lease_seconds)

        # Short TX 1: Claim batch and commit leases BEFORE performing any Kafka network I/O
        async with self._uow_factory() as uow:
            claimed = await uow.outbox.claim_pending(
                worker_id=self._worker_id,
                limit=limit,
                lease_until=lease_until,
                now=now,
                fair=self._fair_scheduling,
            )
            await uow.commit()

        self._metrics.record_heartbeat(healthy=True)
        if not claimed:
            return 0

        published_count = 0
        suspect: tuple[OutboxEventRecord, Exception] | None = None
        renew_threshold = lease_until - timedelta(seconds=max(1.0, self._lease_seconds * 0.25))
        per_record_lease: dict[object, datetime] = {
            r.envelope.event_id: lease_until for r in claimed
        }

        for idx, record in enumerate(claimed):
            env = record.envelope
            iter_now = datetime.now(UTC)
            current_lease = per_record_lease[env.event_id]
            current_threshold = current_lease - timedelta(
                seconds=max(1.0, self._lease_seconds * 0.25)
            )
            if iter_now >= renew_threshold or iter_now >= current_threshold:
                new_lease = iter_now + timedelta(seconds=self._lease_seconds)
                remaining_events = claimed[idx:]
                async with self._uow_factory() as uow:
                    renewed_cur = False
                    for rem in remaining_events:
                        rem_id = rem.envelope.event_id
                        ok = await uow.outbox.renew_lease(rem_id, self._worker_id, new_lease)
                        if ok:
                            per_record_lease[rem_id] = new_lease
                            if rem_id == env.event_id:
                                renewed_cur = True
                    await uow.commit()
                if not renewed_cur:
                    logger.warning(
                        "Lost lease before publishing outbox event=%s worker=%s",
                        env.event_id,
                        self._worker_id,
                    )
                    continue
                renew_threshold = new_lease - timedelta(
                    seconds=max(1.0, self._lease_seconds * 0.25)
                )

            try:
                await self._publisher.publish(self._topic, env)
            except EventTransportUnavailableError as exc:
                if suspect is None and idx < len(claimed) - 1:
                    # One failure cannot tell a broker outage from an event the broker
                    # rejects in a way we do not recognize: probe with the next event.
                    suspect = (record, exc)
                    continue
                if suspect is not None:
                    # Two events in a row: the transport is down. Nothing is spent.
                    await self._release_unpublished([suspect[0], *claimed[idx:]], exc)
                    raise
                if published_count > 0:
                    # Last event of a batch the broker just accepted: it is this event.
                    await self._record_event_failure(record, exc)
                    continue
                await self._release_unpublished(claimed[idx:], exc)
                raise
            except Exception as exc:
                if suspect is not None:
                    # The broker answered: the earlier failure was the event's own.
                    await self._record_event_failure(*suspect)
                    suspect = None
                await self._record_event_failure(record, exc)
                continue

            if suspect is not None:
                # The broker accepted this event, so the suspect's failure was its own.
                await self._record_event_failure(*suspect)
                suspect = None

            # Kafka broker ack succeeded -> mark completed only while lease still valid
            self._metrics.record_transport_available()
            done_time = datetime.now(UTC)
            async with self._uow_factory() as uow:
                completed = await uow.outbox.mark_completed(
                    env.event_id,
                    self._worker_id,
                    done_time,
                )
                await uow.commit()
            self._published_since_probe += 1  # in the transport even if completion fenced
            if completed:
                published_count += 1
                self._metrics.inc_published()
                logger.info(
                    "Published outbox event=%s type=%s cg=%d dg=%d correlation_id=%s",
                    env.event_id,
                    env.event_type,
                    env.collection_generation,
                    env.generation,
                    env.correlation_id,
                )
            else:
                logger.warning(
                    "Outbox completion fenced (lease lost after publish) event=%s worker=%s",
                    env.event_id,
                    self._worker_id,
                )

        if suspect is not None:
            # Every later event lost its lease, so the probe never ran.
            if published_count > 0:
                await self._record_event_failure(*suspect)
            else:
                await self._release_unpublished([suspect[0]], suspect[1])
                raise suspect[1]
        return published_count

    async def _record_event_failure(self, record: OutboxEventRecord, exc: Exception) -> None:
        """A failure attributable to the event: spend an attempt (retry or dead-letter)."""
        env = record.envelope
        self._metrics.inc_retries()
        err_time = datetime.now(UTC)
        err_msg = f"{type(exc).__name__}: {exc}"[:512]
        if record.attempts >= record.max_attempts:
            async with self._uow_factory() as uow:
                dead_ok = await uow.outbox.mark_dead_letter(
                    env.event_id,
                    self._worker_id,
                    err_msg,
                    err_time,
                )
                await uow.commit()
            if dead_ok:
                self._metrics.inc_dead_letters()
                logger.error(
                    "Moved outbox event=%s correlation_id=%s to dead_letter after %d attempts",
                    env.event_id,
                    env.correlation_id,
                    record.attempts,
                )
                try:
                    await self._publisher.publish(self._dlq_topic, env)
                except Exception as dlq_exc:
                    logger.warning(
                        "Best-effort DLQ topic publish failed for event=%s: %s",
                        env.event_id,
                        dlq_exc,
                    )
            return
        backoff = compute_backoff_seconds(
            record.attempts,
            base_seconds=self._retry_base_seconds,
            max_seconds=self._retry_max_seconds,
        )
        next_attempt = err_time + timedelta(seconds=backoff)
        async with self._uow_factory() as uow:
            await uow.outbox.schedule_retry(
                env.event_id,
                self._worker_id,
                err_msg,
                next_attempt,
            )
            await uow.commit()
        logger.warning(
            "Scheduled retry for outbox event=%s attempt=%d delay=%.2fs correlation_id=%s",
            env.event_id,
            record.attempts,
            backoff,
            env.correlation_id,
        )

    async def _release_unpublished(
        self, remaining: list[OutboxEventRecord], exc: BaseException
    ) -> None:
        """Give an aborted batch back to the outbox without spending attempts."""
        err_msg = f"transport unavailable: {type(exc).__name__}: {exc}"[:512]
        released = 0
        try:
            async with self._uow_factory() as uow:
                released = await uow.outbox.release_claims(
                    [r.envelope.event_id for r in remaining],
                    self._worker_id,
                    err_msg,
                    datetime.now(UTC),
                )
                await uow.commit()
        except Exception as release_exc:  # noqa: BLE001 - leases expire and are reclaimed
            logger.error(
                "Could not release %d outbox claims after a transport failure "
                "(they are reclaimed when their lease expires): %s: %s",
                len(remaining),
                type(release_exc).__name__,
                release_exc,
            )
        self._metrics.record_transport_unavailable(released)
        logger.warning(
            "Event transport unavailable; released %d/%d claimed outbox events without "
            "spending attempts worker=%s: %s",
            released,
            len(remaining),
            self._worker_id,
            err_msg,
        )

    async def close(self) -> None:
        """Stop the transport and the backlog probe (for callers not using ``run``)."""
        self._started = False
        try:
            if self._backlog_probe is not None:
                await self._backlog_probe.stop()
        finally:
            await self._publisher.stop()

    async def _ensure_started(self) -> None:
        if not self._started:
            await self._publisher.start()
            self._started = True
            logger.info("Outbox publisher transport started worker=%s", self._worker_id)

    async def run(self, stop_event: asyncio.Event | None = None) -> None:
        """Run polling loop until stop_event is set or task is cancelled.

        The transport is started inside the loop, so a publisher started while the broker is
        down waits (backing off) instead of exiting, and nothing is claimed until it is up.
        """
        consecutive_failures = 0
        try:
            while stop_event is None or not stop_event.is_set():
                self._heartbeat.beat()
                self._metrics_logger.maybe_log()
                try:
                    await self._ensure_started()
                    processed = await self.publish_once()
                    consecutive_failures = 0
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    # PostgreSQL or broker outage. Nothing is lost: a transport failure has
                    # already handed the batch back (no attempt spent); otherwise claimed
                    # rows keep their lease and become reclaimable once it expires. Back
                    # off and keep going rather than letting one blip end the process.
                    consecutive_failures += 1
                    self._metrics.record_heartbeat(healthy=False)
                    if not self._started:
                        # The transport could not even start (broker down at boot).
                        self._metrics.record_transport_unavailable(0)
                    logger.error(
                        "Outbox publish cycle failed (consecutive=%d): %s: %s",
                        consecutive_failures,
                        type(exc).__name__,
                        exc,
                    )
                    processed = 0
                    transport_down = not self._started or isinstance(
                        exc, EventTransportUnavailableError
                    )
                    delay = compute_backoff_seconds(
                        consecutive_failures,
                        base_seconds=self._retry_base_seconds,
                        max_seconds=(
                            min(self._retry_max_seconds, self._outage_backoff_max)
                            if transport_down
                            else self._retry_max_seconds
                        ),
                    )
                    if stop_event is not None:
                        try:
                            await asyncio.wait_for(stop_event.wait(), timeout=delay)
                        except TimeoutError:
                            pass
                    else:
                        await asyncio.sleep(delay)
                    continue
                if processed == 0:
                    if stop_event is not None:
                        try:
                            await asyncio.wait_for(
                                stop_event.wait(), timeout=self._poll_interval_seconds
                            )
                        except TimeoutError:
                            pass
                    else:
                        await asyncio.sleep(self._poll_interval_seconds)
        finally:
            # Always stop: also releases whatever a failed start() left half-open.
            await self.close()
