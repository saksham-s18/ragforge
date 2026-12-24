"""M1.7: dependency outages must not dead-letter healthy events, and dead letters must be
visible in PostgreSQL (the source of truth) whenever the event has an outbox row."""

from __future__ import annotations

import asyncio

import pytest

from ragforge.adapters.postgres import PostgresConnectionError
from ragforge.adapters.postgres.exceptions import PostgresConcurrencyError, PostgresIntegrityError
from ragforge.api.errors import map_domain_exception
from ragforge.domain.exceptions import VectorStoreConnectionError
from ragforge.domain.models import EventEnvelope
from ragforge.services.indexing_worker import (
    DEPENDENCY_UNAVAILABLE_ERRORS,
    DeadLetterUnavailableError,
    DistributedIndexingWorker,
)
from tests.unit.test_m1_2_hardening import _consumed, _Consumer, _Outbox, _Publisher, _worker


def _failing_handler(worker: DistributedIndexingWorker, errors: list[Exception]) -> list[int]:
    """Make event handling raise the given errors in order, then succeed."""
    calls: list[int] = []

    async def handle(env: EventEnvelope) -> None:
        calls.append(1)
        if errors:
            raise errors.pop(0)

    worker._handle_envelope = handle  # type: ignore[method-assign]
    return calls


def test_connection_errors_are_classified_as_dependency_unavailable() -> None:
    assert PostgresConnectionError in DEPENDENCY_UNAVAILABLE_ERRORS
    assert VectorStoreConnectionError in DEPENDENCY_UNAVAILABLE_ERRORS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outage",
    [
        PostgresConnectionError("PostgreSQL connection or timeout error during get_collection."),
        VectorStoreConnectionError("Connection error while upserting points to Qdrant"),
    ],
)
async def test_outage_longer_than_retry_budget_never_dead_letters(outage: Exception) -> None:
    ev = _consumed(0)
    # Far more failures than worker_max_retries (3): a long outage.
    consumer = _Consumer([[ev]] * 12)
    outbox, dlq = _Outbox(), _Publisher()
    worker = _worker(consumer, outbox, dlq)
    calls = _failing_handler(worker, [outage] * 10)

    for _ in range(10):
        with pytest.raises(type(outage)):
            await worker.process_once()
        assert consumer.committed == []  # never acknowledged while the dependency is down
    assert outbox.dead == [] and dlq.published == []  # never dead-lettered

    assert await worker.process_once() == 1  # dependency back: processed and committed
    assert consumer.committed == [ev]
    assert len(calls) == 11


@pytest.mark.asyncio
async def test_run_loop_survives_outage_without_dead_letters() -> None:
    ev = _consumed(0)
    consumer = _Consumer([[ev]] * 8)
    outbox, dlq = _Outbox(), _Publisher()
    worker = _worker(consumer, outbox, dlq)
    _failing_handler(worker, [PostgresConnectionError("down")] * 5)
    stop = asyncio.Event()
    original = worker.process_once

    async def process_once(stop_event: asyncio.Event | None = None) -> int:
        handled = await original(stop_event)
        if handled:
            stop.set()
        return handled

    worker.process_once = process_once  # type: ignore[method-assign]
    await asyncio.wait_for(worker.run(stop), timeout=10)
    assert consumer.committed == [ev]
    assert consumer.rewinds == 5  # each outage iteration rewound for redelivery
    assert outbox.dead == [] and dlq.published == []


@pytest.mark.asyncio
async def test_event_specific_failures_still_dead_letter_after_retry_budget() -> None:
    ev = _consumed(0)
    consumer = _Consumer([[ev]])
    outbox, dlq = _Outbox(), _Publisher()
    worker = _worker(consumer, outbox, dlq)
    calls = _failing_handler(worker, [ValueError("bad payload")] * 5)

    assert await worker.process_once() == 1
    assert len(calls) == 3  # worker_max_retries
    assert outbox.dead == [ev.envelope.event_id]
    assert consumer.committed == [ev]


@pytest.mark.asyncio
async def test_kafka_only_dead_letter_is_refused_while_postgres_is_unreachable() -> None:
    ev = _consumed(0)
    consumer = _Consumer([[ev]])
    outbox, dlq = _Outbox(fail=True), _Publisher()  # PostgreSQL down, Kafka DLQ healthy
    worker = _worker(consumer, outbox, dlq)
    _failing_handler(worker, [ValueError("bad payload")] * 5)

    with pytest.raises(DeadLetterUnavailableError):
        await worker.process_once()
    assert consumer.committed == []  # redelivered later, once PostgreSQL can record it
    assert dlq.published == []  # never a dead letter PostgreSQL cannot see


@pytest.mark.asyncio
async def test_kafka_dlq_alone_is_accepted_for_events_postgres_does_not_know() -> None:
    ev = _consumed(0)
    consumer = _Consumer([[ev]])
    outbox, dlq = _Outbox(known=False), _Publisher()
    worker = _worker(consumer, outbox, dlq)
    _failing_handler(worker, [ValueError("bad payload")] * 5)

    assert await worker.process_once() == 1
    assert consumer.committed == [ev]
    assert len(dlq.published) == 1


@pytest.mark.parametrize(
    "exc",
    [
        PostgresConcurrencyError("deadlock (sqlstate=40P01)"),
        PostgresConnectionError("connection refused"),
    ],
)
def test_transient_postgres_failures_are_retryable_503_not_500(exc: Exception) -> None:
    """A rolled-back deadlock or a lost connection acknowledged nothing: tell clients to retry."""
    status_code, detail = map_domain_exception(exc)  # type: ignore[arg-type]
    assert status_code == 503
    assert "sqlstate" not in detail.lower() and "connection refused" not in detail


def test_other_persistence_failures_stay_500() -> None:
    assert map_domain_exception(PostgresIntegrityError("constraint"))[0] == 500


class _StopAfterTopics(Exception):
    pass


@pytest.mark.parametrize("worker", ["outbox", "indexing"])
async def test_workers_create_topics_with_configured_partitions(
    worker: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Partition count caps useful indexers; it must follow the setting (default unchanged)."""
    import argparse

    from ragforge import cli
    from ragforge.core.config import Settings

    assert Settings().kafka_topic_partitions == 3
    seen: list[int] = []

    async def fake_ensure(*_args: object, num_partitions: int = 3, **_kw: object) -> None:
        seen.append(num_partitions)
        raise _StopAfterTopics

    monkeypatch.setattr(cli, "ensure_kafka_topics", fake_ensure)
    settings = Settings(kafka_topic_partitions=6)
    run = cli.execute_outbox_worker if worker == "outbox" else cli.execute_indexing_worker
    with pytest.raises(_StopAfterTopics):
        await run(argparse.Namespace(qdrant_url=None, worker_id="t"), settings)
    assert seen == [6]
