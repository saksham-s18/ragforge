"""M1.8 offline tests: broker-outage handling, admission control and bulk replay.

The outbox fakes come from the M1.2 unit suite; Kafka errors are aiokafka's own classes,
and one test drives the real aiokafka producer against a closed local port.
"""

import asyncio
import socket
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

import pytest
from aiokafka.errors import (  # type: ignore[import-untyped]
    KafkaConnectionError,
    KafkaTimeoutError,
    MessageSizeTooLargeError,
    NotLeaderForPartitionError,
)

from ragforge.adapters.kafka import (
    KafkaBrokerUnavailableError,
    KafkaEventPublisher,
    KafkaTransportError,
)
from ragforge.cli import build_parser
from ragforge.core.metrics import PipelineMetrics
from ragforge.domain.enums import OutboxEventStatus, OutboxEventType
from ragforge.domain.exceptions import EventTransportUnavailableError
from ragforge.domain.models import EventEnvelope, OutboxEventRecord
from ragforge.ports.messaging import BaseBacklogProbe, BaseEventPublisher
from ragforge.services.distributed_ingestion import DistributedIngestionService
from ragforge.services.outbox_publisher import OutboxPublisher
from tests.unit.test_m1_2_distributed_pipeline import _FakeOutboxRepo, _FakeUoW


def _record(tenant_id: UUID | None = None, *, max_attempts: int = 5) -> OutboxEventRecord:
    doc_id = uuid4()
    env = EventEnvelope(
        event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
        aggregate_type="document",
        aggregate_id=doc_id,
        tenant_id=tenant_id or uuid4(),
        collection_id=uuid4(),
        collection_generation=1,
        generation=1,
        idempotency_key=f"doc:{doc_id}:1",
    )
    return OutboxEventRecord(envelope=env, attempts=0, max_attempts=max_attempts)


class _OutagePublisher(BaseEventPublisher):
    """Transport that is down (or fails after N successes) until ``up`` is set."""

    def __init__(self, *, ok_before_outage: int = 0, fail_start: bool = False) -> None:
        self.published: list[EventEnvelope] = []
        self.up = False
        self.ok_before_outage = ok_before_outage
        self.fail_start = fail_start
        self.start_calls = 0
        self.stopped = 0

    async def start(self) -> None:
        self.start_calls += 1
        if self.fail_start and not self.up:
            raise KafkaBrokerUnavailableError("Kafka producer could not connect")

    async def publish(self, topic: str, event: EventEnvelope) -> None:
        if not self.up and len(self.published) >= self.ok_before_outage:
            raise KafkaBrokerUnavailableError("Failed to publish: KafkaConnectionError")
        self.published.append(event)

    async def stop(self) -> None:
        self.stopped += 1


class _Probe(BaseBacklogProbe):
    def __init__(self, values: list[int | None]) -> None:
        self.values = list(values)
        self.stopped = False

    async def backlog(self) -> int | None:
        return self.values.pop(0) if len(self.values) > 1 else self.values[0]

    async def stop(self) -> None:
        self.stopped = True


# ---------------------------------------------------------------------------- classification


class _RaisingProducer:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc

    async def send_and_wait(self, **_: Any) -> None:
        raise self.exc


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc",
    [
        KafkaConnectionError("down"),
        KafkaTimeoutError(),
        NotLeaderForPartitionError(),
        RuntimeError("unknown transport failure"),
    ],
)
async def test_publish_failures_not_caused_by_the_event_mean_broker_unavailable(
    exc: BaseException,
) -> None:
    pub = KafkaEventPublisher("localhost:1")
    pub._producer = _RaisingProducer(exc)  # type: ignore[assignment]
    with pytest.raises(KafkaBrokerUnavailableError) as info:
        await pub.publish("t", _record().envelope)
    assert isinstance(info.value, EventTransportUnavailableError)


@pytest.mark.asyncio
async def test_event_specific_kafka_failure_spends_attempts() -> None:
    pub = KafkaEventPublisher("localhost:1")
    pub._producer = _RaisingProducer(MessageSizeTooLargeError())  # type: ignore[assignment]
    with pytest.raises(KafkaTransportError) as info:
        await pub.publish("t", _record().envelope)
    assert not isinstance(info.value, EventTransportUnavailableError)


@pytest.mark.asyncio
async def test_real_producer_against_closed_port_is_unavailable_and_restartable() -> None:
    with socket.socket() as s:  # a port nothing listens on: isolated, real failure
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    pub = KafkaEventPublisher(f"127.0.0.1:{port}")
    for _ in range(2):  # a failed start leaves nothing behind and can be retried
        with pytest.raises(KafkaBrokerUnavailableError):
            await asyncio.wait_for(pub.start(), timeout=30)
        assert pub._producer is None
    with pytest.raises(KafkaTransportError):
        await pub.publish("t", _record().envelope)  # never started: no silent success
    await pub.stop()


# ------------------------------------------------------------------------------- outages


@pytest.mark.asyncio
async def test_prolonged_outage_spends_no_attempts_and_dead_letters_nothing() -> None:
    records = [_record(max_attempts=2) for _ in range(3)]
    repo = _FakeOutboxRepo(records)
    transport = _OutagePublisher()
    metrics = PipelineMetrics()
    pub = OutboxPublisher(lambda: _FakeUoW(outbox=repo), transport, metrics=metrics)  # type: ignore[arg-type]

    for _ in range(10):  # five times the attempt budget
        with pytest.raises(EventTransportUnavailableError):
            await pub.publish_once()
        for rec in records:
            assert rec.status == OutboxEventStatus.PENDING
            assert rec.attempts == 0
            assert rec.locked_by is None
    assert repo.dead_lettered == [] and repo.retried == []
    snap = metrics.snapshot()
    assert snap["transport_unavailable_total"] == 10
    assert snap["transport_released_events_total"] == 30
    assert snap["transport_available"] is False
    assert snap["retries_total"] == 0 and snap["dead_letters_total"] == 0

    transport.up = True
    assert await pub.publish_once() == 3
    assert {e.event_id for e in transport.published} == {r.envelope.event_id for r in records}
    assert all(r.status == OutboxEventStatus.COMPLETED for r in records)
    assert metrics.snapshot()["transport_available"] is True


@pytest.mark.asyncio
async def test_outage_mid_batch_keeps_published_events_and_releases_the_rest() -> None:
    records = [_record() for _ in range(4)]
    repo = _FakeOutboxRepo(records)
    transport = _OutagePublisher(ok_before_outage=2)
    pub = OutboxPublisher(lambda: _FakeUoW(outbox=repo), transport)  # type: ignore[arg-type]
    with pytest.raises(EventTransportUnavailableError):
        await pub.publish_once()
    assert [r.status for r in records] == [
        OutboxEventStatus.COMPLETED,
        OutboxEventStatus.COMPLETED,
        OutboxEventStatus.PENDING,
        OutboxEventStatus.PENDING,
    ]
    assert [r.attempts for r in records[2:]] == [0, 0]
    transport.up = True
    assert await pub.publish_once() == 2
    assert len(transport.published) == 4  # nothing published twice


@pytest.mark.asyncio
async def test_run_waits_for_a_broker_that_is_down_at_startup() -> None:
    records = [_record() for _ in range(2)]
    repo = _FakeOutboxRepo(records)
    transport = _OutagePublisher(fail_start=True)
    metrics = PipelineMetrics()
    pub = OutboxPublisher(
        lambda: _FakeUoW(outbox=repo),  # type: ignore[arg-type]
        transport,
        metrics=metrics,
        poll_interval_seconds=0.01,
        retry_base_seconds=0.01,
        retry_max_seconds=0.02,
    )
    stop = asyncio.Event()
    task = asyncio.create_task(pub.run(stop))
    await asyncio.sleep(0.2)
    assert transport.start_calls >= 3  # retried with backoff, process still alive
    assert all(r.attempts == 0 and r.status == OutboxEventStatus.PENDING for r in records)
    assert metrics.snapshot()["worker_healthy"] is False
    transport.up = True
    for _ in range(200):
        if all(r.status == OutboxEventStatus.COMPLETED for r in records):
            break
        await asyncio.sleep(0.01)
    stop.set()
    await asyncio.wait_for(task, timeout=5)
    assert all(r.status == OutboxEventStatus.COMPLETED for r in records)
    assert metrics.snapshot()["worker_healthy"] is True
    assert transport.stopped == 1


# ---------------------------------------------------------------------- admission control


@pytest.mark.asyncio
async def test_admission_control_bounds_events_handed_to_the_transport() -> None:
    records = [_record() for _ in range(10)]
    repo = _FakeOutboxRepo(records)
    transport = _OutagePublisher()
    transport.up = True
    probe = _Probe([8, 10, 25, None, 0])
    metrics = PipelineMetrics()
    pub = OutboxPublisher(
        lambda: _FakeUoW(outbox=repo),  # type: ignore[arg-type]
        transport,
        metrics=metrics,
        batch_size=4,
        max_inflight_events=10,
        backlog_probe=probe,
        backlog_probe_interval_seconds=0,  # probe every cycle
    )
    assert await pub.publish_once() == 2  # 10 - 8 in flight
    assert await pub.publish_once() == 0  # at the cap: nothing claimed
    assert await pub.publish_once() == 0  # over the cap
    assert sum(r.status == OutboxEventStatus.PENDING for r in records) == 8
    assert all(r.attempts == 0 for r in records if r.status == OutboxEventStatus.PENDING)
    assert await pub.publish_once() == 4  # unknown backlog: liveness wins, full batch
    snap = metrics.snapshot()
    assert snap["admission_deferrals_total"] == 2 and snap["indexing_backlog"] is None
    await pub.close()
    assert probe.stopped


@pytest.mark.asyncio
async def test_admission_control_disabled_without_cap_and_fair_flag_is_passed() -> None:
    seen: list[bool] = []

    class _Repo(_FakeOutboxRepo):
        async def claim_pending(self, **kw: Any) -> list[OutboxEventRecord]:
            seen.append(kw["fair"])
            return await super().claim_pending(**kw)

    probe = _Probe([10_000])
    repo = _Repo([_record()])
    transport = _OutagePublisher()
    transport.up = True
    pub = OutboxPublisher(
        lambda: _FakeUoW(outbox=repo),  # type: ignore[arg-type]
        transport,
        max_inflight_events=0,
        backlog_probe=probe,
    )
    assert await pub.publish_once() == 1  # cap 0 = disabled: the probe is ignored
    fifo = OutboxPublisher(
        lambda: _FakeUoW(outbox=repo),  # type: ignore[arg-type]
        transport,
        fair_scheduling=False,
    )
    await fifo.publish_once()
    assert seen == [True, False]


# --------------------------------------------------------------------------- bulk replay


class _ReplayRepo:
    def __init__(self, dead: dict[int, UUID]) -> None:
        self.dead = dict(dead)
        self.calls: list[tuple[int, int, UUID | None]] = []

    async def replay_dead_letters(
        self, *, now: datetime, limit: int, tenant_id: UUID | None, after_sequence_id: int
    ) -> list[int]:
        self.calls.append((limit, after_sequence_id, tenant_id))
        picked = [
            seq
            for seq in sorted(self.dead)
            if seq > after_sequence_id and (tenant_id is None or self.dead[seq] == tenant_id)
        ][:limit]
        for seq in picked:
            del self.dead[seq]
        return picked


class _ReplayUoW:
    def __init__(self, repo: _ReplayRepo) -> None:
        self.outbox = repo

    async def __aenter__(self) -> "_ReplayUoW":
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def commit(self) -> None:
        return None


@pytest.mark.asyncio
async def test_bulk_replay_is_bounded_resumable_and_tenant_scoped() -> None:
    a, b = uuid4(), uuid4()
    repo = _ReplayRepo({1: a, 2: b, 3: a, 4: a, 5: a, 6: b, 7: a})
    service = DistributedIngestionService(lambda: _ReplayUoW(repo))  # type: ignore[arg-type,return-value]

    first = await service.replay_dead_letters(tenant_id=a, batch_size=2, max_events=3)
    assert first["replayed"] == 3 and first["reached_max_events"] is True
    assert first["cursor"] == 4 and first["batches"] == 2
    assert [c[0] for c in repo.calls] == [2, 1]  # the last batch is trimmed to the bound

    rest = await service.replay_dead_letters(
        tenant_id=a, batch_size=2, after_sequence_id=first["cursor"]
    )
    assert rest["replayed"] == 2 and rest["cursor"] == 7 and not rest["reached_max_events"]
    assert set(repo.dead) == {2, 6}  # the other tenant is untouched

    assert (await service.replay_dead_letters(tenant_id=a))["replayed"] == 0
    with pytest.raises(ValueError):
        await service.replay_dead_letters(batch_size=0)
    with pytest.raises(ValueError):
        await service.replay_dead_letters(max_events=0)


def test_outbox_cli_parses_replay_and_status() -> None:
    tenant = uuid4()
    args = build_parser().parse_args(
        [
            "outbox",
            "replay-dead-letters",
            "--tenant-id",
            str(tenant),
            "--batch-size",
            "50",
            "--max-events",
            "500",
            "--after-sequence-id",
            "42",
        ]
    )
    assert args.outbox_command == "replay-dead-letters"
    assert (args.tenant_id, args.batch_size, args.max_events, args.after_sequence_id) == (
        tenant,
        50,
        500,
        42,
    )
    assert build_parser().parse_args(["outbox", "status"]).outbox_command == "status"


class _PoisonTransport(BaseEventPublisher):
    """Broker is up, but one event always fails with an error classified as unavailable."""

    def __init__(self, poison: UUID) -> None:
        self.poison = poison
        self.published: list[UUID] = []

    async def start(self) -> None:
        return None

    async def publish(self, topic: str, event: EventEnvelope) -> None:
        if event.event_id == self.poison and topic != "ragforge.indexing.dlq.v1":
            raise KafkaBrokerUnavailableError("unrecognized per-record failure")
        self.published.append(event.event_id)

    async def stop(self) -> None:
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize("poison_index", [0, 1, 2])
async def test_misclassified_poison_event_cannot_stall_the_publisher(poison_index: int) -> None:
    records = [_record(max_attempts=3) for _ in range(3)]
    poison = records[poison_index]
    repo = _FakeOutboxRepo(records)
    transport = _PoisonTransport(poison.envelope.event_id)
    pub = OutboxPublisher(lambda: _FakeUoW(outbox=repo), transport)  # type: ignore[arg-type]

    assert await pub.publish_once() == 2  # the healthy events are not held back
    healthy = [r for r in records if r is not poison]
    assert all(r.status == OutboxEventStatus.COMPLETED for r in healthy)
    assert poison.attempts == 1 and poison.status == OutboxEventStatus.PENDING
    assert repo.retried and repo.retried[-1][0] == poison.envelope.event_id

    # Each later batch (poison + one healthy event) spends one more attempt, until the
    # poison event is dead-lettered: visible and replayable, never silently retried forever.
    for _ in range(5):
        if poison.status == OutboxEventStatus.DEAD_LETTER:
            break
        await _reclaim_and_publish(pub, poison, healthy_peer=_record())
    assert poison.status == OutboxEventStatus.DEAD_LETTER


async def _reclaim_and_publish(
    pub: OutboxPublisher, poison: OutboxEventRecord, healthy_peer: OutboxEventRecord
) -> None:
    """Retry the poison event in a batch with one fresh healthy event."""
    poison.status = OutboxEventStatus.PENDING
    repo = pub._uow_factory().outbox  # type: ignore[attr-defined]
    repo.rows = {poison.envelope.event_id: poison, healthy_peer.envelope.event_id: healthy_peer}
    await pub.publish_once()


@pytest.mark.asyncio
async def test_lone_unavailable_event_after_successes_spends_an_attempt() -> None:
    first, last = _record(), _record()
    repo = _FakeOutboxRepo([first, last])
    transport = _PoisonTransport(last.envelope.event_id)
    pub = OutboxPublisher(lambda: _FakeUoW(outbox=repo), transport)  # type: ignore[arg-type]
    assert await pub.publish_once() == 1
    assert last.attempts == 1 and repo.retried[-1][0] == last.envelope.event_id


@pytest.mark.asyncio
async def test_lone_unavailable_event_without_evidence_is_released() -> None:
    only = _record()
    repo = _FakeOutboxRepo([only])
    pub = OutboxPublisher(lambda: _FakeUoW(outbox=repo), _OutagePublisher())  # type: ignore[arg-type]
    with pytest.raises(EventTransportUnavailableError):
        await pub.publish_once()
    assert only.attempts == 0 and only.status == OutboxEventStatus.PENDING


def test_scheduling_defaults_are_fair_with_a_bounded_inflight_window() -> None:
    from ragforge.core.config import Settings

    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.outbox_fair_scheduling is True
    assert settings.outbox_max_inflight_events == 64
    off = Settings(_env_file=None, outbox_max_inflight_events=0)  # type: ignore[call-arg]
    assert off.outbox_max_inflight_events == 0


@pytest.mark.asyncio
async def test_backlog_probe_failure_is_unknown_not_fatal_and_logged_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from ragforge.adapters.kafka import KafkaConsumerGroupBacklogProbe

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    probe = KafkaConsumerGroupBacklogProbe(f"127.0.0.1:{port}", topic="t", group_id="g")
    with caplog.at_level("WARNING", logger="ragforge.adapters.kafka.client"):
        assert await asyncio.wait_for(probe.backlog(), timeout=60) is None
        assert await asyncio.wait_for(probe.backlog(), timeout=60) is None
    warnings = [r for r in caplog.records if "backlog probe failed" in r.getMessage()]
    assert len(warnings) == 1
    await probe.stop()


@pytest.mark.asyncio
async def test_backlog_is_probed_at_most_once_per_interval_and_never_exceeds_the_cap() -> None:
    records = [_record() for _ in range(20)]
    repo = _FakeOutboxRepo(records)
    transport = _OutagePublisher()
    transport.up = True

    class _CountingProbe(_Probe):
        calls = 0

        async def backlog(self) -> int | None:
            type(self).calls += 1
            return await super().backlog()

    probe = _CountingProbe([0, 0])
    now = [100.0]
    pub = OutboxPublisher(
        lambda: _FakeUoW(outbox=repo),  # type: ignore[arg-type]
        transport,
        batch_size=4,
        max_inflight_events=6,
        backlog_probe=probe,
        backlog_probe_interval_seconds=1.0,
        clock=lambda: now[0],
    )
    assert await pub.publish_once() == 4  # probed: backlog 0, room 6, batch 4
    assert await pub.publish_once() == 2  # cached: 0 + 4 published since -> room 2
    assert await pub.publish_once() == 0  # cached: 6 -> at the cap, nothing claimed
    assert _CountingProbe.calls == 1
    now[0] += 1.0  # interval elapsed: re-probe (the indexers caught up: backlog 0)
    assert await pub.publish_once() == 4
    assert _CountingProbe.calls == 2


@pytest.mark.asyncio
async def test_outage_backoff_is_capped_separately_from_event_retry_backoff() -> None:
    records = [_record()]
    repo = _FakeOutboxRepo(records)
    transport = _OutagePublisher(fail_start=True)
    pub = OutboxPublisher(
        lambda: _FakeUoW(outbox=repo),  # type: ignore[arg-type]
        transport,
        poll_interval_seconds=0.01,
        retry_base_seconds=0.05,
        retry_max_seconds=60.0,  # event retries may wait long ...
        outage_backoff_max_seconds=0.1,  # ... but a returning broker is noticed fast
    )
    stop = asyncio.Event()
    task = asyncio.create_task(pub.run(stop))
    await asyncio.sleep(1.5)  # ~10+ failed starts: uncapped backoff would be minutes
    transport.up = True
    started = asyncio.get_running_loop().time()
    while records[0].status != OutboxEventStatus.COMPLETED:
        assert asyncio.get_running_loop().time() - started < 2.0, "recovery waited too long"
        await asyncio.sleep(0.01)
    stop.set()
    await asyncio.wait_for(task, timeout=5)
    assert transport.start_calls >= 8


@pytest.mark.asyncio
async def test_failed_backlog_probe_is_not_repeated_within_the_interval() -> None:
    class _FailingProbe(BaseBacklogProbe):
        calls = 0

        async def backlog(self) -> int | None:
            self.calls += 1
            return None

    now = [100.0]
    probe = _FailingProbe()
    repo = _FakeOutboxRepo([])
    pub = OutboxPublisher(
        lambda: _FakeUoW(outbox=repo),  # type: ignore[arg-type]
        _OutagePublisher(),
        max_inflight_events=8,
        backlog_probe=probe,
        backlog_probe_interval_seconds=1.0,
        clock=lambda: now[0],
    )
    for _ in range(5):
        assert await pub._admitted_batch_size() == 32  # unknown backlog admits
    assert probe.calls == 1
    now[0] += 1.5
    await pub._admitted_batch_size()
    assert probe.calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "tolerated"),
    [
        (KafkaTransportError("broker down"), True),
        (OSError("connection refused"), True),
        (TimeoutError(), True),
        (ValueError("misconfigured"), False),
    ],
)
async def test_outbox_worker_startup_tolerates_only_broker_unreachability(
    error: Exception, tolerated: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    from ragforge import cli
    from ragforge.core.config import Settings

    class _ReachedEngine(Exception):
        pass

    async def failing_topics(*_a: object, **_kw: object) -> None:
        raise error

    def stop_at_engine(*_a: object, **_kw: object) -> None:
        raise _ReachedEngine

    monkeypatch.setattr(cli, "ensure_kafka_topics", failing_topics)
    monkeypatch.setattr(cli, "create_postgres_engine", stop_at_engine)
    args = argparse.Namespace(qdrant_url=None, worker_id="t", once=False)
    expected = _ReachedEngine if tolerated else type(error)
    with pytest.raises(expected):
        await cli.execute_outbox_worker(args, Settings())
    if tolerated:  # --once still fails fast on an unreachable broker
        with pytest.raises(type(error)):
            await cli.execute_outbox_worker(
                argparse.Namespace(qdrant_url=None, worker_id="t", once=True), Settings()
            )
