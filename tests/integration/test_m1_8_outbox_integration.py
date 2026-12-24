"""M1.8 live tests: fair outbox claims, broker-outage release, bulk replay, backlog probe.

PostgreSQL (and Qdrant, through the M1.2 harness) are the live test services; the outage
is injected at the publisher port, so the shared Kafka broker is never interrupted. The
backlog-probe test uses a private topic on the RAGForge broker and deletes it afterwards.
"""

import asyncio
import os
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import pytest
from aiokafka.admin import AIOKafkaAdminClient  # type: ignore[import-untyped]
from sqlalchemy import text

from ragforge.adapters.kafka import (
    KafkaBrokerUnavailableError,
    KafkaConsumerGroupBacklogProbe,
    KafkaEventConsumer,
    KafkaEventPublisher,
    ensure_kafka_topics,
)
from ragforge.domain.enums import OutboxEventStatus
from ragforge.domain.exceptions import EventTransportUnavailableError
from ragforge.domain.models import EventEnvelope, OutboxEventRecord
from ragforge.ports.messaging import BaseEventPublisher
from ragforge.services.outbox_publisher import OutboxPublisher
from tests.integration.test_m1_2_hardening_integration import TOPIC, _Collector, _Env, env

pytestmark = pytest.mark.integration

__all__ = ["env"]  # the shared live fixture


async def _drain(e: _Env) -> None:
    """Publish (to a throwaway collector) anything claimable left by other suites."""
    drain = OutboxPublisher(e.uow, _Collector(), topic=TOPIC, worker_id="m18-predrain")
    while await drain.publish_once():
        pass


async def _ingest(e: _Env, tenant: UUID, collection: UUID, count: int, tag: str) -> None:
    for i in range(count):
        await e.ingest_doc(tenant, collection, f"docs/{tag}-{i}.md", f"{tag} document {i}")


async def _claim(e: _Env, worker: str, limit: int, *, fair: bool) -> list[OutboxEventRecord]:
    now = datetime.now(UTC)
    async with e.uow() as uow:
        rows = await uow.outbox.claim_pending(
            worker_id=worker,
            limit=limit,
            lease_until=now + timedelta(seconds=30),
            now=now,
            fair=fair,
        )
        await uow.commit()
    return rows


async def _release(e: _Env, rows: list[OutboxEventRecord], worker: str) -> int:
    async with e.uow() as uow:
        n = await uow.outbox.release_claims(
            [r.envelope.event_id for r in rows], worker, "test release", datetime.now(UTC)
        )
        await uow.commit()
    return n


async def _outbox_rows(e: _Env, tenants: list[UUID]) -> list[Any]:
    async with e.session_factory() as session:
        result = await session.execute(
            text(
                "SELECT tenant_id, sequence_id, status, attempts, locked_by FROM outbox_events "
                "WHERE tenant_id = ANY(:t) ORDER BY sequence_id"
            ),
            {"t": tenants},
        )
        return list(result.all())


@pytest.mark.asyncio
async def test_fair_claim_round_robins_tenants_and_keeps_each_tenants_order(env: _Env) -> None:
    await _drain(env)
    heavy, light_a, light_b = uuid4(), uuid4(), uuid4()
    await _ingest(env, heavy, uuid4(), 12, "heavy")  # queued first: FIFO would starve the rest
    await _ingest(env, light_a, uuid4(), 2, "la")
    await _ingest(env, light_b, uuid4(), 2, "lb")
    tenants = [heavy, light_a, light_b]

    fifo = await _claim(env, "m18-fifo", 6, fair=False)
    assert {r.envelope.tenant_id for r in fifo} == {heavy}
    assert await _release(env, fifo, "m18-fifo") == 6

    fair = await _claim(env, "m18-fair", 6, fair=True)
    assert Counter(r.envelope.tenant_id for r in fair) == {heavy: 2, light_a: 2, light_b: 2}
    by_tenant: dict[UUID, list[int]] = {}
    for r in fair:
        by_tenant.setdefault(r.envelope.tenant_id, []).append(r.sequence_id)  # type: ignore[arg-type]
    rows = await _outbox_rows(env, tenants)
    oldest = {t: sorted(s for tt, s, *_ in rows if tt == t)[:2] for t in tenants}
    assert by_tenant == oldest  # each tenant's OLDEST events, in order
    assert await _release(env, fair, "m18-fair") == 6
    assert all(row.attempts == 0 for row in await _outbox_rows(env, tenants))
    await _drain(env)


@pytest.mark.asyncio
async def test_concurrent_fair_claims_never_overlap_and_skip_locked_rows(env: _Env) -> None:
    await _drain(env)
    tenants = [uuid4() for _ in range(3)]
    for i, t in enumerate(tenants):
        await _ingest(env, t, uuid4(), 4, f"cc{i}")
    now = datetime.now(UTC)
    lease = now + timedelta(seconds=30)
    async with env.uow() as first:  # holds its row locks, uncommitted
        a = await first.outbox.claim_pending(
            worker_id="m18-a", limit=3, lease_until=lease, now=now, fair=True
        )
        async with env.uow() as second:
            b = await second.outbox.claim_pending(
                worker_id="m18-b", limit=6, lease_until=lease, now=now, fair=True
            )
            await second.commit()
        await first.commit()
    ids_a = {r.envelope.event_id for r in a}
    ids_b = {r.envelope.event_id for r in b}
    assert len(ids_a) == 3 and len(ids_b) == 6, "locked rows are replaced, not lost"
    assert not ids_a & ids_b
    # The first claimer took every tenant's oldest event, the second the next ranks.
    assert Counter(r.envelope.tenant_id for r in a) == dict.fromkeys(tenants, 1)
    assert Counter(r.envelope.tenant_id for r in b) == dict.fromkeys(tenants, 2)
    await _release(env, a, "m18-a")
    await _release(env, b, "m18-b")
    await _drain(env)


@pytest.mark.asyncio
async def test_release_is_fenced_to_the_claim_owner(env: _Env) -> None:
    await _drain(env)
    tenant = uuid4()
    await _ingest(env, tenant, uuid4(), 2, "fence")
    rows = await _claim(env, "m18-owner", 2, fair=True)
    assert await _release(env, rows, "m18-intruder") == 0
    state = await _outbox_rows(env, [tenant])
    assert {s.status for s in state} == {OutboxEventStatus.PROCESSING.value}
    assert {s.attempts for s in state} == {1}
    assert await _release(env, rows, "m18-owner") == 2
    assert await _release(env, rows, "m18-owner") == 0  # idempotent: nothing left to release
    state = await _outbox_rows(env, [tenant])
    assert {(s.status, s.attempts, s.locked_by) for s in state} == {("pending", 0, None)}
    await _drain(env)


class _SwitchableTransport(BaseEventPublisher):
    def __init__(self) -> None:
        self.up = False
        self.events: list[EventEnvelope] = []

    async def start(self) -> None:
        return None

    async def publish(self, topic: str, event: EventEnvelope) -> None:
        if not self.up:
            raise KafkaBrokerUnavailableError("injected broker outage")
        if topic == TOPIC:
            self.events.append(event)

    async def stop(self) -> None:
        return None


@pytest.mark.asyncio
async def test_prolonged_outage_then_recovery_indexes_everything_exactly_once(env: _Env) -> None:
    await _drain(env)
    tenants = [uuid4(), uuid4()]
    for i, t in enumerate(tenants):
        await _ingest(env, t, uuid4(), 3, f"out{i}")
    transport = _SwitchableTransport()
    pub = OutboxPublisher(env.uow, transport, topic=TOPIC, worker_id="m18-outage", batch_size=4)

    for _ in range(12):  # more than twice the 5-attempt budget
        with pytest.raises(EventTransportUnavailableError):
            await pub.publish_once()
    state = await _outbox_rows(env, tenants)
    assert len(state) == 6
    assert {(s.status, s.attempts, s.locked_by) for s in state} == {("pending", 0, None)}

    transport.up = True
    while await pub.publish_once():
        pass
    mine = [e for e in transport.events if e.tenant_id in tenants]
    assert len(mine) == 6 and len({e.event_id for e in mine}) == 6
    await env.deliver(mine)
    async with env.session_factory() as session:
        active = (
            await session.execute(
                text(
                    "SELECT d.tenant_id, count(*) FROM documents d JOIN document_versions v "
                    "ON v.id = d.current_version_id WHERE d.tenant_id = ANY(:t) "
                    "AND v.status = 'active' GROUP BY d.tenant_id"
                ),
                {"t": tenants},
            )
        ).all()
    assert dict(active) == dict.fromkeys(tenants, 3)  # every document serving, nothing lost
    assert {s.status for s in await _outbox_rows(env, tenants)} == {"completed"}


@pytest.mark.asyncio
async def test_bulk_replay_requeues_dead_letters_in_bounded_resumable_batches(env: _Env) -> None:
    await _drain(env)
    target, other = uuid4(), uuid4()
    await _ingest(env, target, uuid4(), 5, "dl")
    await _ingest(env, other, uuid4(), 2, "dlo")
    await _drain(env)
    async with env.session_factory() as session:
        await session.execute(
            text(
                "UPDATE outbox_events SET status='dead_letter', attempts=max_attempts, "
                "last_error='injected' WHERE tenant_id = ANY(:t)"
            ),
            {"t": [target, other]},
        )
        await session.commit()

    first = await env.ingest.replay_dead_letters(tenant_id=target, batch_size=2, max_events=3)
    assert (first["replayed"], first["batches"], first["reached_max_events"]) == (3, 2, True)
    rest = await env.ingest.replay_dead_letters(tenant_id=target, batch_size=2)
    assert rest["replayed"] == 2 and rest["cursor"] > first["cursor"]
    assert (await env.ingest.replay_dead_letters(tenant_id=target))["replayed"] == 0

    rows = await _outbox_rows(env, [target, other])
    assert {(r.status, r.attempts) for r in rows if r.tenant_id == target} == {("pending", 0)}
    assert {r.status for r in rows if r.tenant_id == other} == {"dead_letter"}

    collector = _Collector()
    pub = OutboxPublisher(env.uow, collector, topic=TOPIC, worker_id="m18-replay")
    while await pub.publish_once():
        pass
    assert len([e for e in collector.events if e.tenant_id == target]) == 5
    # Leave nothing dead-lettered behind for suites that count dead letters.
    await env.ingest.replay_dead_letters(tenant_id=other)
    await _drain(env)


def _kafka_bootstrap() -> str:
    return os.environ.get("RAGFORGE_TEST_KAFKA_BOOTSTRAP_SERVERS", "localhost:19092")


@pytest.mark.asyncio
async def test_backlog_probe_reports_published_but_uncommitted_events() -> None:
    bootstrap = _kafka_bootstrap()
    run = uuid4().hex[:8]
    topic, group = f"ragforge.it.m18.backlog.{run}", f"it-m18-backlog-{run}"
    try:
        await asyncio.wait_for(
            ensure_kafka_topics(bootstrap, [topic], num_partitions=2, client_id=f"it-{run}"),
            timeout=20,
        )
    except Exception as exc:
        pytest.skip(f"Kafka unavailable at {bootstrap}: {exc}")
    probe = KafkaConsumerGroupBacklogProbe(bootstrap, topic=topic, group_id=group)
    consumer = KafkaEventConsumer(bootstrap, topics=[topic], group_id=group)
    publisher = KafkaEventPublisher(bootstrap, client_id=f"it-m18-{run}")
    try:
        assert await probe.backlog() == 0
        await publisher.start()
        tenant, collection = uuid4(), uuid4()
        for i in range(5):
            doc = uuid4()
            await publisher.publish(
                topic,
                EventEnvelope(
                    event_type="upsert_version_chunks",
                    aggregate_type="document",
                    aggregate_id=doc,
                    tenant_id=tenant,
                    collection_id=collection,
                    collection_generation=1,
                    generation=1,
                    idempotency_key=f"doc:{doc}:{i}",
                ),
            )
        assert await probe.backlog() == 5  # never-committed group counts from the start

        await consumer.start()
        seen: list[Any] = []
        for _ in range(40):
            seen.extend(await consumer.poll_batch(timeout_ms=500, max_records=5))
            if len(seen) >= 5:
                break
        assert len(seen) == 5
        by_partition: dict[int, list[Any]] = {}
        for ev in seen:
            by_partition.setdefault(ev.partition, []).append(ev)
        # Commit everything on one partition only.
        part, events = max(by_partition.items(), key=lambda kv: len(kv[1]))
        await consumer.commit(events)
        assert await probe.backlog() == 5 - len(events)
        await consumer.commit(seen)
        assert await probe.backlog() == 0
    finally:
        await publisher.stop()
        await consumer.stop()
        await probe.stop()
        admin = AIOKafkaAdminClient(bootstrap_servers=bootstrap, client_id=f"it-del-{run}")
        try:
            await admin.start()
            await admin.delete_topics([topic])
            await admin.delete_consumer_groups([group])
        except Exception:  # noqa: BLE001 - best effort cleanup of private resources
            pass
        finally:
            await admin.close()
