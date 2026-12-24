"""Offline failure-injection regressions for the M1.2 hardening pass.

Each test pins one audited defect: Kafka offset safety around malformed records and
failures, durable dead-lettering before offset commit, loop survival across
infrastructure outages, graceful shutdown, and tenant-scoped API authorization.
"""

import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
from aiokafka import TopicPartition  # type: ignore[import-untyped]
from fastapi.testclient import TestClient
from pydantic import ValidationError

from ragforge.adapters.kafka.client import KafkaEventConsumer
from ragforge.api.app import create_app
from ragforge.api.dependencies import get_distributed_ingestion_service, reset_dependencies
from ragforge.core.config import Settings
from ragforge.core.metrics import PipelineMetrics
from ragforge.domain.enums import IndexingJobStatus, IndexingJobType
from ragforge.domain.exceptions import ConfigurationError
from ragforge.domain.models import EventEnvelope, IndexingJobRecord
from ragforge.ports.messaging import BaseEventConsumer, BaseEventPublisher, ConsumedEvent
from ragforge.services.distributed_ingestion import DistributedIngestReceipt
from ragforge.services.indexing_worker import (
    DeadLetterUnavailableError,
    DistributedIndexingWorker,
)
from ragforge.services.outbox_publisher import OutboxPublisher

TOPIC = "ragforge.indexing.events.v1"


def _envelope(event_type: str = "unsupported_event") -> EventEnvelope:
    return EventEnvelope(
        event_type=event_type,
        aggregate_type="document",
        aggregate_id=uuid4(),
        tenant_id=uuid4(),
        collection_id=uuid4(),
        collection_generation=1,
        generation=1,
        idempotency_key=f"k:{uuid4()}",
    )


# --------------------------------------------------------------------------------------
# Kafka consumer: offsets around malformed records and rewind after failure
# --------------------------------------------------------------------------------------


class _FakeAIOKafka:
    """Minimal aiokafka consumer: one partition log with a fetch position."""

    def __init__(self, log: list[bytes], tp: TopicPartition, max_records: int = 10) -> None:
        self.log = log
        self.tp = tp
        self.position = 0
        self.max_records = max_records
        self.commits: list[dict[TopicPartition, int]] = []
        self.seeks: list[tuple[TopicPartition, int]] = []

    async def getmany(self, timeout_ms: int, max_records: int) -> dict[Any, list[Any]]:
        recs = [
            SimpleNamespace(offset=i, key=b"k", value=self.log[i], headers=())
            for i in range(self.position, min(len(self.log), self.position + max_records))
        ]
        if not recs:
            return {}
        self.position = recs[-1].offset + 1
        return {self.tp: recs}

    async def commit(self, offsets: dict[TopicPartition, int]) -> None:
        self.commits.append(dict(offsets))

    def seek(self, tp: TopicPartition, offset: int) -> None:
        self.seeks.append((tp, offset))
        self.position = offset

    def assignment(self) -> set[TopicPartition]:
        return {self.tp}

    async def stop(self) -> None:
        return None


def _consumer_with_log(log: list[bytes]) -> tuple[KafkaEventConsumer, _FakeAIOKafka, list[int]]:
    tp = TopicPartition(TOPIC, 0)
    fake = _FakeAIOKafka(log, tp)
    poisoned: list[int] = []

    async def _on_malformed(_t: str, _p: int, offset: int, _raw: bytes, _err: str) -> None:
        poisoned.append(offset)

    consumer = KafkaEventConsumer("unused:9092", topics=[TOPIC], group_id="g")
    consumer._on_malformed_record = _on_malformed
    consumer._consumer = fake
    return consumer, fake, poisoned


class TestKafkaConsumerOffsetSafety:
    @pytest.mark.asyncio
    async def test_malformed_record_never_commits_past_unprocessed_valid_records(self) -> None:
        valid_a = _envelope().model_dump_json().encode()
        valid_b = _envelope().model_dump_json().encode()
        consumer, fake, poisoned = _consumer_with_log([valid_a, b"{not json", valid_b])

        first = await consumer.poll_batch()
        # Only the record BEFORE the poison is handed out; nothing committed yet, and the
        # fetch position is parked on the poison record.
        assert [e.offset for e in first] == [0]
        assert fake.commits == []
        assert poisoned == []
        assert fake.position == 1

        # Crash simulation: offset 0 is never committed. A broken implementation would
        # already have committed offset 2 here, losing record 0 on restart.
        await consumer.commit(first)
        assert fake.commits == [{fake.tp: 1}]

        second = await consumer.poll_batch()
        assert poisoned == [1]
        assert fake.commits[-1] == {fake.tp: 2}
        assert [e.offset for e in second] == [2]

    @pytest.mark.asyncio
    async def test_rewind_redelivers_uncommitted_records_after_failure(self) -> None:
        log = [_envelope().model_dump_json().encode() for _ in range(4)]
        consumer, fake, _ = _consumer_with_log(log)

        batch = await consumer.poll_batch()
        assert [e.offset for e in batch] == [0, 1, 2, 3]
        await consumer.commit(batch[:1])  # record 1 failed mid-batch

        await consumer.rewind_uncommitted()
        assert fake.seeks[-1] == (fake.tp, 1)
        redelivered = await consumer.poll_batch()
        assert [e.offset for e in redelivered] == [1, 2, 3]


# --------------------------------------------------------------------------------------
# Worker: durable dead-lettering gates offset commit; loop survives outages
# --------------------------------------------------------------------------------------


class _Consumer(BaseEventConsumer):
    def __init__(self, batches: list[list[ConsumedEvent]]) -> None:
        self.batches = batches
        self.committed: list[ConsumedEvent] = []
        self.rewinds = 0

    async def start(self) -> None:
        return None

    async def poll_batch(self, timeout_ms: int = 500, max_records: int = 32) -> list[ConsumedEvent]:
        return self.batches.pop(0) if self.batches else []

    async def commit(self, events: Sequence[ConsumedEvent]) -> None:
        self.committed.extend(events)

    async def rewind_uncommitted(self) -> None:
        self.rewinds += 1

    async def consumer_lag(self) -> dict[str, int]:
        return {}

    async def stop(self) -> None:
        return None


class _Publisher(BaseEventPublisher):
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.published: list[tuple[str, EventEnvelope]] = []

    async def start(self) -> None:
        return None

    async def publish(self, topic: str, event: EventEnvelope) -> None:
        if self.fail:
            raise RuntimeError("simulated Kafka DLQ outage")
        self.published.append((topic, event))

    async def stop(self) -> None:
        return None


class _Outbox:
    def __init__(self, *, fail: bool = False, known: bool = True) -> None:
        self.fail = fail
        self.known = known
        self.dead: list[UUID] = []

    async def mark_consumer_dead_letter(
        self, tenant_id: UUID, event_id: UUID, error_message: str, failed_at: datetime
    ) -> bool:
        if self.fail:
            raise RuntimeError("simulated PostgreSQL outage")
        if self.known:
            self.dead.append(event_id)
        return self.known


class _UoW:
    def __init__(self, outbox: _Outbox) -> None:
        self.outbox = outbox
        self.session = object()

    async def __aenter__(self) -> "_UoW":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def commit(self) -> None:
        return None


def _worker(
    consumer: _Consumer, outbox: _Outbox, dlq: _Publisher | None
) -> DistributedIndexingWorker:
    return DistributedIndexingWorker(
        lambda: _UoW(outbox),  # type: ignore[arg-type,return-value]
        consumer,
        SimpleNamespace(),  # type: ignore[arg-type]
        SimpleNamespace(dimension=8),  # type: ignore[arg-type]
        dlq_publisher=dlq,
        retry_base_seconds=0.01,
        retry_max_seconds=0.02,
        metrics=PipelineMetrics(),
    )


def _consumed(offset: int) -> ConsumedEvent:
    return ConsumedEvent(envelope=_envelope(), topic=TOPIC, partition=0, offset=offset)


class TestWorkerDeadLetterDurability:
    @pytest.mark.asyncio
    async def test_offset_not_committed_when_no_dead_letter_sink_accepts(self) -> None:
        ev = _consumed(0)
        consumer = _Consumer([[ev]])
        worker = _worker(consumer, _Outbox(fail=True), _Publisher(fail=True))

        with pytest.raises(DeadLetterUnavailableError):
            await worker.process_once()
        assert consumer.committed == []

    @pytest.mark.asyncio
    async def test_postgres_dead_letter_alone_is_sufficient_to_commit(self) -> None:
        ev = _consumed(0)
        consumer = _Consumer([[ev]])
        outbox = _Outbox()
        worker = _worker(consumer, outbox, dlq=None)

        assert await worker.process_once() == 1
        assert consumer.committed == [ev]
        assert outbox.dead == [ev.envelope.event_id]  # replayable via /outbox/{id}/replay

    @pytest.mark.asyncio
    async def test_unknown_outbox_event_without_dlq_topic_is_not_committed(self) -> None:
        # Not in the outbox (e.g. injected record) and no DLQ topic: nowhere durable.
        consumer = _Consumer([[_consumed(0)]])
        worker = _worker(consumer, _Outbox(known=False), dlq=None)
        with pytest.raises(DeadLetterUnavailableError):
            await worker.process_once()
        assert consumer.committed == []

    @pytest.mark.asyncio
    async def test_run_loop_rewinds_and_survives_outage_then_recovers(self) -> None:
        ev = _consumed(0)
        consumer = _Consumer([[ev], [ev]])  # redelivered after rewind
        outbox = _Outbox(fail=True)
        dlq = _Publisher(fail=True)
        worker = _worker(consumer, outbox, dlq)
        stop = asyncio.Event()

        original = worker.process_once
        calls = 0

        async def _process_once(stop_event: asyncio.Event | None = None) -> int:
            nonlocal calls
            calls += 1
            if calls == 2:
                outbox.fail = False  # PostgreSQL comes back
            try:
                return await original(stop_event)
            finally:
                if calls >= 2:
                    stop.set()

        worker.process_once = _process_once  # type: ignore[method-assign]
        await asyncio.wait_for(worker.run(stop), timeout=5)

        assert consumer.rewinds == 1
        assert consumer.committed == [ev]
        assert outbox.dead == [ev.envelope.event_id]

    @pytest.mark.asyncio
    async def test_graceful_shutdown_leaves_rest_of_batch_uncommitted(self) -> None:
        evs = [_consumed(i) for i in range(3)]
        consumer = _Consumer([evs])
        stop = asyncio.Event()
        outbox = _Outbox()

        class _StopAfterFirst(_Outbox):
            async def mark_consumer_dead_letter(self, *a: Any, **kw: Any) -> bool:
                stop.set()
                return await outbox.mark_consumer_dead_letter(*a, **kw)

        worker = _worker(consumer, _StopAfterFirst(), dlq=None)
        assert await worker.process_once(stop) == 1
        assert consumer.committed == [evs[0]]
        assert consumer.rewinds == 1


class TestOutboxPublisherLoopResilience:
    @pytest.mark.asyncio
    async def test_publisher_loop_survives_database_outage(self) -> None:
        stop = asyncio.Event()
        publisher = OutboxPublisher(
            lambda: None,  # type: ignore[arg-type,return-value]
            _Publisher(),
            poll_interval_seconds=0.01,
            retry_base_seconds=0.01,
            retry_max_seconds=0.02,
        )
        calls = 0

        async def _flaky_publish_once() -> int:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise ConnectionError("simulated PostgreSQL outage")
            stop.set()
            return 0

        publisher.publish_once = _flaky_publish_once  # type: ignore[method-assign]
        await asyncio.wait_for(publisher.run(stop), timeout=5)
        assert calls == 2


# --------------------------------------------------------------------------------------
# Tenant-scoped API authorization
# --------------------------------------------------------------------------------------


class _Service:
    def __init__(self) -> None:
        self.calls: list[tuple[str, UUID]] = []

    async def ingest_text_document(self, **kwargs: Any) -> DistributedIngestReceipt:
        self.calls.append(("ingest", kwargs["tenant_id"]))
        return DistributedIngestReceipt(
            job_id=uuid4(),
            document_id=uuid4(),
            version_id=uuid4(),
            collection_generation=1,
            document_generation=1,
            event_id=uuid4(),
            correlation_id=uuid4(),
            status="pending",
            chunk_count=1,
        )

    async def delete_document(self, **kwargs: Any) -> DistributedIngestReceipt:
        self.calls.append(("delete", kwargs["tenant_id"]))
        return await self.ingest_text_document(tenant_id=kwargs["tenant_id"])

    async def get_job_status(self, tenant_id: UUID, job_id: UUID) -> IndexingJobRecord:
        self.calls.append(("job", tenant_id))
        return IndexingJobRecord(
            id=job_id,
            tenant_id=tenant_id,
            collection_id=uuid4(),
            job_type=IndexingJobType.INDEX_PATH,
            status=IndexingJobStatus.PENDING,
            created_at=datetime.now(UTC),
        )

    async def replay_dead_letter(self, tenant_id: UUID, event_id: UUID) -> bool:
        self.calls.append(("replay", tenant_id))
        return True


TENANT_A = uuid4()
TENANT_B = uuid4()


def _client(settings: Settings) -> tuple[TestClient, _Service]:
    reset_dependencies()
    svc = _Service()
    app = create_app(settings)
    app.dependency_overrides[get_distributed_ingestion_service] = lambda: svc
    return TestClient(app), svc


def _tenant_requests(tenant: UUID) -> list[tuple[str, str, dict[str, Any]]]:
    return [
        (
            "POST",
            "/api/v1/ingest",
            {"json": {"tenant_id": str(tenant), "source_path": "a.md", "content": "x"}},
        ),
        (
            "DELETE",
            f"/api/v1/ingest/documents/{uuid4()}",
            {"params": {"tenant_id": str(tenant), "collection_id": str(uuid4())}},
        ),
        ("GET", f"/api/v1/jobs/{uuid4()}", {"params": {"tenant_id": str(tenant)}}),
        ("POST", f"/api/v1/outbox/{uuid4()}/replay", {"params": {"tenant_id": str(tenant)}}),
    ]


class TestTenantAuthorization:
    def _keyed_settings(self, **overrides: Any) -> Settings:
        return Settings(
            tenant_api_keys={str(TENANT_A): "key-a", str(TENANT_B): "key-b"},
            embedding_provider="deterministic",
            **overrides,
        )

    def test_cross_tenant_and_anonymous_requests_are_rejected_before_service(self) -> None:
        client, svc = _client(self._keyed_settings())
        with client:
            for method, url, kw in _tenant_requests(TENANT_B):
                anon = client.request(method, url, **kw)
                assert anon.status_code == 401, (method, url)
                cross = client.request(method, url, headers={"X-API-Key": "key-a"}, **kw)
                assert cross.status_code == 403, (method, url)
                unknown = client.request(method, url, headers={"X-API-Key": "nope"}, **kw)
                assert unknown.status_code == 403, (method, url)
        assert svc.calls == []  # nothing reached the persistence layer

    def test_matching_tenant_key_is_authorized_on_every_endpoint(self) -> None:
        client, svc = _client(self._keyed_settings())
        with client:
            for method, url, kw in _tenant_requests(TENANT_B):
                res = client.request(method, url, headers={"X-API-Key": "key-b"}, **kw)
                assert res.status_code < 300, (method, url, res.text)
        assert [t for _, t in svc.calls] == [TENANT_B] * 5  # delete calls ingest stub too

    def test_production_without_keys_fails_closed(self) -> None:
        client, svc = _client(Settings(env="production", embedding_provider="deterministic"))
        # M1.4: startup itself refuses (lifespan) when no credential source exists ...
        with pytest.raises(ConfigurationError), client:
            pass
        # ... and should startup checks be bypassed, every request still fails closed.
        for method, url, kw in _tenant_requests(TENANT_A):
            assert client.request(method, url, **kw).status_code == 503, (method, url)
        assert svc.calls == []

    def test_invalid_tenant_key_configuration_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Settings(tenant_api_keys={"not-a-uuid": "k"})
        with pytest.raises(ValidationError):
            Settings(tenant_api_keys={str(TENANT_A): "  "})
