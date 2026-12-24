import logging
import ssl
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from aiokafka import (  # type: ignore[import-untyped]
    AIOKafkaConsumer,
    AIOKafkaProducer,
    TopicPartition,
)
from aiokafka.admin import AIOKafkaAdminClient, NewTopic  # type: ignore[import-untyped]
from aiokafka.errors import (  # type: ignore[import-untyped]
    InvalidMessageError,
    KafkaError,
    MessageSizeTooLargeError,
    RecordListTooLargeError,
    TopicAlreadyExistsError,
)

from ragforge.core.config import Settings, unwrap_secret
from ragforge.domain.exceptions import (
    ConfigurationError,
    EventTransportUnavailableError,
    PersistenceError,
)
from ragforge.domain.models import EventEnvelope
from ragforge.ports.messaging import (
    BaseBacklogProbe,
    BaseEventConsumer,
    BaseEventPublisher,
    ConsumedEvent,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class KafkaSecurity:
    """Transport security shared by every Kafka client RAGForge opens."""

    protocol: str = "PLAINTEXT"
    sasl_mechanism: str = "SCRAM-SHA-512"
    username: str | None = None
    password: str | None = field(default=None, repr=False)
    ca_file: str | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> "KafkaSecurity":
        return cls(
            protocol=settings.kafka_security_protocol,
            sasl_mechanism=settings.kafka_sasl_mechanism,
            username=settings.kafka_sasl_username,
            password=unwrap_secret(settings.kafka_sasl_password),
            ca_file=settings.kafka_ssl_ca_file,
        )

    def client_kwargs(self) -> dict[str, Any]:
        """aiokafka keyword arguments. TLS always verifies certificate and host name."""
        kwargs: dict[str, Any] = {"security_protocol": self.protocol}
        if self.protocol.endswith("SSL"):
            try:
                kwargs["ssl_context"] = ssl.create_default_context(cafile=self.ca_file or None)
            except OSError as exc:
                raise ConfigurationError("RAGFORGE_KAFKA_SSL_CA_FILE could not be loaded.") from exc
        if self.protocol.startswith("SASL"):
            if not self.username or not self.password:
                raise ConfigurationError(
                    "Kafka SASL needs RAGFORGE_KAFKA_SASL_USERNAME and _PASSWORD."
                )
            kwargs["sasl_mechanism"] = self.sasl_mechanism
            kwargs["sasl_plain_username"] = self.username
            kwargs["sasl_plain_password"] = self.password
        return kwargs


_PLAINTEXT = KafkaSecurity()

# Time one polled batch may take before the group reassigns the consumer's partitions. The
# client default (5 minutes) is shorter than embedding a batch of large documents on CPU:
# the worker would lose its partitions, and the next one would start the same work again.
# Crashed workers are detected by the (much shorter) session timeout, not by this.
_MAX_POLL_INTERVAL_MS = 60 * 60 * 1000


class KafkaTransportError(PersistenceError):
    """Raised when publishing to or consuming from Kafka fails."""


class KafkaBrokerUnavailableError(KafkaTransportError, EventTransportUnavailableError):
    """Kafka is unreachable or not accepting writes; the event itself is not at fault."""


# Failures caused by the record itself: retrying it later cannot succeed, so these (and
# only these) spend the event's publish attempts. Every other failure (connection loss,
# timeouts, leader elections, metadata errors, authorization or topic misconfiguration)
# applies to every event alike and is treated as broker unavailability: the outbox keeps
# the event pending instead of dead-lettering healthy events during an outage.
_EVENT_SPECIFIC_KAFKA_ERRORS: tuple[type[BaseException], ...] = (
    MessageSizeTooLargeError,
    RecordListTooLargeError,
    InvalidMessageError,
)


def _classify_publish_failure(exc: BaseException, message: str) -> KafkaTransportError:
    if isinstance(exc, _EVENT_SPECIFIC_KAFKA_ERRORS):
        return KafkaTransportError(message)
    return KafkaBrokerUnavailableError(message)


async def ensure_kafka_topics(
    bootstrap_servers: str,
    topics: Sequence[str],
    *,
    num_partitions: int = 3,
    replication_factor: int = 1,
    client_id: str = "ragforge-admin",
    security: KafkaSecurity = _PLAINTEXT,
) -> None:
    """Create Kafka topics idempotently without failing if they already exist."""
    admin = AIOKafkaAdminClient(
        bootstrap_servers=bootstrap_servers, client_id=client_id, **security.client_kwargs()
    )
    try:
        await admin.start()
        new_topics = [
            NewTopic(
                name=topic,
                num_partitions=num_partitions,
                replication_factor=replication_factor,
            )
            for topic in topics
        ]
        try:
            await admin.create_topics(new_topics=new_topics)
        except TopicAlreadyExistsError:
            return
    except KafkaError as exc:
        raise KafkaTransportError(f"Failed ensuring Kafka topics ({type(exc).__name__}).") from exc
    finally:
        await admin.close()


class KafkaEventPublisher(BaseEventPublisher):
    """aiokafka producer guaranteeing broker acks='all' and partition-ordered keys."""

    def __init__(
        self,
        bootstrap_servers: str,
        *,
        client_id: str = "ragforge-publisher",
        security: KafkaSecurity = _PLAINTEXT,
    ) -> None:
        self._security = security
        self._bootstrap_servers = bootstrap_servers
        self._client_id = client_id
        self._producer: AIOKafkaProducer | None = None

    async def start(self) -> None:
        if self._producer is not None:
            return
        producer = AIOKafkaProducer(
            bootstrap_servers=self._bootstrap_servers,
            client_id=self._client_id,
            acks="all",
            enable_idempotence=True,
            **self._security.client_kwargs(),
        )
        try:
            await producer.start()
        except Exception as exc:
            # Leave no half-started producer behind so start() can simply be retried.
            try:
                await producer.stop()
            except Exception:  # noqa: BLE001 - best effort cleanup of a failed start
                pass
            raise KafkaBrokerUnavailableError(
                f"Kafka producer could not connect: {type(exc).__name__}"
            ) from exc
        self._producer = producer

    async def publish(self, topic: str, event: EventEnvelope) -> None:
        if self._producer is None:
            raise KafkaTransportError("KafkaEventPublisher is not started.")

        payload_bytes = event.model_dump_json().encode("utf-8")
        key_bytes = event.partition_key.encode("utf-8")
        headers: list[tuple[str, bytes]] = [
            ("event_id", str(event.event_id).encode("utf-8")),
            ("event_type", event.event_type.encode("utf-8")),
            ("schema_version", str(event.schema_version).encode("utf-8")),
            ("tenant_id", str(event.tenant_id).encode("utf-8")),
            ("collection_id", str(event.collection_id).encode("utf-8")),
            ("collection_generation", str(event.collection_generation).encode("utf-8")),
            ("document_generation", str(event.generation).encode("utf-8")),
            ("idempotency_key", event.idempotency_key.encode("utf-8")),
        ]
        if event.correlation_id is not None:
            headers.append(("correlation_id", str(event.correlation_id).encode("utf-8")))

        try:
            await self._producer.send_and_wait(
                topic=topic,
                key=key_bytes,
                value=payload_bytes,
                headers=headers,
            )
        except Exception as exc:
            raise _classify_publish_failure(
                exc,
                f"Failed to publish event {event.event_id} to Kafka topic '{topic}': "
                f"{type(exc).__name__}",
            ) from exc

    async def stop(self) -> None:
        if self._producer is not None:
            producer = self._producer
            self._producer = None
            await producer.stop()


class KafkaConsumerGroupBacklogProbe(BaseBacklogProbe):
    """Backlog of a consumer group on one topic: sum of (end offset - committed offset).

    Partitions the group never committed count from their beginning offset (consumers use
    ``auto_offset_reset='earliest'``). Read-only: it never joins the group or commits.
    """

    def __init__(
        self,
        bootstrap_servers: str,
        *,
        topic: str,
        group_id: str,
        client_id: str = "ragforge-backlog-probe",
        security: KafkaSecurity = _PLAINTEXT,
    ) -> None:
        self._security = security
        self._bootstrap_servers = bootstrap_servers
        self._topic = topic
        self._group_id = group_id
        self._client_id = client_id
        self._admin: AIOKafkaAdminClient | None = None
        self._consumer: AIOKafkaConsumer | None = None
        self._failing = False

    async def start(self) -> None:
        if self._admin is None:
            admin = AIOKafkaAdminClient(
                bootstrap_servers=self._bootstrap_servers,
                client_id=f"{self._client_id}-admin",
                **self._security.client_kwargs(),
            )
            await admin.start()
            self._admin = admin
        if self._consumer is None:
            consumer = AIOKafkaConsumer(
                bootstrap_servers=self._bootstrap_servers,
                client_id=self._client_id,
                group_id=None,
                enable_auto_commit=False,
                **self._security.client_kwargs(),
            )
            await consumer.start()
            self._consumer = consumer

    async def backlog(self) -> int | None:
        try:
            await self.start()
            assert self._admin is not None and self._consumer is not None
            # Fresh partition list on every call (the consumer's cached cluster metadata
            # only covers subscribed topics); an unknown topic has no backlog.
            described = await self._admin.describe_topics([self._topic])
            partitions = sorted(
                int(part["partition"])
                for entry in described
                if entry.get("topic") == self._topic and not entry.get("error_code")
                for part in entry.get("partitions", [])
            )
            tps = [TopicPartition(self._topic, p) for p in partitions]
            if not tps:
                return 0
            ends = await self._consumer.end_offsets(tps)
            begins = await self._consumer.beginning_offsets(tps)
            committed = await self._admin.list_consumer_group_offsets(self._group_id)
            total = 0
            for tp in tps:
                meta = committed.get(tp)
                position = meta.offset if meta is not None and meta.offset >= 0 else begins[tp]
                total += max(0, int(ends[tp]) - int(position))
            if self._failing:
                self._failing = False
                logger.warning("Kafka backlog probe recovered; admission control active again.")
            return total
        except Exception as exc:  # noqa: BLE001 - unknown backlog must not stop publishing
            # Logged once per failure streak (the publisher probes every cycle).
            log = logger.debug if self._failing else logger.warning
            log(
                "Kafka backlog probe failed (admission control suspended until it "
                "recovers): %s: %s",
                type(exc).__name__,
                exc,
            )
            self._failing = True
            await self.stop()
            return None

    async def stop(self) -> None:
        admin, consumer = self._admin, self._consumer
        self._admin = self._consumer = None
        for closer in (admin.close if admin else None, consumer.stop if consumer else None):
            if closer is None:
                continue
            try:
                await closer()
            except Exception:  # noqa: BLE001 - best effort
                pass


class KafkaEventConsumer(BaseEventConsumer):
    """aiokafka consumer enforcing manual offset commits after durable processing."""

    def __init__(
        self,
        bootstrap_servers: str,
        *,
        topics: Sequence[str],
        group_id: str,
        client_id: str = "ragforge-consumer",
        auto_offset_reset: str = "earliest",
        on_malformed_record: Callable[[str, int, int, bytes, str], Awaitable[None]] | None = None,
        security: KafkaSecurity = _PLAINTEXT,
    ) -> None:
        self._security = security
        self._bootstrap_servers = bootstrap_servers
        self._topics = list(topics)
        self._group_id = group_id
        self._client_id = client_id
        self._auto_offset_reset = auto_offset_reset
        self._on_malformed_record = on_malformed_record
        self._consumer: AIOKafkaConsumer | None = None
        # Per partition: offset of the first record handed out but not yet committed.
        self._rewind_points: dict[TopicPartition, int] = {}

    async def start(self) -> None:
        if self._consumer is not None:
            return
        consumer = AIOKafkaConsumer(
            *self._topics,
            bootstrap_servers=self._bootstrap_servers,
            group_id=self._group_id,
            client_id=self._client_id,
            enable_auto_commit=False,
            auto_offset_reset=self._auto_offset_reset,
            max_poll_interval_ms=_MAX_POLL_INTERVAL_MS,
            **self._security.client_kwargs(),
        )
        await consumer.start()
        self._consumer = consumer

    async def poll_batch(
        self,
        timeout_ms: int = 500,
        max_records: int = 32,
    ) -> list[ConsumedEvent]:
        if self._consumer is None:
            raise KafkaTransportError("KafkaEventConsumer is not started.")

        try:
            raw_batch: dict[TopicPartition, list[Any]] = await self._consumer.getmany(
                timeout_ms=timeout_ms,
                max_records=max_records,
            )
        except Exception as exc:
            raise KafkaTransportError(
                f"Kafka consumer poll_batch failed ({type(exc).__name__})."
            ) from exc

        events: list[ConsumedEvent] = []
        malformed_offsets: dict[TopicPartition, int] = {}

        for tp, records in raw_batch.items():
            valid_in_tp = False
            for rec in records:
                if tp not in self._rewind_points:
                    self._rewind_points[tp] = int(rec.offset)
                raw_key = rec.key.decode("utf-8", errors="replace") if rec.key else None
                headers = {
                    k: (v.decode("utf-8", errors="replace") if v is not None else "")
                    for k, v in (rec.headers or ())
                }
                try:
                    envelope = EventEnvelope.model_validate_json(rec.value)
                except Exception as exc:
                    if valid_in_tp or self._rewind_points[tp] < int(rec.offset):
                        # Committing past this record now would also acknowledge earlier
                        # records of this partition that are not processed yet. Hand out
                        # only what precedes it; it is re-fetched first on the next poll.
                        self._consumer.seek(tp, int(rec.offset))
                        break
                    logger.error(
                        "Invalid EventEnvelope on Kafka topic=%s partition=%d offset=%d: %s",
                        tp.topic,
                        tp.partition,
                        rec.offset,
                        exc,
                    )
                    if self._on_malformed_record is not None:
                        await self._on_malformed_record(
                            tp.topic,
                            tp.partition,
                            int(rec.offset),
                            bytes(rec.value or b""),
                            str(exc),
                        )
                        malformed_offsets[tp] = max(
                            malformed_offsets.get(tp, 0),
                            int(rec.offset) + 1,
                        )
                    else:
                        raise KafkaTransportError(
                            f"Malformed EventEnvelope at {tp.topic}:{tp.partition}@{rec.offset}"
                        ) from exc
                    continue

                valid_in_tp = True
                events.append(
                    ConsumedEvent(
                        envelope=envelope,
                        topic=tp.topic,
                        partition=tp.partition,
                        offset=int(rec.offset),
                        raw_key=raw_key,
                        headers=headers,
                    )
                )

        if malformed_offsets:
            await self._consumer.commit(malformed_offsets)
            for tp, next_offset in malformed_offsets.items():
                self._advance_rewind_point(tp, next_offset)

        return events

    def _advance_rewind_point(self, tp: TopicPartition, committed_next: int) -> None:
        position_hint = self._rewind_points.get(tp)
        if position_hint is None:
            return
        self._rewind_points[tp] = max(position_hint, committed_next)

    async def rewind_uncommitted(self) -> None:
        if self._consumer is None:
            self._rewind_points.clear()
            return
        assigned = set(self._consumer.assignment())
        for tp, offset in list(self._rewind_points.items()):
            if tp in assigned:
                self._consumer.seek(tp, offset)
        self._rewind_points.clear()

    async def commit(self, events: Sequence[ConsumedEvent]) -> None:
        if not events:
            return
        if self._consumer is None:
            raise KafkaTransportError("KafkaEventConsumer is not started.")

        offsets: dict[TopicPartition, int] = {}
        for ev in events:
            tp = TopicPartition(ev.topic, ev.partition)
            next_offset = ev.offset + 1
            if next_offset > offsets.get(tp, 0):
                offsets[tp] = next_offset
        try:
            await self._consumer.commit(offsets)
        except Exception as exc:
            raise KafkaTransportError(
                f"Kafka manual offset commit failed ({type(exc).__name__})."
            ) from exc
        for tp, next_offset in offsets.items():
            self._advance_rewind_point(tp, next_offset)

    async def consumer_lag(self) -> dict[str, int]:
        if self._consumer is None:
            return {}
        try:
            assigned = list(self._consumer.assignment())
            if not assigned:
                return {}
            end_offsets = await self._consumer.end_offsets(assigned)
            lag_map: dict[str, int] = {}
            for tp in assigned:
                pos = await self._consumer.position(tp)
                end = end_offsets.get(tp, pos)
                lag_map[f"{tp.topic}:{tp.partition}"] = max(0, int(end) - int(pos))
            return lag_map
        except Exception as exc:
            logger.warning("Failed to compute Kafka consumer lag: %s", exc)
            return {}

    async def stop(self) -> None:
        self._rewind_points.clear()
        if self._consumer is not None:
            consumer = self._consumer
            self._consumer = None
            await consumer.stop()
