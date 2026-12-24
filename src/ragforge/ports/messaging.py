from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

from ragforge.domain.models import EventEnvelope


@dataclass(frozen=True)
class ConsumedEvent:
    """Envelope decoded from an event stream transport alongside commit coordinates."""

    envelope: EventEnvelope
    topic: str
    partition: int
    offset: int
    raw_key: str | None = None
    headers: dict[str, str] = field(default_factory=dict)


class BaseEventPublisher(ABC):
    """Asynchronous port for publishing domain EventEnvelopes to an event transport."""

    @abstractmethod
    async def start(self) -> None:
        """Initialize transport connections and resources."""

    @abstractmethod
    async def publish(self, topic: str, event: EventEnvelope) -> None:
        """Publish an event envelope and await broker durability acknowledgement."""

    @abstractmethod
    async def stop(self) -> None:
        """Flush buffered messages and close transport connections."""


class BaseBacklogProbe(ABC):
    """Port reporting how many published events the indexing consumers have not processed.

    Used for admission control (M1.8): the outbox publisher hands no more than a bounded
    number of events to the transport, so the backlog waits in PostgreSQL, where it can be
    scheduled fairly across tenants, instead of in a FIFO broker log.
    """

    async def start(self) -> None:  # noqa: B027 - optional hook
        """Open connections (optional)."""

    @abstractmethod
    async def backlog(self) -> int | None:
        """Published-but-unprocessed event count, or None when it cannot be determined."""

    async def stop(self) -> None:  # noqa: B027 - optional hook
        """Close connections (optional)."""


class BaseEventConsumer(ABC):
    """Asynchronous port for consuming events with explicit manual offset commits."""

    @abstractmethod
    async def start(self) -> None:
        """Subscribe and join consumer group without committing offsets eagerly."""

    @abstractmethod
    async def poll_batch(
        self,
        timeout_ms: int = 500,
        max_records: int = 32,
    ) -> list[ConsumedEvent]:
        """Fetch a batch of unacknowledged events ordered within each partition."""

    @abstractmethod
    async def commit(self, events: Sequence[ConsumedEvent]) -> None:
        """Manually commit offsets after events have been durably handled."""

    async def rewind_uncommitted(self) -> None:
        """Reposition to the first delivered-but-uncommitted record of each partition.

        Called after a processing failure so the next poll redelivers instead of skipping
        records the consumer's in-memory position already moved past. Transports whose
        position is the committed offset may keep this default no-op.
        """
        return None

    @abstractmethod
    async def consumer_lag(self) -> dict[str, int]:
        """Return per-partition consumer lag estimates for assigned partitions."""

    @abstractmethod
    async def stop(self) -> None:
        """Leave consumer group cleanly and close underlying transport connections."""
