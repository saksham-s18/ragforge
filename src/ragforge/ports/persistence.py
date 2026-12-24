from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import datetime
from types import TracebackType
from typing import Any
from uuid import UUID

from ragforge.domain.enums import DocumentLifecycleStatus, DocumentVersionStatus
from ragforge.domain.models import (
    DocumentVersionRecord,
    IndexingJobRecord,
    OutboxEventRecord,
    StoredChunkRecord,
    StoredDocumentRecord,
)
from ragforge.ports.credentials import BaseApiCredentialRepository
from ragforge.ports.embedding_spaces import (
    BaseEmbeddingMigrationRepository,
    BaseEmbeddingSpaceRepository,
)


class BaseDocumentRepository(ABC):
    """Asynchronous repository contract for authoritative stored document aggregates."""

    @abstractmethod
    async def get_by_id(
        self,
        tenant_id: UUID,
        collection_id: UUID,
        document_id: UUID,
    ) -> StoredDocumentRecord | None:
        """Retrieve a document record scoped by tenant and collection."""

    @abstractmethod
    async def get_by_source(
        self,
        tenant_id: UUID,
        collection_id: UUID,
        canonical_source_path: str,
    ) -> StoredDocumentRecord | None:
        """Retrieve a document record by its canonical source path within a collection."""

    @abstractmethod
    async def list_active(
        self,
        tenant_id: UUID,
        collection_id: UUID,
    ) -> list[StoredDocumentRecord]:
        """List non-deleted documents tracked within a tenant collection."""

    @abstractmethod
    async def upsert(self, document: StoredDocumentRecord) -> StoredDocumentRecord:
        """Persist or update a stored document record."""

    @abstractmethod
    async def mark_status(
        self,
        tenant_id: UUID,
        collection_id: UUID,
        document_id: UUID,
        status: DocumentLifecycleStatus,
        active_generation: int | None = None,
        current_version_id: UUID | None = None,
        expected_status: DocumentLifecycleStatus | None = None,
    ) -> bool:
        """Transition document lifecycle status atomically with optional guard.

        Returns True if the transition matched and updated the row.
        """

    @abstractmethod
    async def soft_delete(
        self,
        tenant_id: UUID,
        collection_id: UUID,
        document_id: UUID,
        deleted_at: datetime,
    ) -> bool:
        """Tombstone a document record as deleted. Returns True if updated."""


class BaseDocumentVersionRepository(ABC):
    """Asynchronous repository contract for immutable document version snapshots."""

    @abstractmethod
    async def get_by_id(
        self,
        tenant_id: UUID,
        version_id: UUID,
    ) -> DocumentVersionRecord | None:
        """Retrieve a document version snapshot by ID within a tenant."""

    @abstractmethod
    async def get_by_generation(
        self,
        tenant_id: UUID,
        document_id: UUID,
        generation: int,
    ) -> DocumentVersionRecord | None:
        """Retrieve a specific generation version for a document."""

    @abstractmethod
    async def create(self, version: DocumentVersionRecord) -> DocumentVersionRecord:
        """Persist a new immutable document version record."""

    @abstractmethod
    async def mark_status(
        self,
        tenant_id: UUID,
        version_id: UUID,
        status: DocumentVersionStatus,
        activated_at: datetime | None = None,
    ) -> bool:
        """Update lifecycle status of a document version. Returns True if updated."""

    @abstractmethod
    async def supersede_prior_versions(
        self,
        tenant_id: UUID,
        document_id: UUID,
        active_generation: int,
        *,
        collection_generation: int | None = None,
    ) -> int:
        """Mark older generations as superseded and return count updated."""


class BaseChunkRepository(ABC):
    """Asynchronous repository contract for authoritative chunk text and metadata."""

    @abstractmethod
    async def upsert_version_chunks(self, chunks: Sequence[StoredChunkRecord]) -> None:
        """Persist chunks belonging to a staged or active document version."""

    @abstractmethod
    async def list_by_version(
        self,
        tenant_id: UUID,
        version_id: UUID,
    ) -> list[StoredChunkRecord]:
        """List chunks belonging to a specific document version."""

    @abstractmethod
    async def list_active_by_document(
        self,
        tenant_id: UUID,
        collection_id: UUID,
        document_id: UUID,
        active_generation: int,
    ) -> list[StoredChunkRecord]:
        """List chunks matching a document's active generation."""

    @abstractmethod
    async def delete_stale_generations(
        self,
        tenant_id: UUID,
        document_id: UUID,
        active_generation: int,
    ) -> int:
        """Delete chunks from generations older than active_generation and return count deleted."""

    @abstractmethod
    async def count_active(
        self,
        tenant_id: UUID,
        collection_id: UUID,
    ) -> int:
        """Return count of active chunks stored for a tenant collection."""


class BaseIndexingJobRepository(ABC):
    """Asynchronous repository contract for persistent indexing job coordination."""

    @abstractmethod
    async def get_by_id(
        self,
        tenant_id: UUID,
        job_id: UUID,
    ) -> IndexingJobRecord | None:
        """Retrieve an indexing job record scoped by tenant."""

    @abstractmethod
    async def create(self, job: IndexingJobRecord) -> IndexingJobRecord:
        """Create and persist a pending indexing job."""

    @abstractmethod
    async def claim_next(
        self,
        worker_id: str,
        lease_until: datetime,
        now: datetime,
    ) -> IndexingJobRecord | None:
        """Atomically claim the next runnable job and assign a lease."""

    @abstractmethod
    async def mark_completed(
        self,
        job_id: UUID,
        worker_id: str,
        stats: dict[str, Any],
        completed_at: datetime,
    ) -> bool:
        """Mark a running indexing job completed if still leased by worker_id."""

    @abstractmethod
    async def mark_failed(
        self,
        job_id: UUID,
        worker_id: str,
        error_message: str,
        completed_at: datetime,
    ) -> bool:
        """Mark a running indexing job failed if still leased by worker_id."""

    @abstractmethod
    async def cancel(
        self,
        tenant_id: UUID,
        job_id: UUID,
        completed_at: datetime,
    ) -> bool:
        """Cancel a pending or running indexing job. Returns True if cancelled."""


class BaseOutboxRepository(ABC):
    """Asynchronous repository contract for transactional outbox event delivery."""

    @abstractmethod
    async def append(self, event: OutboxEventRecord) -> OutboxEventRecord:
        """Append an outbox event within the active persistence transaction."""

    @abstractmethod
    async def claim_pending(
        self,
        worker_id: str,
        limit: int,
        lease_until: datetime,
        now: datetime,
        fair: bool = False,
    ) -> list[OutboxEventRecord]:
        """Claim a batch of deliverable or lease-expired outbox events for processing.

        ``fair=False`` claims in global FIFO (sequence) order. ``fair=True`` interleaves
        tenants round-robin (each tenant's oldest event first, then each tenant's second
        oldest, ...), so one tenant's backlog cannot monopolize a batch; each tenant's own
        events are still claimed in sequence order.
        """

    @abstractmethod
    async def release_claims(
        self,
        event_ids: Sequence[UUID],
        worker_id: str,
        error_message: str,
        next_attempt_at: datetime,
    ) -> int:
        """Return events this worker claimed to pending WITHOUT spending an attempt.

        For failures that are not the events' fault (the transport is unavailable). Fenced
        on ``locked_by``: a claim another worker has since taken over is left alone.
        Returns the number of events released.
        """

    @abstractmethod
    async def mark_completed(
        self,
        event_id: UUID,
        worker_id: str,
        processed_at: datetime,
    ) -> bool:
        """Acknowledge an outbox event as delivered if still leased by worker_id."""

    @abstractmethod
    async def schedule_retry(
        self,
        event_id: UUID,
        worker_id: str,
        error_message: str,
        next_attempt_at: datetime,
    ) -> bool:
        """Return a leased outbox event to pending with incremented attempt backoff."""

    @abstractmethod
    async def mark_dead_letter(
        self,
        event_id: UUID,
        worker_id: str,
        error_message: str,
        processed_at: datetime,
    ) -> bool:
        """Transition a leased exhausted outbox event to dead_letter status."""

    @abstractmethod
    async def renew_lease(
        self,
        event_id: UUID,
        worker_id: str,
        lease_until: datetime,
    ) -> bool:
        """Extend the lease expiration timestamp for an in-flight event held by worker_id."""

    @abstractmethod
    async def get_by_id(
        self,
        tenant_id: UUID,
        event_id: UUID,
    ) -> OutboxEventRecord | None:
        """Retrieve an outbox event scoped by tenant_id and event_id."""

    @abstractmethod
    async def mark_consumer_dead_letter(
        self,
        tenant_id: UUID,
        event_id: UUID,
        error_message: str,
        failed_at: datetime,
    ) -> bool:
        """Record that a published event failed terminally in a consumer.

        Returns True when the event is durably recoverable from the outbox afterwards
        (dead-lettered now or earlier, or already re-queued), False if it is unknown.
        """

    @abstractmethod
    async def replay_dead_letter(
        self,
        tenant_id: UUID,
        event_id: UUID,
        now: datetime,
    ) -> bool:
        """Requeue a dead-lettered event to pending with reset attempt counter."""

    @abstractmethod
    async def replay_dead_letters(
        self,
        *,
        now: datetime,
        limit: int,
        tenant_id: UUID | None = None,
        after_sequence_id: int = 0,
    ) -> list[int]:
        """Requeue up to ``limit`` dead-lettered events in sequence order (bulk replay).

        Only events with ``sequence_id > after_sequence_id`` (and of ``tenant_id``, when
        given) are considered. Returns the requeued sequence ids, ascending; the last one is
        the cursor for the next batch.
        """


class BaseUnitOfWork(ABC):
    """Asynchronous Unit of Work coordinating atomic persistence across repositories."""

    @property
    @abstractmethod
    def documents(self) -> BaseDocumentRepository:
        """Document aggregate repository bound to the current transaction."""

    @property
    @abstractmethod
    def versions(self) -> BaseDocumentVersionRepository:
        """Document version repository bound to the current transaction."""

    @property
    @abstractmethod
    def chunks(self) -> BaseChunkRepository:
        """Chunk repository bound to the current transaction."""

    @property
    @abstractmethod
    def jobs(self) -> BaseIndexingJobRepository:
        """Indexing job repository bound to the current transaction."""

    @property
    @abstractmethod
    def outbox(self) -> BaseOutboxRepository:
        """Transactional outbox repository bound to the current transaction."""

    @property
    def credentials(self) -> BaseApiCredentialRepository:
        """API credential repository bound to the current transaction.

        Not abstract so units of work that never manage credentials need not implement it.
        """
        raise NotImplementedError(f"{type(self).__name__} does not provide API credentials.")

    @property
    def embedding_spaces(self) -> BaseEmbeddingSpaceRepository:
        """Embedding-space registry bound to the current transaction (optional)."""
        raise NotImplementedError(f"{type(self).__name__} does not provide embedding spaces.")

    @property
    def embedding_migrations(self) -> BaseEmbeddingMigrationRepository:
        """Embedding-migration repository bound to the current transaction (optional)."""
        raise NotImplementedError(f"{type(self).__name__} does not provide embedding migrations.")

    @abstractmethod
    async def __aenter__(self) -> "BaseUnitOfWork":
        """Enter the asynchronous transactional unit of work."""

    @abstractmethod
    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit the unit of work, automatically rolling back uncommitted transactions."""

    @abstractmethod
    async def commit(self) -> None:
        """Commit all staged repository mutations atomically."""

    @abstractmethod
    async def rollback(self) -> None:
        """Roll back all uncommitted repository mutations."""
