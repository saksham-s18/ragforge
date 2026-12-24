"""Ports for versioned embedding spaces, generation bindings and space migrations."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from ragforge.domain.enums import EmbeddingMigrationStatus
from ragforge.domain.models import EmbeddingMigrationRecord, EmbeddingSpaceRecord
from ragforge.ports.embeddings import BaseEmbeddingProvider
from ragforge.ports.vector_store import BaseVectorStore


class BaseEmbeddingSpaceRepository(ABC):
    """Registry of embedding spaces and the immutable generation -> space bindings."""

    @abstractmethod
    async def get(
        self, space_id: UUID, *, lock: Literal["share", "update"] | None = None
    ) -> EmbeddingSpaceRecord | None:
        """Return the space with this id, optionally row-locked until commit.

        ``share`` is taken by anything that starts referencing the space (migration start,
        adoption, provisioning); ``update`` by retirement, which then re-counts references.
        """

    @abstractmethod
    async def get_by_name(self, name: str) -> EmbeddingSpaceRecord | None:
        """Return the space with this unique name."""

    @abstractmethod
    async def list_spaces(self, *, include_retired: bool = True) -> list[EmbeddingSpaceRecord]:
        """List spaces ordered by creation time."""

    @abstractmethod
    async def insert(self, space: EmbeddingSpaceRecord) -> EmbeddingSpaceRecord:
        """Register a space.

        Raises:
            EmbeddingSpaceConflictError: name or Qdrant collection already registered.
        """

    @abstractmethod
    async def mark_retired(self, space_id: UUID, retired_at: datetime) -> bool:
        """Mark an active space retired. False if it was not active."""

    @abstractmethod
    async def bind_generation(
        self,
        tenant_id: UUID,
        collection_id: UUID,
        collection_generation: int,
        space_id: UUID,
    ) -> None:
        """Bind a collection generation to a space (idempotent, never re-bindable).

        Raises:
            EmbeddingSpaceCompatibilityError: the generation is bound to another space.
        """

    @abstractmethod
    async def get_generation_space(
        self,
        tenant_id: UUID,
        collection_id: UUID,
        collection_generation: int,
    ) -> EmbeddingSpaceRecord | None:
        """Space holding this generation's vectors; None for unbound (legacy) generations."""

    @abstractmethod
    async def list_collection_spaces(
        self, tenant_id: UUID, collection_id: UUID
    ) -> dict[int, EmbeddingSpaceRecord]:
        """All generation bindings of one collection, keyed by collection generation."""

    @abstractmethod
    async def set_collection_space(
        self, tenant_id: UUID, collection_id: UUID, space: EmbeddingSpaceRecord | None
    ) -> None:
        """Point a collection's serving metadata at ``space`` (None: unbind)."""

    @abstractmethod
    async def count_live_references(self, space_id: UUID) -> dict[str, int]:
        """Collections served by, and open migrations involving, this space."""


class BaseEmbeddingMigrationRepository(ABC):
    """Durable embedding-space migration records."""

    @abstractmethod
    async def insert(self, migration: EmbeddingMigrationRecord) -> EmbeddingMigrationRecord:
        """Create a migration.

        Raises:
            EmbeddingMigrationConflictError: the collection already has an open migration.
        """

    @abstractmethod
    async def get(
        self, migration_id: UUID, *, for_update: bool = False
    ) -> EmbeddingMigrationRecord | None:
        """Return the migration (optionally row-locked)."""

    @abstractmethod
    async def get_open(
        self, tenant_id: UUID, collection_id: UUID
    ) -> EmbeddingMigrationRecord | None:
        """Return the collection's unfinished migration, if any."""

    @abstractmethod
    async def list_migrations(
        self,
        *,
        tenant_id: UUID | None = None,
        collection_id: UUID | None = None,
        statuses: tuple[EmbeddingMigrationStatus, ...] | None = None,
    ) -> list[EmbeddingMigrationRecord]:
        """List migrations, newest first."""

    @abstractmethod
    async def update(self, migration_id: UUID, **fields: Any) -> EmbeddingMigrationRecord:
        """Update columns of one migration and return the new state."""

    @abstractmethod
    async def max_target_generation(self, tenant_id: UUID, collection_id: UUID) -> int:
        """Highest target generation ever allocated for the collection (0 if none)."""


@dataclass(frozen=True)
class EmbeddingSpaceRuntime:
    """A space together with the provider that embeds into it and the index storing it."""

    space: EmbeddingSpaceRecord
    provider: BaseEmbeddingProvider
    store: BaseVectorStore


class BaseEmbeddingSpaceRegistry(ABC):
    """Builds (and caches) the runtime components serving a registered embedding space."""

    @abstractmethod
    async def runtime(self, space: EmbeddingSpaceRecord) -> EmbeddingSpaceRuntime:
        """Return a verified runtime for ``space``.

        Implementations must refuse retired spaces, spaces whose stored fingerprint does
        not match their spec, providers whose dimension differs from the space, and
        indexes whose dimension or distance differs from the space.

        Raises:
            EmbeddingSpaceCompatibilityError, EmbeddingSpaceStateError
        """

    @abstractmethod
    async def drop_index(self, space: EmbeddingSpaceRecord) -> bool:
        """Delete the space's whole vector index (also for retired spaces); idempotent.

        Returns False when the index did not exist. Callers must have proven that nothing
        can still need the index.
        """

    @abstractmethod
    async def close(self) -> None:
        """Release clients owned by the registry."""
