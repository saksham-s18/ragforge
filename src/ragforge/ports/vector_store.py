from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any
from uuid import UUID

from ragforge.domain.models import Chunk, RetrievedChunk, TenantScope


class BaseVectorStore(ABC):
    """Abstract port for vector storage and similarity retrieval."""

    @abstractmethod
    async def upsert(self, chunks: Sequence[Chunk]) -> None:
        """Store or update chunks with their vector representations."""

    @abstractmethod
    async def search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
        *,
        scope: TenantScope | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k nearest chunks matching the query vector and optional filters.

        Every search is partitioned; there is no unscoped mode:

        * ``scope`` given: only points of that tenant, collection, and collection
          generation are eligible.
        * ``scope`` omitted: only the legacy single-tenant partition (points that carry
          no tenant identity) is eligible. Tenant data is never reachable this way.

        ``filters`` may narrow results further but can never name partition keys.
        """

    @abstractmethod
    async def delete_by_document_id(self, document_id: UUID) -> None:
        """Delete all indexed chunks associated with a document ID."""

    @abstractmethod
    async def delete_by_chunk_id(self, chunk_id: UUID) -> bool:
        """Delete a single chunk by its ID. Returns True if deleted, False if not found."""

    @abstractmethod
    async def get_by_document_id(self, document_id: UUID) -> list[Chunk]:
        """Retrieve all indexed chunks associated with a document ID."""

    @abstractmethod
    async def count(self) -> int:
        """Return the total number of stored chunks/points."""

    @abstractmethod
    async def close(self) -> None:
        """Release underlying client connections or resources."""
