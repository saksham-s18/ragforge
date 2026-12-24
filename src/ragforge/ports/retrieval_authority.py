"""Port for the PostgreSQL-authoritative boundary of tenant-scoped retrieval."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from ragforge.domain.models import RetrievedChunk, TenantContext, TenantScope


class BaseTenantChunkAuthority(ABC):
    """Single source of truth for *what a tenant may retrieve*.

    The vector index is a rebuildable projection: it may briefly hold staged, superseded,
    or deleted generations. Every tenant-scoped result therefore passes through an
    implementation of this port, which answers from authoritative state only.
    """

    @abstractmethod
    async def resolve_scope(self, context: TenantContext) -> TenantScope:
        """Resolve the collection *within the authenticated tenant* into a search scope.

        Raises:
            TenantScopeError: The collection does not exist for this tenant (including
                when it belongs to another tenant) or is being deleted.
        """

    @abstractmethod
    async def authorize_candidates(
        self,
        scope: TenantScope,
        candidates: Sequence[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """Keep only candidates that are currently servable in ``scope``, in input order.

        Returned chunks are rebuilt from authoritative rows (content and citation
        metadata), so nothing from the vector payload is trusted. Candidates from other
        tenants, other collections, retired epochs, staged or superseded generations, or
        deleted documents are dropped.
        """

    @abstractmethod
    async def lexical_search(
        self,
        scope: TenantScope,
        query: str,
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Full-text search restricted to chunks currently servable in ``scope``."""
