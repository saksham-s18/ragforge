"""Port for reading what is stored about a tenant's documents."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID


@dataclass(frozen=True)
class DocumentSummary:
    id: UUID
    source_path: str
    title: str
    mime_type: str
    status: str
    # False until the first version is indexed; an older version is served while a newer one
    # waits.
    searchable: bool
    chunk_count: int
    created_at: datetime
    updated_at: datetime
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkView:
    id: UUID
    index: int
    content: str
    token_count: int
    page_number: int | None
    section: str | None
    extra: dict[str, Any] = field(default_factory=dict)


class BaseDocumentCatalog(ABC):
    """Every method is confined to one tenant and one of its collections."""

    @abstractmethod
    async def list_documents(
        self, tenant_id: UUID, collection_id: UUID, *, limit: int, after: str | None = None
    ) -> list[DocumentSummary]:
        """Live documents ordered by source path, beginning after ``after``."""

    @abstractmethod
    async def get_document(
        self, tenant_id: UUID, collection_id: UUID, document_id: UUID
    ) -> DocumentSummary | None:
        """One live document, or None."""

    @abstractmethod
    async def list_chunks(
        self,
        tenant_id: UUID,
        collection_id: UUID,
        document_id: UUID,
        *,
        limit: int,
        offset: int = 0,
        kind: str | None = None,
        chunk_id: UUID | None = None,
    ) -> list[ChunkView]:
        """Chunks of the version that is served, in document order."""


__all__ = ["BaseDocumentCatalog", "ChunkView", "DocumentSummary"]
