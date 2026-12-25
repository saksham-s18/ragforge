"""Read-only view of stored documents and of the chunks that are served."""

from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragforge.adapters.postgres.exceptions import translate_postgres_error
from ragforge.adapters.postgres.models import ChunkORM, DocumentORM, DocumentVersionORM
from ragforge.ports.catalog import BaseDocumentCatalog, ChunkView, DocumentSummary


class PostgresDocumentCatalog(BaseDocumentCatalog):
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def _rows(self, statement: Any, operation: str) -> list[Any]:
        try:
            async with self._session_factory() as session:
                return list((await session.execute(statement)).all())
        except Exception as exc:
            raise translate_postgres_error(exc, operation=operation) from exc

    @staticmethod
    def _documents(tenant_id: UUID, collection_id: UUID) -> Any:
        return (
            select(DocumentORM, DocumentVersionORM.chunk_count)
            .outerjoin(
                DocumentVersionORM,
                (DocumentVersionORM.id == DocumentORM.current_version_id)
                & (DocumentVersionORM.tenant_id == DocumentORM.tenant_id),
            )
            .where(
                DocumentORM.tenant_id == tenant_id,
                DocumentORM.collection_id == collection_id,
                DocumentORM.deleted_at.is_(None),
            )
        )

    @staticmethod
    def _summary(document: DocumentORM, chunk_count: int | None) -> DocumentSummary:
        return DocumentSummary(
            id=document.id,
            source_path=document.canonical_source_path,
            title=document.title,
            mime_type=document.mime_type,
            status=document.status,
            searchable=document.current_version_id is not None,
            chunk_count=chunk_count or 0,
            created_at=document.created_at,
            updated_at=document.updated_at,
            metadata=dict(document.metadata_json or {}),
        )

    async def list_documents(
        self, tenant_id: UUID, collection_id: UUID, *, limit: int, after: str | None = None
    ) -> list[DocumentSummary]:
        statement = self._documents(tenant_id, collection_id)
        if after is not None:
            statement = statement.where(DocumentORM.canonical_source_path > after)
        statement = statement.order_by(DocumentORM.canonical_source_path).limit(limit)
        rows = await self._rows(statement, "catalog.list_documents")
        return [self._summary(document, count) for document, count in rows]

    async def get_document(
        self, tenant_id: UUID, collection_id: UUID, document_id: UUID
    ) -> DocumentSummary | None:
        statement = self._documents(tenant_id, collection_id).where(DocumentORM.id == document_id)
        rows = await self._rows(statement, "catalog.get_document")
        return self._summary(*rows[0]) if rows else None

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
        statement = (
            select(ChunkORM)
            .join(
                DocumentORM,
                (DocumentORM.current_version_id == ChunkORM.version_id)
                & (DocumentORM.id == ChunkORM.document_id)
                & (DocumentORM.tenant_id == ChunkORM.tenant_id),
            )
            .where(
                ChunkORM.tenant_id == tenant_id,
                ChunkORM.collection_id == collection_id,
                ChunkORM.document_id == document_id,
                DocumentORM.deleted_at.is_(None),
            )
            .order_by(ChunkORM.chunk_index)
            .offset(offset)
            .limit(limit)
        )
        if kind is not None:
            statement = statement.where(ChunkORM.extra["kind"].astext == kind)
        if chunk_id is not None:
            statement = statement.where(ChunkORM.id == chunk_id)
        return [
            ChunkView(
                id=chunk.id,
                index=chunk.chunk_index,
                content=chunk.content,
                token_count=chunk.token_count,
                page_number=chunk.page_number,
                section=chunk.section_header,
                extra=dict(chunk.extra or {}),
            )
            for (chunk,) in await self._rows(statement, "catalog.list_chunks")
        ]


__all__ = ["PostgresDocumentCatalog"]
