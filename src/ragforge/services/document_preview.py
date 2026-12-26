"""Extraction and chunking of a file without storing anything."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from ragforge.adapters.chunkers import StructureChunker
from ragforge.domain.models import Chunk, Document
from ragforge.extraction.formats import detect_format
from ragforge.extraction.model import ExtractedDocument
from ragforge.ports.extraction import Abandoned, BaseDocumentExtractor


@dataclass(frozen=True)
class DocumentPreview:
    title: str
    extracted: ExtractedDocument
    chunks: Sequence[Chunk]


async def preview_document(
    extractor: BaseDocumentExtractor,
    name: str,
    data: bytes,
    *,
    chunk_size: int,
    chunk_overlap: int,
    tenant_id: UUID | None = None,
    abandoned: Abandoned | None = None,
) -> DocumentPreview:
    """Run the same steps as an ingestion up to the point where it would be stored."""
    extracted = await extractor.extract(name, data, tenant_id=tenant_id, abandoned=abandoned)
    title = extracted.title or Path(name).name
    document = Document(
        title=title,
        source_type=detect_format(name, data),
        content_hash="",
        raw_content=extracted.text,
        layout=extracted.layout,
        file_path=name,
    )
    chunker = StructureChunker(chunk_size, chunk_overlap)
    chunks = await asyncio.to_thread(chunker.chunk, document)
    return DocumentPreview(title, extracted, chunks)


__all__ = ["DocumentPreview", "preview_document"]
