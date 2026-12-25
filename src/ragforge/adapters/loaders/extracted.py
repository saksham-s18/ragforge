"""Loader for files that are extracted: PDF, DOCX and HTML."""

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any
from uuid import UUID

from ragforge.adapters.loaders.base import generate_document_id_for_source
from ragforge.domain.enums import DocumentStatus, MimeType
from ragforge.domain.exceptions import DocumentNotFoundError, IngestionError
from ragforge.domain.models import Document
from ragforge.extraction.formats import EXTENSIONS, detect_format
from ragforge.ports.extraction import BaseDocumentExtractor
from ragforge.ports.loaders import BaseDocumentLoader


class ExtractedFileLoader(BaseDocumentLoader):
    """Documents with layout. Markdown and text files keep their own loaders."""

    extensions = frozenset(
        suffix
        for suffix, mime in EXTENSIONS.items()
        if mime in (MimeType.PDF, MimeType.DOCX, MimeType.HTML)
    )

    def __init__(self, extractor: BaseDocumentExtractor) -> None:
        self._extractor = extractor

    def fingerprint_payload(self) -> dict[str, Any]:
        return self._extractor.fingerprint_payload()

    async def load(self, source: str | Path, **kwargs: Any) -> Document:
        """Extract a local file.

        Raises:
            DocumentNotFoundError: there is no such file.
            IngestionError: it cannot be read or extracted.
        """
        path = Path(source).resolve()
        try:
            data = await asyncio.to_thread(path.read_bytes)
        except FileNotFoundError as exc:
            raise DocumentNotFoundError(f"Document file not found at path: {path}") from exc
        except OSError as exc:
            raise IngestionError(f"Operating system error reading '{path}': {exc}") from exc
        extracted = await self._extractor.extract(path.name, data)
        document_id: UUID = kwargs.get("document_id") or generate_document_id_for_source(path)
        title = kwargs.get("title") or extracted.title or path.name
        modified = extracted.properties.get("modified")
        identity = json.dumps(
            [title, extracted.text, extracted.layout.model_dump(mode="json")], ensure_ascii=False
        )
        return Document(
            id=document_id,
            title=title,
            source_type=detect_format(path.name, data),
            content_hash=hashlib.sha256(identity.encode("utf-8")).hexdigest(),
            raw_content=extracted.text,
            layout=extracted.layout,
            file_path=str(path),
            metadata={
                "source": str(path),
                "file_name": path.name,
                "file_extension": path.suffix.lower(),
                "file_size": len(data),
                **({"document_modified": modified} if modified else {}),
            },
            status=DocumentStatus.PENDING,
        )


__all__ = ["ExtractedFileLoader"]
