import hashlib
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
from uuid import UUID, uuid5

from ragforge.domain.enums import DocumentStatus, MimeType
from ragforge.domain.exceptions import (
    DocumentNotFoundError,
    EmptyDocumentError,
    IngestionError,
    UnsupportedFileTypeError,
)
from ragforge.domain.models import Document
from ragforge.ports.loaders import BaseDocumentLoader

# Deterministic namespace for RAGForge document identity generation
RAGFORGE_DOC_NAMESPACE = UUID("6ba7b811-9dad-11d1-80b4-00c04fd430c8")

LEGACY_DOCUMENT_IDENTITY_VERSION = 1
DOCUMENT_IDENTITY_VERSION = 2


def canonicalize_source_path(
    source: str | Path,
    *,
    base_dir: str | Path | None = None,
    case_sensitive: bool | None = None,
) -> str:
    """Normalize a source file path into a canonical POSIX string for identity derivation."""
    resolved = Path(source).resolve()
    if base_dir is not None:
        resolved_base = Path(base_dir).resolve()
        try:
            canonical = resolved.relative_to(resolved_base).as_posix()
        except ValueError:
            canonical = resolved.as_posix()
    else:
        canonical = resolved.as_posix()

    is_case_sensitive = (os.name != "nt") if case_sensitive is None else case_sensitive
    if not is_case_sensitive:
        return canonical.lower()
    return canonical


def generate_document_id_for_source(
    source: str | Path,
    *,
    base_dir: str | Path | None = None,
    case_sensitive: bool | None = None,
) -> UUID:
    """Generate a deterministic UUIDv5 document identifier from canonical source identity."""
    canonical = canonicalize_source_path(
        source,
        base_dir=base_dir,
        case_sensitive=case_sensitive,
    )
    return uuid5(RAGFORGE_DOC_NAMESPACE, f"urn:ragforge:source:{canonical}")


def generate_document_id(content_hash: str) -> UUID:
    """Generate a legacy (v1) deterministic UUIDv5 identifier from content hash."""
    return uuid5(RAGFORGE_DOC_NAMESPACE, f"urn:ragforge:doc:{content_hash}")


def is_path_within_scope(candidate: str | Path, root: str | Path) -> bool:
    """Return True when resolved candidate lies at or inside resolved root directory."""
    canon_root = canonicalize_source_path(root)
    canon_cand = canonicalize_source_path(candidate)
    if canon_root == "/":
        return canon_cand.startswith("/")
    if len(canon_root) == 3 and canon_root.endswith(":/"):
        return canon_cand.startswith(canon_root)
    return canon_cand == canon_root or canon_cand.startswith(f"{canon_root}/")


class BaseFileLoader(BaseDocumentLoader, ABC):
    """Abstract base adapter for reading local text-based files into domain Documents."""

    LOADER_VERSION = 1

    @property
    @abstractmethod
    def supported_extensions(self) -> set[str]:
        """Set of lowercase file extensions supported by this loader (e.g. {'.txt'})."""

    @property
    @abstractmethod
    def mime_type(self) -> MimeType:
        """Target domain MimeType for documents produced by this loader."""

    def _extract_title(self, path: Path, content: str) -> str:
        """Extract or derive a human-readable title for the document."""
        return path.name

    def fingerprint_payload(self) -> dict[str, Any]:
        """Return deterministic loader identity and version metadata."""
        return {
            "loader": f"{type(self).__module__}.{type(self).__qualname__}",
            "version": self.LOADER_VERSION,
            "extensions": sorted(self.supported_extensions),
            "mime_type": str(self.mime_type),
        }

    async def load(self, source: str | Path, allow_empty: bool = False, **kwargs: Any) -> Document:
        """Parse source file into a domain Document entity.

        Args:
            source: Local file path as string or Path object.
            allow_empty: If False, raises EmptyDocumentError when file has no content.
            **kwargs: Optional overrides such as 'title', 'document_id', or extra 'metadata'.

        Returns:
            A fully populated domain Document instance.

        Raises:
            DocumentNotFoundError: If the specified file does not exist.
            IngestionError: If the source is a directory or file read fails.
            UnsupportedFileTypeError: If the file extension is not supported.
            EmptyDocumentError: If allow_empty is False and the file is empty/whitespace.
        """
        path = Path(source).resolve()

        if not path.exists():
            raise DocumentNotFoundError(f"Document file not found at path: {path}")

        if not path.is_file():
            raise IngestionError(f"Specified source path is not a file: {path}")

        ext = path.suffix.lower()
        if ext not in self.supported_extensions:
            expected = ", ".join(sorted(self.supported_extensions))
            raise UnsupportedFileTypeError(
                f"Unsupported file extension '{ext}' for {self.__class__.__name__}. "
                f"Supported extensions: {expected}"
            )

        try:
            raw_content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            try:
                raw_content = path.read_text(encoding="utf-8", errors="replace")
            except Exception as exc:
                raise IngestionError(f"Failed to read file at '{path}': {exc}") from exc
        except OSError as exc:
            raise IngestionError(f"Operating system error reading '{path}': {exc}") from exc

        if not allow_empty and not raw_content.strip():
            raise EmptyDocumentError(
                f"File '{path.name}' is empty or contains only whitespace characters."
            )

        content_hash = hashlib.sha256(raw_content.encode("utf-8")).hexdigest()

        custom_id: UUID | None = kwargs.get("document_id")
        base_dir: str | Path | None = kwargs.get("base_dir")
        doc_id = (
            custom_id
            if custom_id is not None
            else generate_document_id_for_source(path, base_dir=base_dir)
        )

        custom_title: str | None = kwargs.get("title")
        title = custom_title if custom_title else self._extract_title(path, raw_content)

        file_metadata: dict[str, Any] = {
            "source": str(path),
            "file_name": path.name,
            "file_stem": path.stem,
            "file_extension": ext,
            "file_size": path.stat().st_size,
        }

        extra_metadata: dict[str, Any] = kwargs.get("metadata", {})
        merged_metadata = {**file_metadata, **extra_metadata}

        return Document(
            id=doc_id,
            title=title,
            source_type=self.mime_type,
            content_hash=content_hash,
            raw_content=raw_content,
            file_path=str(path),
            metadata=merged_metadata,
            status=DocumentStatus.PENDING,
        )
