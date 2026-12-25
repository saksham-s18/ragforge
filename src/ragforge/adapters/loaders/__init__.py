"""Concrete document loader adapters for ingesting local files."""

from ragforge.adapters.loaders.base import (
    DOCUMENT_IDENTITY_VERSION,
    LEGACY_DOCUMENT_IDENTITY_VERSION,
    BaseFileLoader,
    canonicalize_source_path,
    generate_document_id,
    generate_document_id_for_source,
    is_path_within_scope,
)
from ragforge.adapters.loaders.extracted import ExtractedFileLoader
from ragforge.adapters.loaders.markdown import MarkdownDocumentLoader
from ragforge.adapters.loaders.text import TextDocumentLoader

__all__ = [
    "BaseFileLoader",
    "DOCUMENT_IDENTITY_VERSION",
    "ExtractedFileLoader",
    "LEGACY_DOCUMENT_IDENTITY_VERSION",
    "MarkdownDocumentLoader",
    "TextDocumentLoader",
    "canonicalize_source_path",
    "generate_document_id",
    "generate_document_id_for_source",
    "is_path_within_scope",
]
