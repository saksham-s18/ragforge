"""Port for turning uploaded files into text with structure."""

from abc import ABC, abstractmethod
from typing import Any

from ragforge.extraction.model import ExtractedDocument


class BaseDocumentExtractor(ABC):
    @abstractmethod
    async def extract(self, name: str, data: bytes) -> ExtractedDocument:
        """Extract one file; the format follows from ``name`` and is checked against ``data``.

        Raises:
            DocumentExtractionError: the file is unsupported, damaged, protected or empty.
            DocumentTooLargeError: a size, page or memory limit was exceeded.
            ExtractionTimeoutError: parsing took too long.
            ExtractionBusyError: too many files are being parsed already.
        """

    @abstractmethod
    def fingerprint_payload(self) -> dict[str, Any]:
        """Everything that decides the output for a given file."""


__all__ = ["BaseDocumentExtractor"]
