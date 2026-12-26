"""Port for turning uploaded files into text with structure."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Coroutine
from typing import Any
from uuid import UUID

from ragforge.extraction.model import ExtractedDocument

# Returns when whoever asked for an extraction no longer waits for it.
Abandoned = Callable[[], Coroutine[Any, Any, None]]


class BaseDocumentExtractor(ABC):
    @abstractmethod
    async def extract(
        self,
        name: str,
        data: bytes,
        *,
        tenant_id: UUID | None = None,
        abandoned: Abandoned | None = None,
    ) -> ExtractedDocument:
        """Extract one file; the format follows from ``name`` and is checked against ``data``.

        Capacity is shared fairly between tenants; ``None`` is work of the operator. The
        extraction ends as soon as ``abandoned`` returns.

        Raises:
            DocumentExtractionError: the file is unsupported, damaged, protected or empty.
            DocumentTooLargeError: a size, page or memory limit was exceeded.
            ExtractionTimeoutError: parsing took too long.
            ExtractionBusyError: there is no capacity for the file now.
            ExtractionCancelledError: the extraction was abandoned.
        """

    def check_capacity(self, tenant_id: UUID | None = None) -> None:  # noqa: B027
        """Raise early if a file would be refused now, before it is even received.

        Raises:
            ExtractionBusyError: there is no capacity for the file now.
        """

    @abstractmethod
    def fingerprint_payload(self) -> dict[str, Any]:
        """Everything that decides the output for a given file."""


__all__ = ["Abandoned", "BaseDocumentExtractor"]
