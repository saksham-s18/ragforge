from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from ragforge.domain.models import Chunk, Document


class BaseChunker(ABC):
    """Abstract port for segmenting a Document into discrete Chunks."""

    @abstractmethod
    def chunk(self, document: Document) -> Sequence[Chunk]:
        """Split a Document into chunks with metadata."""

    def fingerprint_payload(self) -> dict[str, Any] | None:
        """Return stable JSON-serializable metadata affecting chunk output.

        Custom chunkers should override this method to include their module/type,
        version, and chunking configuration. Returning ``None`` indicates stable
        chunking configuration cannot be verified and disables incremental skip.
        """
        return None
