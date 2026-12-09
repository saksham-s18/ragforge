from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any


class BaseEmbeddingProvider(ABC):
    """Abstract port for generating dense vector embeddings."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the vector dimensionality produced by this embedding provider."""

    def fingerprint_payload(self) -> dict[str, Any] | None:
        """Return stable JSON-serializable metadata affecting generated embeddings.

        Custom implementations should override this method or expose a non-empty
        ``model_name`` (and optional ``model_version``) attribute. Returning
        ``None`` indicates stable metadata cannot be verified and disables
        incremental skip caching for safety.
        """
        model_name = getattr(self, "model_name", None)
        if not isinstance(model_name, str) or not model_name.strip():
            return None

        payload: dict[str, Any] = {
            "provider": f"{type(self).__module__}.{type(self).__qualname__}",
            "model_name": model_name,
            "dimension": self.dimension,
        }
        model_version = getattr(self, "model_version", None)
        if isinstance(model_version, (str, int, float)) and not isinstance(model_version, bool):
            payload["model_version"] = model_version
        return payload

    @abstractmethod
    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a collection of text strings."""

    @abstractmethod
    async def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
