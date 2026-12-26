import asyncio
import contextvars
import math
import os
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from typing import Any

# ONNX Runtime reports usage to its vendor unless this is set before it is imported.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

from fastembed import TextEmbedding  # noqa: E402

from ragforge.domain.exceptions import EmbeddingError, EmbeddingModelNotFoundError  # noqa: E402
from ragforge.ports.embeddings import BaseEmbeddingProvider  # noqa: E402

KNOWN_MODEL_DIMENSIONS: dict[str, int] = {
    "BAAI/bge-small-en-v1.5": 384,
    "BAAI/bge-base-en-v1.5": 768,
    "BAAI/bge-large-en-v1.5": 1024,
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "snowflake/snowflake-arctic-embed-xs": 384,
    "snowflake/snowflake-arctic-embed-s": 384,
    "snowflake/snowflake-arctic-embed-m": 768,
    "snowflake/snowflake-arctic-embed-l": 1024,
}


def container_cpu_limit(cpu_max: Path = Path("/sys/fs/cgroup/cpu.max")) -> int | None:
    """CPUs granted by the container's quota, rounded up; None without a quota.

    ONNX Runtime starts one spinning thread per CPU of the *host*. Under a quota of 2 CPUs
    on a 24-CPU host those threads exhaust the quota and are throttled: one query embedding
    took 92 ms instead of 7 ms.
    """
    try:
        quota, period = cpu_max.read_text(encoding="ascii").split()
        return max(1, math.ceil(int(quota) / int(period)))
    except (OSError, ValueError, ZeroDivisionError):  # no cgroup v2, or "max": no quota
        return None


_load_lock = threading.Lock()

# Inferences at once in this process; further ones wait. Each uses all the CPUs already, so
# more are slower, and ONNX Runtime never returns the memory of the most there ever were.
# Measured with 2 and with 8 CPUs: 2 at once are the fastest; 28 took twice the time and
# 420 MB, more than the container of the API has to spare.
MAX_CONCURRENT_INFERENCES = 2
_inference = ThreadPoolExecutor(MAX_CONCURRENT_INFERENCES, thread_name_prefix="embedding")


async def _infer[T](function: Callable[..., T], *args: Any) -> T:
    """Run in a thread. Work whose caller gives up while it waits is never started."""
    context = contextvars.copy_context()
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_inference, lambda: context.run(function, *args))


@cache
def _cached_model(model_name: str, cache_dir: str | None, threads: int | None) -> Any:
    return TextEmbedding(model_name=model_name, cache_dir=cache_dir, threads=threads)


def _load_model(model_name: str, cache_dir: str | None, threads: int | None) -> Any:
    """One copy of a model per process.

    The configured provider and the embedding-space registry usually name the same model;
    inference sessions are stateless and safe to share between threads.
    """
    with _load_lock:
        return _cached_model(model_name, cache_dir, threads)


class FastEmbedProvider(BaseEmbeddingProvider):
    """Production semantic embedding adapter using FastEmbed and ONNX Runtime.

    Generates dense vector embeddings using local, quantized ONNX transformer models
    such as 'BAAI/bge-small-en-v1.5' without requiring PyTorch, CUDA, or external API keys.
    All embedding generation is offloaded to a few worker threads to maintain non-blocking
    asynchronous operation.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: str | Path | None = None,
        threads: int | None = None,
        batch_size: int = 1,
        dimension: int | None = None,
        model: Any | None = None,
    ) -> None:
        """Initialize the FastEmbed provider.

        Args:
            model_name: Name of the FastEmbed supported model.
            cache_dir: Optional custom directory to store downloaded ONNX models.
            threads: Number of threads for ONNX Runtime inference (default: the container's
                CPU quota, or all CPUs without one).
            batch_size: Texts per inference. On CPU, 1 is the fastest (nothing is padded to
                the longest text of the batch) and needs the least memory, which grows with
                the batch size; the vectors are the same.
            dimension: Optional explicit vector dimension override.
            model: Optional injected TextEmbedding instance (primarily for mocking/testing).

        Raises:
            ValueError: If batch_size <= 0 or dimension is invalid.
            EmbeddingError: If model initialization fails.
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be greater than 0, got {batch_size}")
        if dimension is not None and dimension <= 0:
            raise ValueError(f"dimension must be greater than 0, got {dimension}")

        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.threads = threads
        self.batch_size = batch_size

        if model is not None:
            self._model = model
        else:
            try:
                self._model = _load_model(
                    self.model_name,
                    str(self.cache_dir) if self.cache_dir else None,
                    self.threads or container_cpu_limit(),
                )
            except ValueError as exc:
                raise EmbeddingModelNotFoundError(
                    f"Model '{self.model_name}' not supported or not found: {exc}"
                ) from exc
            except Exception as exc:
                raise EmbeddingError(
                    f"Failed to initialize FastEmbed model '{self.model_name}': {exc}"
                ) from exc

        self._dimension = dimension or self._resolve_dimension()

    def _resolve_dimension(self) -> int:
        """Resolve verified vector dimensionality from model metadata or fail explicitly."""
        if self.model_name in KNOWN_MODEL_DIMENSIONS:
            return KNOWN_MODEL_DIMENSIONS[self.model_name]

        try:
            supported = TextEmbedding.list_supported_models()
            for entry in supported:
                if entry.get("model") == self.model_name and "dim" in entry:
                    raw_supported_dim = entry["dim"]
                    if (
                        isinstance(raw_supported_dim, int)
                        and not isinstance(raw_supported_dim, bool)
                        and raw_supported_dim > 0
                    ):
                        return raw_supported_dim
        except Exception:
            pass

        for attr in ("dim", "embedding_size"):
            candidate_dim = getattr(self._model, attr, None)
            if (
                isinstance(candidate_dim, int)
                and not isinstance(candidate_dim, bool)
                and candidate_dim > 0
            ):
                return candidate_dim

        raise EmbeddingError(
            f"Unable to determine vector dimension for unrecognized FastEmbed model "
            f"'{self.model_name}'. Supply a supported model or an explicit positive dimension."
        )

    @property
    def dimension(self) -> int:
        """Return the vector dimensionality produced by this provider."""
        return self._dimension

    def _embed_texts_sync(self, texts: list[str]) -> list[list[float]]:
        """Synchronously execute passage embedding generation via FastEmbed."""
        try:
            embeddings_iter = self._model.passage_embed(texts, batch_size=self.batch_size)
            return [vec.tolist() for vec in embeddings_iter]
        except Exception as exc:
            raise EmbeddingError(f"Failed to generate text embeddings: {exc}") from exc

    def _embed_query_sync(self, query: str) -> list[float]:
        """Synchronously execute query embedding generation via FastEmbed."""
        try:
            embeddings_iter = self._model.query_embed(query)
            results = list(embeddings_iter)
            if not results:
                raise EmbeddingError("FastEmbed query_embed produced no output vector.")
            return results[0].tolist()  # type: ignore[no-any-return]
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Failed to generate query embedding: {exc}") from exc

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a collection of text strings asynchronously.

        Args:
            texts: Sequence of strings representing document chunks / passages.

        Returns:
            List of dense float vectors with dimension matching self.dimension.
        """
        if not texts:
            return []

        text_list = list(texts)
        return await _infer(self._embed_texts_sync, text_list)

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single query string asynchronously.

        Args:
            query: Query string to embed.

        Returns:
            Dense float vector with dimension matching self.dimension.
        """
        clean_query = query.strip()
        if not clean_query:
            return [0.0] * self._dimension

        return await _infer(self._embed_query_sync, clean_query)
