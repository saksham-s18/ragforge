"""Second-stage reranking with a local cross-encoder (FastEmbed, ONNX Runtime, CPU)."""

import asyncio
import math
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from typing import Any

# Imported first: it switches ONNX Runtime's telemetry off before the library is loaded.
from ragforge.adapters.embeddings.fastembed import container_cpu_limit
from ragforge.domain.exceptions import RerankingError
from ragforge.domain.models import RetrievedChunk
from ragforge.ports.reranker import BaseReranker

DEFAULT_CROSS_ENCODER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

_load_lock = threading.Lock()


@cache
def _cached_model(model_name: str, cache_dir: str | None, threads: int | None) -> Any:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=model_name, cache_dir=cache_dir, threads=threads)


def _load_model(model_name: str, cache_dir: str | None, threads: int | None) -> Any:
    """One copy of a model per process."""
    with _load_lock:
        return _cached_model(model_name, cache_dir, threads)


class CrossEncoderReranker(BaseReranker):
    """Scores every (query, chunk) pair with a transformer that reads both together.

    Far more precise than comparing two independent embeddings, and far slower: the cost
    grows with the number of candidates, so it only ever sees the best ones of retrieval.

    The model was trained on web search and misjudges some specialist text that retrieval
    gets right, and the other way round. The order therefore follows the weighted mean of
    both scores, each scaled to 0..1 over the candidates; that mean is ``rerank_score``.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_CROSS_ENCODER_MODEL,
        cache_dir: str | Path | None = None,
        threads: int | None = None,
        batch_size: int = 8,
        weight: float = 0.5,
        model: Any | None = None,
    ) -> None:
        """Load the model.

        Args:
            model_name: A cross-encoder supported by FastEmbed.
            cache_dir: Directory of downloaded models.
            threads: Inference threads (default: the container's CPU quota, else all CPUs).
            batch_size: Pairs per inference; memory grows with it.
            weight: Share of the model in the final score; the rest is the retrieval score.
                1 ignores the retrieval order.
            model: Injected model (tests).

        Raises:
            ValueError: batch_size is not positive or weight is not in (0, 1].
            RerankingError: The model is unknown or cannot be loaded.
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be greater than 0, got {batch_size}")
        if not 0 < weight <= 1:
            raise ValueError(f"weight must be greater than 0 and at most 1, got {weight}")
        self.weight = weight
        self.model_name = model_name
        self.batch_size = batch_size
        try:
            self._model = model or _load_model(
                model_name, str(cache_dir) if cache_dir else None, threads or container_cpu_limit()
            )
        except Exception as exc:
            raise RerankingError(f"Failed to load cross-encoder '{model_name}': {exc}") from exc
        # One inference at a time already uses all threads. A caller that gives up while
        # waiting leaves the queue, so timeouts cannot pile up work.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reranker")

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _score(self, query: str, texts: list[str], abandoned: threading.Event) -> list[float]:
        # Similar lengths together: every text of a batch is padded to the longest one.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        scores = [0.0] * len(texts)
        for start in range(0, len(order), self.batch_size):
            if abandoned.is_set():  # nobody waits for the result, but others for the worker
                break
            batch = order[start : start + self.batch_size]
            found = self._model.rerank(query, [texts[i] for i in batch], batch_size=len(batch))
            for position, score in zip(batch, found, strict=True):
                scores[position] = float(score)
        return scores

    async def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """See :meth:`BaseReranker.rerank`. Equal scores keep the retrieval order."""
        if top_k is not None and top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}.")
        if not chunks or not query.strip():
            return list(chunks[:top_k])
        texts = []
        for item in chunks:
            title = (item.chunk.metadata.extra or {}).get("document_title")
            texts.append(f"{title}\n{item.chunk.content}" if title else item.chunk.content)
        abandoned = threading.Event()
        try:
            scores = await asyncio.get_running_loop().run_in_executor(
                self._executor, self._score, query.strip(), texts, abandoned
            )
        except Exception as exc:
            raise RerankingError(f"Cross-encoder inference failed: {exc}") from exc
        finally:
            abandoned.set()
        if not all(map(math.isfinite, scores)):
            raise RerankingError("The cross-encoder returned a score that is not a number.")
        combined = [
            self.weight * model + (1 - self.weight) * retrieval
            for model, retrieval in zip(
                _relative(scores), _relative([item.score for item in chunks]), strict=True
            )
        ]
        order = sorted(range(len(chunks)), key=lambda i: (-combined[i], i))[:top_k]
        return [
            chunks[i].model_copy(update={"rank": rank, "rerank_score": combined[i]})
            for rank, i in enumerate(order, start=1)
        ]


def _relative(scores: Sequence[float]) -> list[float]:
    low, high = min(scores), max(scores)
    return [(s - low) / (high - low) if high > low else 1.0 for s in scores]
