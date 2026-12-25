"""Which chunks a question is answered from: candidate depth, retrieval and reranking.

The one implementation of these steps. Answer generation uses it, and so does the
evaluation, which therefore measures what production serves.
"""

import asyncio
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ragforge.core.metrics import PipelineMetrics
from ragforge.domain.enums import SearchStrategy
from ragforge.domain.exceptions import RerankingError
from ragforge.domain.models import RetrievedChunk, TenantContext
from ragforge.ports.reranker import BaseReranker
from ragforge.services.retrieval import RetrievalService

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ContextSelection:
    """Chosen chunks, best first, and how they were chosen."""

    chunks: list[RetrievedChunk]
    candidates: list[RetrievedChunk]
    reranked: bool = False
    # Reranking was wanted but failed: ``chunks`` are in retrieval order.
    rerank_failure: str | None = None
    retrieval_seconds: float = 0.0
    rerank_seconds: float = 0.0
    reranked_pairs: int = 0


class ContextSelector:
    """Retrieves candidates and selects the best ``top_k`` of them."""

    def __init__(
        self,
        retrieval_service: RetrievalService,
        reranker: BaseReranker | None = None,
        *,
        rerank_candidate_k: int | None = None,
        hybrid_candidate_k: int = 20,
        rerank_timeout_seconds: float | None = None,
        metrics: PipelineMetrics | None = None,
        drop_near_duplicates: bool = False,
    ) -> None:
        """Initialize the selector.

        Args:
            retrieval_service: Source of the (authorized) candidates.
            reranker: Optional second stage; without it the retrieval order is kept.
            rerank_candidate_k: Most candidates given to the reranker, unless a request wants
                more results (default: what the request asks for, else 4 x top_k, min. 20).
            hybrid_candidate_k: Depth of each channel of hybrid retrieval.
            rerank_timeout_seconds: Longest wait for the reranker (default: unlimited).
            metrics: Recorder of the latency and outcome of retrieval and reranking.
            drop_near_duplicates: Skip chunks that repeat a better one, for example the same
                paragraph in two versions of a document. Texts that differ in a number are
                never duplicates.
        """
        self._drop_near_duplicates = drop_near_duplicates
        self._retrieval_service = retrieval_service
        self._reranker = reranker
        self._rerank_candidate_k = rerank_candidate_k
        self._hybrid_candidate_k = hybrid_candidate_k
        self._rerank_timeout_seconds = rerank_timeout_seconds
        self._metrics = metrics

    @property
    def reranking(self) -> bool:
        return self._reranker is not None

    def candidate_depth(
        self, top_k: int, candidate_k: int | None, strategy: SearchStrategy | None
    ) -> int:
        """How many candidates to retrieve for ``top_k`` results.

        Hybrid retrieval fuses what each channel returns, and a reranker can only promote
        what it is given; both need more than ``top_k``. ``candidate_k`` is the request's own
        choice. Dense or lexical retrieval without a reranker has no use for more.
        """
        # The configured default counts like a strategy named in the request.
        effective = strategy or self._retrieval_service.default_search_strategy
        depths = [top_k]
        if effective == SearchStrategy.HYBRID:
            depths.append(candidate_k if candidate_k is not None else self._hybrid_candidate_k)
        if self._reranker is not None:
            depths.append(candidate_k or self._rerank_depth(top_k, None))
        if self._drop_near_duplicates:
            depths.append(top_k * 2)
        return max(depths)

    def _rerank_depth(self, top_k: int, candidate_k: int | None) -> int:
        """Candidates the reranker reads: its cost must not follow the hybrid pool.

        All tenants share the reranker, so a request may ask for less work than configured,
        not for more.
        """
        configured = self._rerank_candidate_k
        if candidate_k is not None and configured is not None:
            return max(top_k, min(candidate_k, configured))
        return max(top_k, candidate_k or configured or max(top_k * 4, 20))

    async def select(
        self,
        question: str,
        top_k: int,
        *,
        candidate_k: int | None = None,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
        search_strategy: SearchStrategy | None = None,
        tenant: TenantContext | None = None,
    ) -> ContextSelection:
        """Best ``top_k`` chunks for a question.

        A reranker that fails or takes too long costs precision, not the answer: the
        retrieval order is used and the selection says so.
        """
        arguments: dict[str, Any] = {
            "query": question,
            "top_k": self.candidate_depth(top_k, candidate_k, search_strategy),
            "filters": filters,
            "score_threshold": score_threshold,
        }
        if search_strategy is not None:
            arguments["search_strategy"] = search_strategy
        if tenant is not None:
            arguments["tenant"] = tenant
        started = time.perf_counter()
        outcome = "error"
        candidates: list[RetrievedChunk] = []
        try:
            candidates = await self._retrieval_service.retrieve(**arguments)
            outcome = "ok" if candidates else "empty"
        finally:
            retrieved = time.perf_counter()
            retrieval_seconds = retrieved - started
            if self._metrics is not None:
                self._metrics.observe_operation(
                    "retrieval", retrieval_seconds, outcome=outcome, items=len(candidates)
                )
        if self._drop_near_duplicates:
            candidates = without_near_duplicates(candidates)
        if self._reranker is None or not candidates:
            return ContextSelection(
                candidates[:top_k],
                candidates,
                reranked=self._reranker is not None,
                retrieval_seconds=retrieval_seconds,
            )

        failure: str | None = None
        selected = candidates
        shortlist = candidates[: self._rerank_depth(top_k, candidate_k)]
        try:
            async with asyncio.timeout(self._rerank_timeout_seconds):
                selected = await self._reranker.rerank(
                    query=question, chunks=shortlist, top_k=top_k
                )
        except TimeoutError:
            failure = "timeout"
        except RerankingError as exc:
            failure = "error"
            logger.warning("Reranking failed, using the retrieval order: %s", exc)
        else:
            selected = _restrict_to_candidates(selected, candidates)
        rerank_seconds = time.perf_counter() - retrieved
        if failure == "timeout":
            logger.warning(
                "Reranking %d candidates took longer than %s s, using the retrieval order",
                len(shortlist),
                self._rerank_timeout_seconds,
            )
        if self._metrics is not None:
            self._metrics.observe_rerank(rerank_seconds, failure)
        return ContextSelection(
            selected[:top_k],
            candidates,
            reranked=failure is None,
            rerank_failure=failure,
            retrieval_seconds=retrieval_seconds,
            rerank_seconds=rerank_seconds,
            reranked_pairs=len(shortlist),
        )


_WORD = re.compile(r"\w+")
_SHINGLE = 4
# Share of common word sequences from which on two chunks say the same.
_SAME_TEXT = 0.8


def without_near_duplicates(candidates: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
    """Candidates without those that repeat one before them; ranks are renumbered.

    Two versions of a document share most paragraphs. Where they differ in a number, both are
    kept: that difference may be the answer, or the conflict that the answer has to mention.
    """
    kept: list[RetrievedChunk] = []
    seen: list[tuple[list[str], set[tuple[str, ...]]]] = []
    for item in candidates:
        prefix = (item.chunk.metadata.extra or {}).get("context_chars")
        text = item.chunk.content[prefix if isinstance(prefix, int) else 0 :]
        words = _WORD.findall(text.casefold())
        numbers = sorted(w for w in words if w.isdigit())
        shingles = {tuple(words[i : i + _SHINGLE]) for i in range(len(words) - _SHINGLE + 1)}
        if shingles and any(
            numbers == other_numbers and len(shingles & other) >= _SAME_TEXT * len(shingles | other)
            for other_numbers, other in seen
        ):
            continue
        seen.append((numbers, shingles))
        kept.append(item.model_copy(update={"rank": len(kept) + 1}))
    return kept


def _restrict_to_candidates(
    selected: list[RetrievedChunk], candidates: list[RetrievedChunk]
) -> list[RetrievedChunk]:
    """Guarantee that context and citations come only from the retrieved (authorized) set.

    A reranker may reorder and rescore, nothing else: chunks it was not given are dropped,
    repeated ones are used once, and content is taken from the candidate, not from it.
    """
    allowed = {c.chunk.id: c.chunk for c in candidates}
    kept: list[RetrievedChunk] = []
    for item in selected:
        chunk = allowed.pop(item.chunk.id, None)
        if chunk is not None:
            kept.append(item if item.chunk is chunk else item.model_copy(update={"chunk": chunk}))
    if len(kept) != len(selected):
        logger.error(
            "Dropped %d reranked chunk(s) that were not retrieved candidates or were repeated.",
            len(selected) - len(kept),
        )
    return kept
