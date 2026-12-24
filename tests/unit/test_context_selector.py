"""Candidate depth, reranking failures and the guarantee that rerankers add nothing."""

import asyncio
from collections.abc import Sequence
from typing import Any
from uuid import UUID, uuid4

import pytest

from ragforge.core.metrics import PipelineMetrics
from ragforge.domain.enums import SearchStrategy
from ragforge.domain.exceptions import RerankingError
from ragforge.domain.models import Chunk, RetrievedChunk, TenantContext
from ragforge.ports.reranker import BaseReranker
from ragforge.services.context import ContextSelector


def _item(content: str, chunk_id: UUID | None = None) -> RetrievedChunk:
    chunk = Chunk(
        id=chunk_id or uuid4(), document_id=uuid4(), content=content, chunk_index=0,
        content_hash="h", token_count=1,
    )  # fmt: skip
    return RetrievedChunk(chunk=chunk, score=0.5, retrieval_type="dense", rank=1)


class _Retrieval:
    def __init__(
        self, items: list[RetrievedChunk], default: SearchStrategy = SearchStrategy.DENSE
    ) -> None:
        self.items, self.default_search_strategy = items, default
        self.calls: list[dict[str, Any]] = []

    async def retrieve(self, **arguments: Any) -> list[RetrievedChunk]:
        self.calls.append(arguments)
        return self.items[: arguments["top_k"]]


class _Reranker(BaseReranker):
    def __init__(self, result: Any) -> None:
        self.result = result

    async def rerank(
        self, query: str, chunks: Sequence[RetrievedChunk], top_k: int | None = None
    ) -> list[RetrievedChunk]:
        if isinstance(self.result, Exception):
            raise self.result
        if isinstance(self.result, float):
            await asyncio.sleep(self.result)
        return self.result(list(chunks)) if callable(self.result) else list(chunks)


ITEMS = [_item(f"text {i}") for i in range(30)]


def _selector(retrieval: _Retrieval, reranker: BaseReranker | None = None, **options: Any) -> Any:
    return ContextSelector(retrieval, reranker, **options)  # type: ignore[arg-type]


@pytest.mark.parametrize("named", [True, False])
async def test_default_hybrid_gets_the_same_depth_as_requested_hybrid(named: bool) -> None:
    """It used to fuse only ``top_k`` results per channel unless the request said "hybrid"."""
    retrieval = _Retrieval(ITEMS, SearchStrategy.HYBRID)
    strategy = SearchStrategy.HYBRID if named else None
    selection = await _selector(retrieval).select("q", 5, search_strategy=strategy)
    assert retrieval.calls[0]["top_k"] == 20
    assert len(selection.chunks) == 5


def test_candidate_depth() -> None:
    plain, reranking = _selector(_Retrieval([])), _selector(_Retrieval([]), _Reranker(None))
    assert plain.candidate_depth(5, None, None) == 5
    assert plain.candidate_depth(5, 50, None) == 5  # nothing could use the other 45
    assert plain.candidate_depth(5, 50, SearchStrategy.HYBRID) == 50
    assert plain.candidate_depth(30, None, SearchStrategy.HYBRID) == 30
    assert reranking.candidate_depth(5, None, None) == 20
    assert reranking.candidate_depth(10, None, None) == 40
    assert reranking.candidate_depth(5, 7, None) == 7


async def test_reranker_reads_its_own_depth_not_the_hybrid_pool() -> None:
    seen: list[int] = []

    def count(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        seen.append(len(chunks))
        return chunks

    selector = _selector(
        _Retrieval(ITEMS, SearchStrategy.HYBRID),
        _Reranker(count),
        hybrid_candidate_k=30,
        rerank_candidate_k=10,
    )
    selection = await selector.select("q", 5)
    assert (len(selection.candidates), selection.reranked_pairs, seen) == (30, 10, [10])
    assert (await selector.select("q", 12)).reranked_pairs == 12  # never fewer than returned
    # A request can ask for a deeper pool and for less reranking, not for more of it.
    deep = await selector.select("q", 5, candidate_k=25)
    assert (len(deep.candidates), deep.reranked_pairs) == (25, 10)
    assert (await selector.select("q", 5, candidate_k=6)).reranked_pairs == 6


async def test_reranker_cannot_introduce_repeat_or_change_chunks() -> None:
    stranger = _item("another tenant's text")

    def tamper(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        forged = _item("rewritten", chunks[1].chunk.id)
        return [stranger, chunks[2], chunks[2], forged, chunks[0]]

    selection = await _selector(_Retrieval(ITEMS), _Reranker(tamper)).select("q", 5)
    assert [c.chunk.content for c in selection.chunks] == ["text 2", "text 1", "text 0"]


@pytest.mark.parametrize(
    ("behaviour", "failure"), [(RerankingError("model broken"), "error"), (5.0, "timeout")]
)
async def test_failing_reranker_falls_back_to_retrieval_order(behaviour: Any, failure: str) -> None:
    metrics = PipelineMetrics()
    selector = _selector(
        _Retrieval(ITEMS), _Reranker(behaviour), rerank_timeout_seconds=0.05, metrics=metrics
    )
    selection = await selector.select("q", 3)
    assert selection.chunks == ITEMS[:3]
    assert (selection.reranked, selection.rerank_failure) == (False, failure)
    snapshot = metrics.snapshot()
    assert snapshot["rerank_failures_total"] == 1
    assert snapshot["rerank_latency"]["count"] == 1


async def test_retrieval_failure_is_not_hidden() -> None:
    class Broken(_Retrieval):
        async def retrieve(self, **arguments: Any) -> list[RetrievedChunk]:
            raise TimeoutError("database")

    with pytest.raises(TimeoutError, match="database"):
        await _selector(Broken([]), _Reranker(None)).select("q", 3)


async def test_tenant_scope_reaches_retrieval() -> None:
    retrieval = _Retrieval(ITEMS)
    tenant = TenantContext(tenant_id=uuid4(), collection_id=uuid4())
    await _selector(retrieval).select("q", 3, tenant=tenant)
    await _selector(retrieval).select("q", 3)
    assert retrieval.calls[0]["tenant"] is tenant
    assert "tenant" not in retrieval.calls[1]


async def test_nothing_retrieved_nothing_reranked() -> None:
    selection = await _selector(_Retrieval([]), _Reranker(RerankingError("not called"))).select(
        "q", 3
    )
    assert selection.chunks == [] and selection.rerank_failure is None
