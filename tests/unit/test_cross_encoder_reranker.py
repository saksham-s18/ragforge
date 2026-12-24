"""Cross-encoder adapter with an injected model: no download, no inference."""

import asyncio
import threading
from collections.abc import Iterator, Sequence
from typing import Any
from uuid import uuid4

import pytest

from ragforge.adapters.rerankers.cross_encoder import CrossEncoderReranker
from ragforge.api.app import create_app
from ragforge.api.dependencies import get_reranker
from ragforge.core.config import Settings
from ragforge.domain.exceptions import RerankingError
from ragforge.domain.models import Chunk, ChunkMetadata, RetrievedChunk


def _item(content: str, title: str | None = None, score: float = 0.5) -> RetrievedChunk:
    extra = {"document_title": title} if title else {}
    chunk = Chunk(
        id=uuid4(),
        document_id=uuid4(),
        content=content,
        chunk_index=0,
        content_hash="h",
        token_count=1,
        metadata=ChunkMetadata(extra=extra),
    )
    return RetrievedChunk(chunk=chunk, score=score, retrieval_type="hybrid", rank=1)


class _Model:
    """Scores a text by the number that ends it."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def rerank(self, query: str, documents: Sequence[str], batch_size: int) -> Iterator[float]:
        self.seen += documents
        return iter([float(text.split()[-1]) for text in documents])


async def test_orders_by_model_score_and_keeps_provenance() -> None:
    model = _Model()
    items = [_item("long text about nothing 0"), _item("x 3", "Title"), _item("medium text -2")]
    result = await CrossEncoderReranker(model=model).rerank("q", items)
    assert [r.chunk.id for r in result] == [items[1].chunk.id, items[0].chunk.id, items[2].chunk.id]
    assert [r.rank for r in result] == [1, 2, 3]
    # Model scores 3, 0, -2 scaled to 1, .4, 0; equal retrieval scores count as 1.
    assert [r.rerank_score for r in result] == pytest.approx([1.0, 0.7, 0.5])
    assert all(r.score == 0.5 and r.retrieval_type == "hybrid" for r in result)
    assert "Title\nx 3" in model.seen


@pytest.mark.parametrize(
    ("weight", "order", "scores"),
    [(0.5, [1, 0, 2], [0.75, 0.5, 0.5]), (1.0, [2, 1, 0], [1.0, 0.5, 0.0])],
)
async def test_weight_balances_model_and_retrieval(
    weight: float, order: list[int], scores: list[float]
) -> None:
    items = [_item("a 0", score=0.03), _item("b 5", score=0.03), _item("c 10", score=0.01)]
    result = await CrossEncoderReranker(model=_Model(), weight=weight).rerank("q", items)
    assert [items.index(next(i for i in items if i.chunk is r.chunk)) for r in result] == order
    assert [r.rerank_score for r in result] == pytest.approx(scores)


@pytest.mark.parametrize("options", [{"weight": 0}, {"weight": 1.1}, {"batch_size": 0}])
def test_invalid_options(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=next(iter(options))):
        CrossEncoderReranker(model=_Model(), **options)


async def test_ties_keep_retrieval_order_and_top_k_limits() -> None:
    items = [_item(f"{'word ' * (5 - i)}1") for i in range(5)]
    reranker = CrossEncoderReranker(model=_Model())
    result = await reranker.rerank("q", items, top_k=3)
    assert [r.chunk.id for r in result] == [i.chunk.id for i in items[:3]]
    assert await reranker.rerank("q", []) == []
    with pytest.raises(ValueError, match="top_k"):
        await reranker.rerank("q", items, top_k=0)


@pytest.mark.parametrize("scores", [[1.0], [1.0, float("nan")], RuntimeError("onnx")])
async def test_broken_model_output_is_a_reranking_error(scores: Any) -> None:
    class Broken:
        def rerank(self, *args: Any, **kwargs: Any) -> Iterator[float]:
            if isinstance(scores, Exception):
                raise scores
            return iter(scores)

    with pytest.raises(RerankingError):
        await CrossEncoderReranker(model=Broken()).rerank("q", [_item("a 1"), _item("b 2")])


async def test_abandoned_requests_do_not_run() -> None:
    """Timeouts under load must not leave a queue of work nobody waits for."""
    release, runs = threading.Event(), []

    class Slow:
        def rerank(self, query: str, documents: Sequence[str], batch_size: int) -> list[float]:
            runs.append(query)
            release.wait(5)
            return [0.0] * len(documents)

    reranker = CrossEncoderReranker(model=Slow())
    running = asyncio.create_task(reranker.rerank("first", [_item("a")]))
    while not runs:
        await asyncio.sleep(0.001)
    for _ in range(5):
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.01):
                await reranker.rerank("abandoned", [_item("a")])
    release.set()
    await running
    await reranker.rerank("last", [_item("a")])
    assert runs == ["first", "last"]
    reranker.close()


async def test_a_running_inference_stops_when_its_caller_gives_up() -> None:
    """Otherwise one large request occupies the reranker of all tenants past its timeout."""
    started, release, batches = threading.Event(), threading.Event(), []

    class Slow:
        def rerank(self, query: str, documents: Sequence[str], batch_size: int) -> list[float]:
            batches.append(query)
            started.set()
            release.wait(5)
            return [0.0] * len(documents)

    reranker = CrossEncoderReranker(model=Slow(), batch_size=2)
    task = asyncio.create_task(reranker.rerank("large", [_item("a") for _ in range(100)]))
    while not started.is_set():
        await asyncio.sleep(0.001)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    await reranker.rerank("next", [_item("a")])
    assert batches == ["large", "next"]
    reranker.close()


def test_unknown_model_is_a_reranking_error() -> None:
    with pytest.raises(RerankingError, match="no/such-model"):
        CrossEncoderReranker("no/such-model")


def test_reranking_stays_off_and_deterministic_by_default() -> None:
    assert get_reranker(Settings(_env_file=None)) is None
    enabled = Settings(_env_file=None, reranking_enabled=True)
    assert type(get_reranker(enabled)).__name__ == "DeterministicReranker"


def test_cross_encoder_is_built_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    built: dict[str, Any] = {}

    def fake(name: str, cache_dir: str | None, threads: int | None) -> Any:
        built.update(name=name, cache_dir=cache_dir, threads=threads)
        return _Model()

    monkeypatch.setattr("ragforge.adapters.rerankers.cross_encoder._load_model", fake)
    settings = Settings(
        _env_file=None,
        reranking_enabled=True,
        reranker_provider="cross_encoder",
        embedding_cache_dir="/models",
        embedding_threads=2,
        reranker_weight=0.7,
    )
    reranker = get_reranker(settings)
    assert isinstance(reranker, CrossEncoderReranker) and reranker.weight == 0.7
    assert built == {"name": settings.reranker_model, "cache_dir": "/models", "threads": 2}


async def test_the_api_loads_the_model_at_startup_or_does_not_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[str] = []

    def load(name: str, cache_dir: str | None, threads: int | None) -> Any:
        loaded.append(name)
        if name == "missing":
            raise ValueError("no such model")
        return _Model()

    monkeypatch.setattr("ragforge.adapters.rerankers.cross_encoder._load_model", load)
    options: dict[str, Any] = {"reranking_enabled": True, "reranker_provider": "cross_encoder"}
    app = create_app(Settings(_env_file=None, reranker_model="there", **options))
    async with app.router.lifespan_context(app):
        assert loaded == ["there"]
    app = create_app(Settings(_env_file=None, reranker_model="missing", **options))
    with pytest.raises(RerankingError, match="missing"):
        async with app.router.lifespan_context(app):
            pass
