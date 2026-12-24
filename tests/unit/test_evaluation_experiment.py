"""Experiments: fairness, failures, comparison, reports and concurrency."""

import json
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import pytest

from ragforge.adapters.embeddings.deterministic import DeterministicEmbeddingProvider
from ragforge.core.config import Settings
from ragforge.domain.enums import SearchStrategy
from ragforge.domain.exceptions import EvaluationError, VectorStoreError
from ragforge.domain.models import Chunk, ChunkMetadata, EvaluationCase, RetrievedChunk
from ragforge.evaluation import catalog
from ragforge.evaluation.backends import memory_backend
from ragforge.evaluation.experiment import (
    ExperimentReport,
    RetrievalStrategy,
    compare,
    holm,
    run_experiment,
    run_strategy,
)
from ragforge.evaluation.multi_query import MAX_QUERIES, split_question
from ragforge.evaluation.reports import (
    compare_reports,
    load_report,
    save_report,
    to_markdown,
    verdict,
)
from ragforge.evaluation.strategies import STRATEGIES, configured_strategy, select_strategies
from ragforge.services.context import ContextSelection

SETTINGS = Settings(_env_file=None)
HYBRID = RetrievalStrategy(name="hybrid")
LEXICAL = RetrievalStrategy(name="lexical", search=SearchStrategy.SPARSE)


def _set(*cases: EvaluationCase) -> catalog.EvaluationSet:
    dataset = catalog.load("handbook/dev").dataset
    return catalog.EvaluationSet(dataset.model_copy(update={"cases": list(cases)}), ())


def _found(*paths: str) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=Chunk(
                id=uuid5(NAMESPACE_URL, f"{path}{i}"),
                document_id=uuid5(NAMESPACE_URL, path),
                content=path,
                chunk_index=i,
                content_hash="h",
                token_count=1,
                metadata=ChunkMetadata(extra={"file_path": path}),
            ),
            score=1.0 / (i + 1),
            retrieval_type="dense",
            rank=i + 1,
        )
        for i, path in enumerate(paths)
    ]


class _Selector:
    """Answers from a table; an exception in it is raised."""

    def __init__(self, table: dict[str, Any], failure: str | None = None) -> None:
        self.table, self.failure = table, failure

    async def select(self, question: str, top_k: int, **_: Any) -> ContextSelection:
        found = self.table[question]
        if isinstance(found, Exception):
            raise found
        return ContextSelection(found[:top_k], found, rerank_failure=self.failure)


JUDGED = EvaluationCase(id="a", question="a?", relevance={"x": 1})
OTHER = EvaluationCase(id="b", question="b?", relevance={"y": 1})
UNANSWERABLE = EvaluationCase(id="n", question="n?", answerable=False)
UNJUDGED = EvaluationCase(id="u", question="u?")


async def _result(table: dict[str, Any], *cases: EvaluationCase, **options: Any) -> Any:
    selector: Any = _Selector(table, **options)
    return await run_strategy(_set(*cases), HYBRID, selector, k_values=[1, 5], top_k=5)


async def test_missing_judgments_and_unanswerable_questions_are_kept_apart() -> None:
    table = {"a?": _found("x"), "n?": [], "u?": _found("z", "z")}
    result = await _result(table, JUDGED, UNANSWERABLE, UNJUDGED)
    assert (result.judged, result.unanswerable, result.unjudged) == (1, 1, 1)
    assert result.metrics["mrr"] == 1.0  # not diluted by questions nobody can score
    assert result.unanswerable_empty_rate == 1.0
    assert result.empty_rate == 0.0
    assert result.duplicate_rate == pytest.approx(0.5 / 3)


async def test_failed_questions_count_as_zero() -> None:
    table = {"a?": _found("x"), "b?": VectorStoreError("down")}
    result = await _result(table, JUDGED, OTHER)
    assert result.failed == 1
    assert result.metrics["mrr"] == 0.5
    assert result.cases[1].problem == "VectorStoreError: down"


async def test_programming_errors_are_not_swallowed() -> None:
    with pytest.raises(KeyError):
        await _result({}, JUDGED)


async def test_reranker_fallback_is_reported_as_degraded() -> None:
    result = await _result({"a?": _found("x")}, JUDGED, failure="timeout")
    assert (result.degraded, result.failed) == (1, 0)
    assert result.cases[0].problem == "reranking: timeout"


async def test_no_judged_question_at_all() -> None:
    result = await _result({"n?": [], "u?": []}, UNANSWERABLE, UNJUDGED)
    assert result.metrics == {} and result.by_category == {}


def test_holm_adjustment() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.9, 0.8]) == [1.0, 1.0]
    assert holm([]) == []


async def test_comparison_is_paired_and_refuses_other_questions() -> None:
    good = await _result({"a?": _found("x"), "b?": _found("y")}, JUDGED, OTHER)
    poor = await _result({"a?": _found("x"), "b?": _found("z", "y")}, JUDGED, OTHER)
    [pair] = compare(poor, [good], ["mrr"])
    row = pair.metrics[0]
    assert (row.better, row.equal, row.worse) == (1, 1, 0)
    assert row.difference == pytest.approx(0.25)
    assert verdict(row) == "no evidence of a difference"  # one question proves nothing
    with pytest.raises(EvaluationError, match="same questions"):
        compare(good, [await _result({"a?": _found("x")}, JUDGED)], ["mrr"])
    with pytest.raises(EvaluationError, match="not in both"):
        compare(good, [poor], ["ndcg@7"])


async def _experiment(*strategies: RetrievalStrategy, **options: Any) -> ExperimentReport:
    evaluation_set = catalog.load("handbook/dev")
    provider = DeterministicEmbeddingProvider(dimension=384)
    async with memory_backend(evaluation_set.documents, provider, SETTINGS) as backend:
        return await run_experiment(
            evaluation_set,
            strategies,
            backend.selector_for,
            backend=backend.description,
            **options,
        )


def _ranking(report: ExperimentReport) -> Any:
    return [[(i.chunk_id, i.score) for i in c.retrieved] for c in report.strategies[0].cases]


async def test_results_are_deterministic_also_under_concurrency() -> None:
    one = await _experiment(HYBRID)
    many = await _experiment(HYBRID, concurrency=16)
    assert _ranking(one) == _ranking(many)
    assert one.strategies[0].metrics == many.strategies[0].metrics
    assert one.strategies[0].intervals == many.strategies[0].intervals
    assert (one.dataset, one.backend) == (many.dataset, many.backend)


async def test_report_round_trip_and_comparison(tmp_path: Path) -> None:
    report = await _experiment(HYBRID, LEXICAL)
    save_report(report, tmp_path / "sub/r.json")
    save_report(report, tmp_path / "r.md")
    loaded = load_report(tmp_path / "sub/r.json")
    assert loaded == report
    assert (tmp_path / "r.md").read_text(encoding="utf-8").strip() == to_markdown(report)
    text = to_markdown(report)
    for expected in (
        report.dataset["fingerprint"][:16],
        report.backend["embedding_space"]["fingerprint"][:16],
        "deterministic-v1",
        "nDCG@5 by category",
        "Compared with `hybrid`",
        "p95 ms",
    ):
        assert expected in text
    pair = compare_reports(loaded, report, "lexical", "hybrid")
    assert pair.metrics[0].better > pair.metrics[0].worse
    other = report.model_copy(update={"dataset": {**report.dataset, "fingerprint": "0"}})
    with pytest.raises(EvaluationError, match="different questions"):
        compare_reports(report, other, "lexical")
    with pytest.raises(EvaluationError, match="no strategy 'nope'"):
        compare_reports(report, loaded, "nope")


@pytest.mark.parametrize("content", ["", "[]", "{}", '{"schema_version": 1}', "\x80"])
def test_files_that_are_not_reports(tmp_path: Path, content: str) -> None:
    path = tmp_path / "r.json"
    path.write_bytes(content.encode("latin-1"))
    with pytest.raises(EvaluationError):
        load_report(path)


@pytest.mark.parametrize(
    "options",
    [{"k_values": [0]}, {"k_values": []}, {"top_k": 1}, {"concurrency": 0}, {"baseline": "x"}],
)
async def test_invalid_options(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        await _experiment(HYBRID, **options)
    with pytest.raises(ValueError, match="distinct"):
        await _experiment(HYBRID, HYBRID)


async def test_sentences_are_searched_separately_and_added_up() -> None:
    expanding = STRATEGIES["hybrid-score-multi-query"]
    plain = STRATEGIES["hybrid-score"]
    report = await _experiment(plain, expanding)
    single, several = report.strategies
    assert single.model_calls_per_query["query_embeddings"] == 1.0
    assert several.model_calls_per_query["query_embeddings"] > 1.0
    for before, after in zip(single.cases, several.cases, strict=True):
        if len(split_question(before.question)) == 1:
            assert before.retrieved == after.retrieved
    assert split_question("One  thing. Another? ") == [
        "One thing. Another?",
        "One thing.",
        "Another?",
    ]
    assert len(split_question("A. " * 30)) == MAX_QUERIES
    with pytest.raises(ValueError, match="choose one"):
        RetrievalStrategy(name="x", query_expansion="sentences", reranker="deterministic")


def test_fingerprint_identifies_the_configuration_not_the_name() -> None:
    assert HYBRID.fingerprint == RetrievalStrategy(name="other").fingerprint
    assert HYBRID.fingerprint != RetrievalStrategy(name="hybrid", rrf_k=10).fingerprint


async def test_reported_cost_counts_what_the_reranker_read() -> None:
    """Not the candidates retrieved for it, which it may not see."""
    reranking = HYBRID.model_copy(
        update={"name": "r", "reranker": "deterministic", "rerank_candidate_k": 7}
    )
    report = await _experiment(HYBRID, reranking)
    without, result = report.strategies
    assert without.model_calls_per_query["reranked_pairs"] == 0.0
    assert result.model_calls_per_query["reranked_pairs"] == 7.0
    assert result.cases[0].candidates == 20


def test_configured_strategy_follows_the_settings() -> None:
    settings = Settings(
        _env_file=None,
        hybrid_enabled=True,
        default_search_strategy="hybrid",
        rrf_k=11,
        reranking_enabled=True,
        reranker_provider="cross_encoder",
        reranker_model="m",
    )
    strategy = configured_strategy(settings)
    assert (strategy.search, strategy.rrf_k) == (SearchStrategy.HYBRID, 11)
    assert (strategy.reranker, strategy.reranker_model) == ("cross_encoder", "m")
    assert configured_strategy(SETTINGS).search == SearchStrategy.DENSE
    assert configured_strategy(SETTINGS).reranker == "none"
    [named] = select_strategies(["hybrid-score-rerank"], settings)
    assert named.reranker_model == "m"  # reports name the model
    with pytest.raises(EvaluationError, match="Unknown strategy 'nope'"):
        select_strategies(["nope"], SETTINGS)


def test_report_schema_is_plain_json() -> None:
    assert json.dumps(HYBRID.model_dump(mode="json"))
