"""Compare retrieval strategies on one evaluation set under identical conditions.

Every strategy answers the same questions through :class:`ContextSelector` and
:class:`RetrievalService`, the code production uses. Ranks count returned *chunks*, because
that is what a language model gets to read: two chunks of one document take two places, and
the second one adds nothing.
"""

import asyncio
import hashlib
import json
import logging
import platform
import time
from collections.abc import Awaitable, Callable, Iterable, Sequence
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from os import cpu_count
from statistics import fmean
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ragforge.domain.enums import SearchStrategy
from ragforge.domain.exceptions import EvaluationError, RAGForgeError
from ragforge.domain.models import EvaluationCase, RetrievedChunk, TenantContext
from ragforge.evaluation.catalog import EvaluationSet
from ragforge.evaluation.metrics import (
    bootstrap_mean_interval,
    duplicate_rate,
    paired_randomization_p_value,
    percentile,
    score_ranking,
)
from ragforge.evaluation.multi_query import MultiQuerySelector, split_question
from ragforge.evaluation.passages import found_facts, page_accuracy, score_passages
from ragforge.services.context import ContextSelection, ContextSelector

logger = logging.getLogger(__name__)

REPORT_SCHEMA_VERSION = 1
CaseKind = Literal["judged", "unanswerable", "unjudged"]


class RetrievalStrategy(BaseModel):
    """One retrieval configuration, in terms of the settings production offers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    search: SearchStrategy = SearchStrategy.HYBRID
    hybrid_candidate_k: int = Field(default=20, gt=0)
    fusion: Literal["rrf", "relative_score"] = "rrf"
    rrf_k: int = Field(default=60, gt=0)
    rrf_dense_weight: float = Field(default=1.0, ge=0)
    rrf_lexical_weight: float = Field(default=1.0, ge=0)
    lexical_ranking: str = "weighted"
    reranker: Literal["none", "deterministic", "cross_encoder"] = "none"
    reranker_model: str | None = None
    reranker_weight: float = Field(default=0.5, gt=0, le=1)
    rerank_candidate_k: int = Field(default=20, gt=0)
    query_expansion: Literal["none", "sentences"] = "none"
    adaptive_fusion: bool = False
    drop_near_duplicates: bool = False

    @model_validator(mode="after")
    def _expansion_has_its_own_order(self) -> Self:
        if self.query_expansion != "none" and self.reranker != "none":
            raise ValueError("query_expansion replaces the order of a reranker; choose one")
        return self

    @property
    def fingerprint(self) -> str:
        """Identity of the configuration without its name."""
        values = self.model_dump(mode="json", exclude={"name"})
        for name in ("adaptive_fusion", "drop_near_duplicates"):
            if not values[name]:
                del values[name]  # keeps the identity from before these options existed
        payload = json.dumps(values, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


class RetrievedItem(BaseModel):
    document: str
    chunk_id: str
    score: float
    rerank_score: float | None = None
    grade: int | None = Field(default=None, description="None: not judged for this question")
    page: int | None = None
    evidence: bool | None = Field(default=None, description="Whether it states a needed fact")


class CaseResult(BaseModel):
    """What one strategy returned for one question."""

    case_id: str
    question: str
    kind: CaseKind
    category: str | None = None
    difficulty: str | None = None
    status: Literal["ok", "degraded", "failed"] = "ok"
    problem: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    retrieved: list[RetrievedItem] = Field(default_factory=list)
    duplicate_rate: float = 0.0
    page_accuracy: float | None = None
    context_chars: int = 0
    candidates: int = 0
    reranked_pairs: int = 0
    latency_ms: float = 0.0
    rerank_ms: float = 0.0


class LatencySummary(BaseModel):
    mean: float = 0.0
    p50: float = 0.0
    p95: float = 0.0
    p99: float = 0.0
    max: float = 0.0


class StrategyResult(BaseModel):
    """Aggregates of one strategy; ranking metrics average the judged questions only."""

    strategy: RetrievalStrategy
    fingerprint: str
    metrics: dict[str, float]
    intervals: dict[str, tuple[float, float]] = Field(description="95% bootstrap intervals")
    by_category: dict[str, dict[str, float]] = Field(default_factory=dict)
    by_difficulty: dict[str, dict[str, float]] = Field(default_factory=dict)
    judged: int
    unanswerable: int
    unjudged: int
    failed: int
    degraded: int
    empty_rate: float
    unanswerable_empty_rate: float | None
    duplicate_rate: float
    page_accuracy: float | None = Field(
        default=None, description="Share of chunks with evidence that name its printed page"
    )
    context_chars: float = Field(default=0.0, description="Mean length of the selected chunks")
    latency_ms: LatencySummary
    rerank_latency_ms: LatencySummary
    queries_per_second: float
    model_calls_per_query: dict[str, float]
    cases: list[CaseResult]


class MetricComparison(BaseModel):
    metric: str
    baseline: float
    candidate: float
    difference: float
    interval: tuple[float, float] = Field(description="95% interval of the mean difference")
    p_value: float = Field(description="Paired randomization test, not adjusted")
    adjusted_p_value: float = Field(description="Holm-adjusted for all compared strategies")
    better: int
    worse: int
    equal: int


class StrategyComparison(BaseModel):
    baseline: str
    candidate: str
    metrics: list[MetricComparison]


class ExperimentReport(BaseModel):
    """Machine-readable result, complete enough to repeat and to compare the experiment."""

    schema_version: int = REPORT_SCHEMA_VERSION
    created_at: str
    ragforge_version: str
    dataset: dict[str, Any]
    backend: dict[str, Any]
    environment: dict[str, Any]
    k_values: list[int]
    top_k: int
    concurrency: int
    strategies: list[StrategyResult]
    comparisons: list[StrategyComparison] = Field(default_factory=list)

    def result(self, name: str) -> StrategyResult:
        for result in self.strategies:
            if result.strategy.name == name:
                return result
        raise EvaluationError(
            f"The report has no strategy '{name}'; it has "
            f"{', '.join(r.strategy.name for r in self.strategies)}."
        )


type Selector = ContextSelector | MultiQuerySelector
SelectorFactory = Callable[[RetrievalStrategy], Selector]


def _document(item: RetrievedChunk) -> str:
    return str((item.chunk.metadata.extra or {}).get("file_path") or item.chunk.document_id)


def _kind(case: EvaluationCase) -> CaseKind:
    if not case.answerable:
        return "unanswerable"
    return "judged" if any(grade > 0 for grade in case.judgments.values()) else "unjudged"


def score_selection(
    case: EvaluationCase, selection: ContextSelection, k_values: Sequence[int]
) -> CaseResult:
    """Judge one selection. Chunks of unjudged documents count as not relevant."""
    judgments = case.judgments
    documents = [_document(item) for item in selection.chunks]
    kind = _kind(case)
    metrics = score_ranking(documents, judgments, k_values) if kind == "judged" else {}
    found = found_facts(selection.chunks, case.evidence)
    if case.evidence:
        metrics |= score_passages(found, len(case.evidence), k_values)
    return CaseResult(
        case_id=case.id,
        question=case.question,
        kind=kind,
        category=case.category,
        difficulty=case.difficulty,
        status="degraded" if selection.rerank_failure else "ok",
        problem=f"reranking: {selection.rerank_failure}" if selection.rerank_failure else None,
        metrics=metrics,
        retrieved=[
            RetrievedItem(
                document=document,
                chunk_id=str(item.chunk.id),
                score=item.score,
                rerank_score=item.rerank_score,
                grade=judgments.get(document),
                page=item.chunk.metadata.page_number,
                evidence=bool(facts) if case.evidence else None,
            )
            for document, item, facts in zip(documents, selection.chunks, found, strict=True)
        ],
        duplicate_rate=duplicate_rate(documents),
        page_accuracy=page_accuracy(selection.chunks, case.evidence),
        context_chars=sum(len(item.chunk.content) for item in selection.chunks),
        candidates=len(selection.candidates),
        reranked_pairs=selection.reranked_pairs,
        rerank_ms=selection.rerank_seconds * 1000,
    )


def _failed(case: EvaluationCase, exc: Exception, k_values: Sequence[int]) -> CaseResult:
    kind = _kind(case)
    metrics = score_ranking([], case.judgments, k_values) if kind == "judged" else {}
    if case.evidence:
        metrics |= score_passages([], len(case.evidence), k_values)
    return CaseResult(
        case_id=case.id,
        question=case.question,
        kind=kind,
        category=case.category,
        difficulty=case.difficulty,
        status="failed",
        problem=f"{type(exc).__name__}: {exc}",
        # A question without an answer scores 0: leaving it out would reward failing.
        metrics=metrics,
    )


def _latency(values: Sequence[float]) -> LatencySummary:
    if not values:
        return LatencySummary()
    return LatencySummary(
        mean=fmean(values),
        p50=percentile(values, 50),
        p95=percentile(values, 95),
        p99=percentile(values, 99),
        max=max(values),
    )


def _embeddings_per_query(strategy: RetrievalStrategy, cases: Sequence[CaseResult]) -> float:
    if strategy.search == SearchStrategy.SPARSE or not cases:
        return 0.0
    if strategy.query_expansion == "none":
        return 1.0
    return fmean(len(split_question(c.question)) for c in cases)


def _mean_metrics(cases: Iterable[CaseResult]) -> dict[str, float]:
    rows = [case.metrics for case in cases if case.kind == "judged"]
    if not rows:
        return {}
    # Passage metrics exist only if every question names its passages.
    names = [name for name in rows[0] if all(name in row for row in rows)]
    return {name: fmean(row[name] for row in rows) for name in names}


def _grouped(cases: Sequence[CaseResult], attribute: str) -> dict[str, dict[str, float]]:
    names = sorted({getattr(c, attribute) for c in cases if getattr(c, attribute)})
    groups = {
        name: _mean_metrics(c for c in cases if getattr(c, attribute) == name) for name in names
    }
    return {name: metrics for name, metrics in groups.items() if metrics}


def summarize(
    strategy: RetrievalStrategy, cases: Sequence[CaseResult], wall_seconds: float
) -> StrategyResult:
    # In a fixed order, so that the resampling does not depend on the order of the dataset.
    ordered = sorted(cases, key=lambda c: c.case_id)
    judged = [c for c in ordered if c.kind == "judged"]
    unanswerable = [c for c in ordered if c.kind == "unanswerable"]
    metrics = _mean_metrics(ordered)
    answered = [c for c in ordered if c.status != "failed"]
    reranks = strategy.reranker != "none"

    def empty_share(rows: Sequence[CaseResult]) -> float:
        return fmean(not c.retrieved for c in rows) if rows else 0.0

    return StrategyResult(
        strategy=strategy,
        fingerprint=strategy.fingerprint,
        metrics=metrics,
        intervals={
            name: bootstrap_mean_interval([c.metrics[name] for c in judged]) for name in metrics
        },
        by_category=_grouped(ordered, "category"),
        by_difficulty=_grouped(ordered, "difficulty"),
        judged=len(judged),
        unanswerable=len(unanswerable),
        unjudged=len(ordered) - len(judged) - len(unanswerable),
        failed=len(ordered) - len(answered),
        degraded=sum(c.status == "degraded" for c in ordered),
        empty_rate=empty_share([c for c in answered if c.kind != "unanswerable"]),
        unanswerable_empty_rate=(
            empty_share([c for c in answered if c.kind == "unanswerable"]) if unanswerable else None
        ),
        duplicate_rate=fmean(c.duplicate_rate for c in answered) if answered else 0.0,
        page_accuracy=(
            fmean(pages)
            if (pages := [c.page_accuracy for c in answered if c.page_accuracy is not None])
            else None
        ),
        context_chars=fmean(c.context_chars for c in answered) if answered else 0.0,
        latency_ms=_latency([c.latency_ms for c in answered]),
        rerank_latency_ms=_latency([c.rerank_ms for c in answered] if reranks else []),
        queries_per_second=len(ordered) / wall_seconds if wall_seconds > 0 else 0.0,
        model_calls_per_query={
            "query_embeddings": _embeddings_per_query(strategy, ordered),
            "reranked_pairs": fmean(c.reranked_pairs for c in answered) if answered else 0.0,
            "llm": 0.0,
        },
        cases=list(cases),
    )


async def run_strategy(
    evaluation_set: EvaluationSet,
    strategy: RetrievalStrategy,
    selector: Selector,
    *,
    k_values: Sequence[int],
    top_k: int,
    tenant: TenantContext | None = None,
    concurrency: int = 1,
) -> StrategyResult:
    """Answer every question once; one that fails is recorded and does not stop the run."""
    cases = evaluation_set.dataset.cases
    limit = asyncio.Semaphore(concurrency)

    async def one(case: EvaluationCase) -> CaseResult:
        async with limit:
            started = time.perf_counter()
            try:
                selection = await selector.select(
                    case.question,
                    top_k,
                    search_strategy=strategy.search,
                    tenant=tenant,
                )
            except (RAGForgeError, OSError, TimeoutError) as exc:
                logger.warning("Question %s failed: %s", case.id, type(exc).__name__)
                result = _failed(case, exc, k_values)
            else:
                result = score_selection(case, selection, k_values)
            result.latency_ms = (time.perf_counter() - started) * 1000
            return result

    # Loads models, opens connections and fills caches outside the measurement.
    try:
        await selector.select(
            cases[0].question,
            top_k,
            search_strategy=strategy.search,
            tenant=tenant,
        )
    except (RAGForgeError, OSError, TimeoutError):
        logger.warning("The warm-up question of strategy %s failed", strategy.name)
    started = time.perf_counter()
    results = await asyncio.gather(*(one(case) for case in cases))
    return summarize(strategy, results, time.perf_counter() - started)


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm's step-down adjustment: controls false positives over several comparisons."""
    adjusted = [0.0] * len(p_values)
    highest = 0.0
    for position, index in enumerate(sorted(range(len(p_values)), key=lambda i: p_values[i])):
        highest = max(highest, min(1.0, (len(p_values) - position) * p_values[index]))
        adjusted[index] = highest
    return adjusted


def compare(
    baseline: StrategyResult, candidates: Sequence[StrategyResult], metrics: Sequence[str]
) -> list[StrategyComparison]:
    """Paired comparison: each question is its own control.

    Raises:
        EvaluationError: the strategies did not answer the same questions.
    """

    def judged(result: StrategyResult) -> dict[str, dict[str, float]]:
        return {c.case_id: c.metrics for c in result.cases if c.kind == "judged"}

    base = judged(baseline)
    pairs: list[StrategyComparison] = []
    for result in candidates:
        other = judged(result)
        if other.keys() != base.keys():
            raise EvaluationError(
                f"'{result.strategy.name}' and '{baseline.strategy.name}' were not measured on "
                "the same questions."
            )
        rows = []
        for metric in metrics:
            if not base or any(metric not in row for row in (*base.values(), *other.values())):
                raise EvaluationError(f"Metric '{metric}' is not in both results.")
            differences = [other[key][metric] - base[key][metric] for key in sorted(base)]
            p_value = paired_randomization_p_value(differences)
            rows.append(
                MetricComparison(
                    metric=metric,
                    baseline=baseline.metrics[metric],
                    candidate=result.metrics[metric],
                    difference=fmean(differences),
                    interval=bootstrap_mean_interval(differences),
                    p_value=p_value,
                    adjusted_p_value=p_value,
                    better=sum(d > 1e-12 for d in differences),
                    worse=sum(d < -1e-12 for d in differences),
                    equal=sum(abs(d) <= 1e-12 for d in differences),
                )
            )
        pairs.append(
            StrategyComparison(
                baseline=baseline.strategy.name, candidate=result.strategy.name, metrics=rows
            )
        )
    for i in range(len(metrics)):
        for pair, p_value in zip(
            pairs, holm([pair.metrics[i].p_value for pair in pairs]), strict=True
        ):
            pair.metrics[i].adjusted_p_value = p_value
    return pairs


def default_metrics(k_values: Sequence[int], available: Iterable[str] | None = None) -> list[str]:
    """The metrics decisions are based on, at the largest K.

    ``available``: metrics of a result; adds those about passages if it has them.
    """
    k = max(k_values)
    passages = [f"passage_recall@{k}", "passage_mrr"]
    known = set(available or ())
    return [
        f"recall@{k}",
        "mrr",
        f"ndcg@{k}",
        f"precision@{k}",
        *(name for name in passages if name in known),
    ]


def _package_version() -> str:
    try:
        return version("ragforge")
    except PackageNotFoundError:
        return "unknown"


async def run_experiment(
    evaluation_set: EvaluationSet,
    strategies: Sequence[RetrievalStrategy],
    selector_for: SelectorFactory,
    *,
    backend: dict[str, Any],
    k_values: Sequence[int] = (1, 3, 5),
    top_k: int | None = None,
    baseline: str | None = None,
    tenant: TenantContext | None = None,
    concurrency: int = 1,
    progress: Callable[[str], Awaitable[None] | None] | None = None,
) -> ExperimentReport:
    """Run the strategies one after the other and compare them with ``baseline``.

    Args:
        evaluation_set: Questions, judgments and corpus.
        strategies: Configurations with distinct names.
        selector_for: Builds the production components of a strategy.
        backend: Description of the index and models, copied into the report.
        k_values: Cutoffs of the ranking metrics.
        top_k: Chunks to select per question (default: the largest cutoff).
        baseline: Name of the strategy to compare with (default: the first one).
        tenant: Scope of tenant retrieval; None for an in-memory index.
        concurrency: Questions in flight; latencies are only comparable at the same value.
        progress: Called with the name of each strategy before it runs.
    """
    names = [s.name for s in strategies]
    if not names or len(set(names)) != len(names):
        raise ValueError("At least one strategy is required and names must be distinct.")
    ks = sorted(set(k_values))
    if not ks or ks[0] <= 0:
        raise ValueError(f"k_values must be positive integers, got {list(k_values)}")
    depth = max(ks) if top_k is None else top_k
    if depth < max(ks):
        raise ValueError(f"top_k ({depth}) must be at least the largest K ({max(ks)}).")
    if concurrency <= 0:
        raise ValueError("concurrency must be positive.")
    if baseline is not None and baseline not in names:
        raise ValueError(f"The baseline '{baseline}' is not among the strategies.")
    results: list[StrategyResult] = []
    for strategy in strategies:
        if progress is not None:
            waiting = progress(strategy.name)
            if waiting is not None:
                await waiting
        results.append(
            await run_strategy(
                evaluation_set,
                strategy,
                selector_for(strategy),
                k_values=ks,
                top_k=depth,
                tenant=tenant,
                concurrency=concurrency,
            )
        )
    reference = next(r for r in results if r.strategy.name == (baseline or names[0]))
    others = [r for r in results if r is not reference]
    return ExperimentReport(
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        ragforge_version=_package_version(),
        dataset=evaluation_set.identity,
        backend=backend,
        environment={
            "python": platform.python_version(),
            "platform": platform.system(),
            "machine": platform.machine(),
            "cpus": cpu_count(),
        },
        k_values=ks,
        top_k=depth,
        concurrency=concurrency,
        strategies=results,
        comparisons=(
            compare(reference, others, default_metrics(ks, reference.metrics))
            if others and reference.judged
            else []
        ),
    )
