"""Human-readable (Markdown) and machine-readable (JSON) experiment reports."""

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ragforge.domain.exceptions import DocumentNotFoundError, EvaluationError
from ragforge.evaluation.experiment import (
    REPORT_SCHEMA_VERSION,
    CaseResult,
    ExperimentReport,
    MetricComparison,
    StrategyComparison,
    StrategyResult,
    compare,
    default_metrics,
)


def save_report(report: ExperimentReport, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = (
        to_markdown(report) if target.suffix.lower() == ".md" else report.model_dump_json(indent=1)
    )
    target.write_text(text + "\n", encoding="utf-8", newline="\n")


def load_report(path: str | Path) -> ExperimentReport:
    """Read a JSON report.

    Raises:
        DocumentNotFoundError: no such file.
        EvaluationError: not a report, or one of another schema version.
    """
    target = Path(path)
    if not target.is_file():
        raise DocumentNotFoundError(f"Report not found: {target}")
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
        found = payload.get("schema_version") if isinstance(payload, dict) else None
        if found != REPORT_SCHEMA_VERSION:
            raise EvaluationError(
                f"'{target.name}' is not an evaluation report of schema version "
                f"{REPORT_SCHEMA_VERSION} (found: {found})."
            )
        return ExperimentReport.model_validate(payload)
    except (UnicodeDecodeError, json.JSONDecodeError, ValidationError) as exc:
        raise EvaluationError(f"'{target.name}' is not a valid evaluation report.") from exc


def compare_reports(
    before: ExperimentReport, after: ExperimentReport, strategy: str, baseline: str | None = None
) -> StrategyComparison:
    """Compare a strategy of one report with one of another report.

    Raises:
        EvaluationError: questions, judgments, corpus or the number of chunks differ, so the
            numbers do not measure the same thing.
    """
    for key, what in (
        ("fingerprint", "questions or judgments"),
        ("corpus_fingerprint", "corpora"),
    ):
        if before.dataset.get(key) != after.dataset.get(key):
            raise EvaluationError(f"The reports were made with different {what}.")
    if (before.k_values, before.top_k) != (after.k_values, after.top_k):
        raise EvaluationError("The reports were made with different K values or top_k.")
    base = before.result(baseline or strategy)
    candidate = after.result(strategy)
    metrics = default_metrics(before.k_values, set(base.metrics) & set(candidate.metrics))
    return compare(base, [candidate], metrics)[0]


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    def cell(value: Any) -> str:
        text = f"{value:.3f}" if isinstance(value, float) else str(value)
        return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")

    return [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
        *("| " + " | ".join(cell(v) for v in row) + " |" for row in rows),
        "",
    ]


def verdict(row: MetricComparison) -> str:
    """'better' or 'worse' only where chance is an unlikely explanation (5% level)."""
    if row.adjusted_p_value >= 0.05:
        return "no evidence of a difference"
    return "better" if row.difference > 0 else "worse"


def comparison_table(comparisons: Sequence[StrategyComparison]) -> list[str]:
    rows = [
        (
            pair.candidate,
            row.metric,
            row.baseline,
            row.candidate,
            f"{row.difference:+.3f}",
            f"{row.interval[0]:+.3f} to {row.interval[1]:+.3f}",
            f"{row.adjusted_p_value:.4f}",
            f"{row.better}/{row.equal}/{row.worse}",
            verdict(row),
        )
        for pair in comparisons
        for row in pair.metrics
    ]
    header = ("Strategy", "Metric", "Baseline", "Value", "Difference", "95% interval")
    return _table((*header, "p (adjusted)", "Better/equal/worse", "Verdict"), rows)


def _case_line(case: CaseResult) -> str:
    found = ", ".join(
        f"{item.document}{'' if item.grade is None else f' ({item.grade})'}"
        for item in case.retrieved
    )
    problem = f" [{case.status}: {case.problem}]" if case.problem else ""
    return f"- `{case.case_id}` {case.question}{problem}: {found or 'nothing found'}"


def weakest_cases(result: StrategyResult, metric: str, limit: int = 10) -> list[CaseResult]:
    judged = [c for c in result.cases if c.kind == "judged" and c.metrics[metric] < 1]
    return sorted(judged, key=lambda c: (c.metrics[metric], c.case_id))[:limit]


def to_markdown(report: ExperimentReport) -> str:
    """The complete result except the per-question details of every strategy (in the JSON)."""
    dataset, k = report.dataset, max(report.k_values)
    split = f"/{dataset['split']}" if dataset.get("split") else ""
    space = report.backend.get("embedding_space", {})
    lines = [
        f"# Retrieval evaluation: {dataset['name']}{split} {dataset['version']}",
        "",
        f"- Created: {report.created_at} with RAGForge {report.ragforge_version}",
        f"- Questions: {dataset['cases']} (fingerprint `{dataset['fingerprint'][:16]}`)",
        f"- Corpus: {dataset['documents']} documents "
        f"(fingerprint `{dataset['corpus_fingerprint'][:16]}`)",
        f"- Index: {report.backend.get('vector_index')}; {report.backend.get('lexical_index')}; "
        f"chunking: {report.backend.get('chunking', 'as ingested')}",
        f"- Embedding space: {space.get('provider')} {space.get('model')}, "
        f"{space.get('dimension')} dimensions (`{str(space.get('fingerprint'))[:16]}`)",
        f"- Chunks per question: {report.top_k}; questions in flight: {report.concurrency}; "
        f"{report.environment.get('cpus')} CPUs, {report.environment.get('platform')}",
        "",
        "## Ranking quality",
        "",
    ]
    names = [
        f"recall@{k}",
        f"hit_rate@{k}",
        "mrr",
        "mrr_best",
        "map",
        f"ndcg@{k}",
        f"precision@{k}",
    ]
    if any("passage_mrr" in r.metrics for r in report.strategies):
        names += [f"passage_recall@{k}", "passage_mrr"]
    lines += _table(
        ("Strategy", *names),
        (
            (r.strategy.name, *(r.metrics.get(name, "n/a") for name in names))
            for r in report.strategies
        ),
    )
    if report.comparisons:
        lines += [f"## Compared with `{report.comparisons[0].baseline}`", ""]
        lines += comparison_table(report.comparisons)
    main, name = f"ndcg@{k}", f"nDCG@{k}"
    if f"passage_recall@{k}" in names:
        main, name = f"passage_recall@{k}", f"Passage recall@{k}"
    for title, attribute in (("category", "by_category"), ("difficulty", "by_difficulty")):
        groups = sorted({g for r in report.strategies for g in getattr(r, attribute)})
        if groups:
            lines += [f"## {name} by {title}", ""]
            lines += _table(
                ("Strategy", *groups),
                (
                    (
                        r.strategy.name,
                        *(getattr(r, attribute)[g].get(main, "n/a") for g in groups),
                    )
                    for r in report.strategies
                ),
            )
    lines += ["## Cost and reliability", ""]
    lines += _table(
        (
            "Strategy",
            "p50 ms",
            "p95 ms",
            "p99 ms",
            "Reranking p50 ms",
            "Queries/s",
            "Embeddings/query",
            "Reranked pairs/query",
            "LLM calls/query",
            "Failed",
            "Degraded",
            "Empty",
            "Empty without answer",
            "Duplicates",
            "Characters/question",
            "Page correct",
        ),
        (
            (
                r.strategy.name,
                *(f"{v:.0f}" for v in (r.latency_ms.p50, r.latency_ms.p95, r.latency_ms.p99)),
                f"{r.rerank_latency_ms.p50:.0f}",
                f"{r.queries_per_second:.1f}",
                *(f"{v:g}" for v in r.model_calls_per_query.values()),
                r.failed,
                r.degraded,
                r.empty_rate,
                "n/a" if r.unanswerable_empty_rate is None else r.unanswerable_empty_rate,
                r.duplicate_rate,
                f"{r.context_chars:.0f}",
                "n/a" if r.page_accuracy is None else r.page_accuracy,
            )
            for r in report.strategies
        ),
    )
    lines += ["## Configurations", ""]
    for r in report.strategies:
        settings = r.strategy.model_dump(mode="json", exclude={"name"}, exclude_none=True)
        lines.append(f"- `{r.strategy.name}` (`{r.fingerprint}`): `{json.dumps(settings)}`")
    lines.append("")
    for r in report.strategies:
        problems = [c for c in r.cases if c.status != "ok"]
        weakest = weakest_cases(r, f"ndcg@{k}")
        if problems:
            lines += [f"## Failed or degraded: {r.strategy.name}", ""]
            lines += [*map(_case_line, problems), ""]
        if weakest:
            lines += [f"## Weakest questions: {r.strategy.name}", ""]
            lines += [*map(_case_line, weakest), ""]
    return "\n".join(lines).rstrip()
