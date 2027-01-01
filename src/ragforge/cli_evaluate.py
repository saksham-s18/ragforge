"""``ragforge evaluate``: datasets, experiments, comparisons and answer evaluation.

``evaluate retrieval`` (one dataset against a file-based index) stays in ``ragforge.cli``.
Results go to standard output or files, progress and errors to standard error.
"""

import argparse
import asyncio
import json
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import UUID

from ragforge.core.config import Settings, get_settings
from ragforge.core.logging import setup_logging
from ragforge.core.pricing import LLMPrices
from ragforge.domain.exceptions import RAGForgeError
from ragforge.domain.models import TenantContext
from ragforge.evaluation import catalog
from ragforge.ports.llm import BaseLLMProvider

logger = logging.getLogger(__name__)

GATE_FAILED = 2
COMMANDS = frozenset(
    {
        "datasets",
        "validate",
        "strategies",
        "run",
        "compare",
        "show",
        "answers",
        "import-beir",
        "import-files",
    }
)


def _k_values(text: str) -> list[int]:
    try:
        values = sorted({int(part) for part in text.split(",") if part.strip()})
    except ValueError:
        values = []
    if not values or values[0] <= 0:
        raise argparse.ArgumentTypeError(f"expected positive integers like 1,3,5, got {text!r}")
    return values


def _minimum(text: str) -> tuple[str, float]:
    name, separator, value = text.partition("=")
    try:
        if separator and name:
            return name.strip(), float(value)
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(f"expected METRIC=VALUE like ndcg@5=0.7, got {text!r}")


def _positive(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def register_commands(sub: Any) -> None:
    """Attach the commands to the ``evaluate`` parser."""
    datasets = sub.add_parser("datasets", help="List the built-in evaluation datasets.")
    datasets.add_argument("--json", action="store_true", help="Emit JSON.")

    validate = sub.add_parser(
        "validate", help="Check datasets: ids, judgments, passages, overlap of dev and test."
    )
    validate.add_argument("datasets", nargs="*", help="Built-in name or file (default: all).")

    strategies = sub.add_parser("strategies", help="List the retrieval strategies.")
    strategies.add_argument("--json", action="store_true", help="Emit JSON.")

    def index_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("dataset", help="Built-in name (see 'datasets') or dataset file.")
        parser.add_argument(
            "--backend",
            choices=["memory", "collection"],
            default="memory",
            help=(
                "memory: index the corpus in this process. collection: read a tenant "
                "collection that already holds the corpus, through PostgreSQL and Qdrant."
            ),
        )
        parser.add_argument(
            "--provider",
            choices=["deterministic", "fastembed"],
            help="Embedding provider (default: from the configuration).",
        )
        parser.add_argument(
            "--chunking",
            choices=["structure", "characters"],
            default="structure",
            help=(
                "structure: as ingestion does it, along sections and tables where the corpus "
                "has them. characters: fixed windows (memory backend only)."
            ),
        )
        tenant = parser.add_mutually_exclusive_group()
        tenant.add_argument("--tenant-id", type=UUID, help="Tenant UUID (collection backend).")
        tenant.add_argument("--tenant-slug", help="Tenant slug (collection backend).")
        collection = parser.add_mutually_exclusive_group()
        collection.add_argument("--collection-id", type=UUID, help="Collection UUID.")
        collection.add_argument("--collection", help="Collection name within the tenant.")
        parser.add_argument("--output", "-o", type=Path, help="Write the full report as JSON.")

    run = sub.add_parser("run", help="Compare retrieval strategies on a dataset.")
    index_arguments(run)
    run.add_argument(
        "--strategy",
        "-s",
        action="append",
        dest="strategies",
        help="Strategy to measure; repeat it to compare (default: configured).",
    )
    run.add_argument("--baseline", help="Strategy to compare with (default: the first).")
    run.add_argument("-k", "--k-values", type=_k_values, default=[1, 3, 5], help="Default: 1,3,5.")
    run.add_argument("--top-k", type=_positive, help="Chunks per question (default: largest K).")
    run.add_argument(
        "--concurrency", type=_positive, default=1, help="Questions in flight (default: 1)."
    )
    run.add_argument("--markdown", type=Path, help="Write a readable report as Markdown.")
    run.add_argument("--json", action="store_true", help="Print JSON instead of Markdown.")
    run.add_argument(
        "--min",
        type=_minimum,
        action="append",
        default=[],
        metavar="METRIC=VALUE",
        help=f"Exit {GATE_FAILED} if any strategy scores lower, e.g. ndcg@5=0.7. Repeatable.",
    )

    compare = sub.add_parser("compare", help="Compare a strategy between two JSON reports.")
    compare.add_argument("before", type=Path)
    compare.add_argument("after", type=Path)
    compare.add_argument("--strategy", "-s", required=True, help="Strategy of the later report.")
    compare.add_argument("--baseline", help="Strategy of the earlier report (default: the same).")
    compare.add_argument("--json", action="store_true", help="Emit JSON.")
    compare.add_argument(
        "--fail-if-worse",
        action="store_true",
        help=f"Exit {GATE_FAILED} if a metric is significantly worse.",
    )

    show = sub.add_parser("show", help="Per-question results of a JSON report.")
    show.add_argument("report", type=Path)
    show.add_argument("--strategy", "-s", help="Default: the first strategy.")
    show.add_argument("--case", action="append", dest="cases", help="Question id. Repeatable.")
    show.add_argument("--category", help="Only this category.")
    show.add_argument("--problems", action="store_true", help="Only failed or degraded ones.")
    show.add_argument("--worst", type=_positive, help="Only the N lowest by nDCG.")
    show.add_argument("--json", action="store_true", help="Emit JSON.")

    answers = sub.add_parser("answers", help="Evaluate grounding and citations of answers.")
    index_arguments(answers)
    answers.add_argument("--strategy", "-s", default="configured", help="Default: configured.")
    answers.add_argument("--top-k", type=_positive, default=5, help="Context chunks (default: 5).")
    answers.add_argument(
        "--generator",
        choices=["extractive", "configured"],
        default="extractive",
        help=(
            "extractive: a deterministic stand-in, offline. configured: the LLM provider of "
            "the settings; sends questions and corpus to it and may cost money."
        ),
    )
    answers.add_argument(
        "--judge",
        action="store_true",
        help="Also grade with the configured LLM provider (one paid call per answer).",
    )
    answers.add_argument(
        "--prompt-version",
        choices=["1", "2"],
        help="Prompt of the answers (default: of the settings).",
    )
    answers.add_argument(
        "--claim-check",
        choices=["lexical", "llm"],
        help="How claims are checked with prompt version 2 (default: of the settings).",
    )
    answers.add_argument(
        "--max-cost-usd",
        type=float,
        default=1.0,
        help="Stop before the estimated cost of all model calls exceeds this (default: 1).",
    )
    answers.add_argument("--judge-model", help="Model of the judge (default: of the settings).")
    answers.add_argument("--json", action="store_true", help="Print the full report as JSON.")

    files = sub.add_parser(
        "import-files", help="Make a corpus from downloaded PDF, DOCX, HTML or text files."
    )
    files.add_argument("sources", type=Path, help="JSON list of the files with checksums.")
    files.add_argument("directory", type=Path, help="Where the downloaded files are.")
    files.add_argument("target", type=Path, help="Corpus file to write, e.g. corpus.jsonl.")

    beir = sub.add_parser("import-beir", help="Convert an unpacked BEIR dataset.")
    beir.add_argument("source", type=Path, help="Directory with corpus.jsonl and qrels/.")
    beir.add_argument("target", type=Path, help="New dataset directory.")
    beir.add_argument("--name", required=True)
    beir.add_argument("--dev-split", default="train", help="Qrels used as dev (default: train).")


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=1, ensure_ascii=False, default=str))


def _list_datasets(args: argparse.Namespace) -> int:
    rows = []
    for name in catalog.builtin_names():
        loaded = catalog.load(name)
        categories: dict[str, int] = {}
        for case in loaded.dataset.cases:
            categories[case.category or "none"] = categories.get(case.category or "none", 0) + 1
        rows.append(
            {
                "reference": name,
                "description": loaded.dataset.description,
                **loaded.identity,
                "categories": categories,
            }
        )
    if args.json:
        _print_json(rows)
        return 0
    for row in rows:
        print(f"{row['reference']}  version {row['version']}")
        print(f"  {row['description']}")
        print(f"  {row['cases']} questions, {row['documents']} documents")
        print(f"  {', '.join(f'{k}: {v}' for k, v in row['categories'].items())}")
        print(f"  fingerprint {row['fingerprint']}")
    return 0


def _validate(args: argparse.Namespace) -> int:
    failed = False
    for name in args.datasets or catalog.builtin_names():
        try:
            identity = catalog.load(name).identity
        except RAGForgeError as exc:
            failed = True
            print(f"INVALID  {name}: {exc}")
        else:
            print(f"valid    {name}: {identity['cases']} questions, {identity['fingerprint']}")
    return 1 if failed else 0


def _list_strategies(args: argparse.Namespace, settings: Settings) -> int:
    from ragforge.evaluation.strategies import DESCRIPTIONS, select_strategies

    strategies = select_strategies(list(DESCRIPTIONS), settings)
    if args.json:
        _print_json([s.model_dump(mode="json") for s in strategies])
        return 0
    for strategy in strategies:
        print(f"{strategy.name:<24} {DESCRIPTIONS[strategy.name]}")
    return 0


@asynccontextmanager
async def _backend(
    args: argparse.Namespace, settings: Settings, evaluation_set: catalog.EvaluationSet
) -> AsyncIterator[Any]:
    from ragforge.adapters.chunkers import DeterministicChunker
    from ragforge.api.dependencies import get_embedding_provider
    from ragforge.evaluation.backends import collection_backend, memory_backend
    from ragforge.services.distributed_ingestion import derive_collection_uuid, derive_tenant_uuid

    tenant_given = args.tenant_id or args.tenant_slug
    collection_given = args.collection_id or args.collection
    if args.backend == "memory":
        if tenant_given or collection_given:
            raise ValueError("Tenant and collection need --backend collection.")
        provider = get_embedding_provider(settings)
        chunker = DeterministicChunker() if args.chunking == "characters" else None
        async with memory_backend(evaluation_set.documents, provider, settings, chunker) as backend:
            yield backend
        return
    if args.chunking != "structure":
        raise ValueError("--chunking needs --backend memory: a collection is already chunked.")
    if not (tenant_given and collection_given):
        raise ValueError(
            "--backend collection needs --tenant-id or --tenant-slug and --collection-id or "
            "--collection."
        )
    tenant_id = args.tenant_id or derive_tenant_uuid(args.tenant_slug)
    context = TenantContext(
        tenant_id=tenant_id,
        collection_id=args.collection_id or derive_collection_uuid(tenant_id, args.collection),
    )
    provider = get_embedding_provider(settings)
    async with collection_backend(evaluation_set, context, provider, settings) as backend:
        yield backend


async def _run(args: argparse.Namespace, settings: Settings) -> int:
    from ragforge.evaluation.experiment import run_experiment
    from ragforge.evaluation.reports import save_report, to_markdown
    from ragforge.evaluation.strategies import CONFIGURED, select_strategies

    strategies = select_strategies(args.strategies or [CONFIGURED], settings)
    evaluation_set = catalog.load(args.dataset)
    if evaluation_set.dataset.split == "test":
        print(
            "Note: held-out questions. Use them to confirm a decision, not to make it.",
            file=sys.stderr,
        )
    async with _backend(args, settings, evaluation_set) as backend:
        report = await run_experiment(
            evaluation_set,
            strategies,
            backend.selector_for,
            backend=backend.description,
            k_values=args.k_values,
            top_k=args.top_k,
            baseline=args.baseline,
            tenant=backend.tenant,
            concurrency=args.concurrency,
            progress=lambda name: print(f"Measuring {name} ...", file=sys.stderr),
        )
    for path in (args.output, args.markdown):
        if path is not None:
            save_report(report, path)
            print(f"Written: {path}", file=sys.stderr)
    print(report.model_dump_json(indent=1) if args.json else to_markdown(report))
    failures = []
    for result in report.strategies:
        if result.failed:
            failures.append(f"{result.strategy.name}: {result.failed} question(s) failed")
        for metric, minimum in args.min:
            if metric not in result.metrics:
                raise ValueError(
                    f"Unknown metric '{metric}'. Available: {', '.join(sorted(result.metrics))}."
                )
            if result.metrics[metric] < minimum:
                failures.append(
                    f"{result.strategy.name}: {metric} {result.metrics[metric]:.4f} < {minimum}"
                )
    if failures:
        print("\n".join(f"[FAILED] {failure}" for failure in failures), file=sys.stderr)
        return GATE_FAILED
    return 0


def _compare(args: argparse.Namespace) -> int:
    from ragforge.evaluation.reports import (
        compare_reports,
        comparison_table,
        load_report,
        verdict,
    )

    comparison = compare_reports(
        load_report(args.before), load_report(args.after), args.strategy, args.baseline
    )
    if args.json:
        _print_json(comparison.model_dump(mode="json"))
    else:
        print("\n".join(comparison_table([comparison])))
    worse = [row.metric for row in comparison.metrics if verdict(row) == "worse"]
    if args.fail_if_worse and worse:
        print(f"[FAILED] Significantly worse: {', '.join(worse)}", file=sys.stderr)
        return GATE_FAILED
    return 0


def _show(args: argparse.Namespace) -> int:
    from ragforge.evaluation.reports import load_report

    report = load_report(args.report)
    result = report.result(args.strategy or report.strategies[0].strategy.name)
    metric = f"ndcg@{max(report.k_values)}"
    cases = result.cases
    if args.cases:
        unknown = set(args.cases) - {c.case_id for c in cases}
        if unknown:
            raise ValueError(f"The report has no question '{min(unknown)}'.")
        cases = [c for c in cases if c.case_id in args.cases]
    if args.category:
        cases = [c for c in cases if c.category == args.category]
    if args.problems:
        cases = [c for c in cases if c.status != "ok"]
    if args.worst:
        judged = [c for c in cases if c.kind == "judged"]
        cases = sorted(judged, key=lambda c: (c.metrics[metric], c.case_id))[: args.worst]
    if args.json:
        _print_json([c.model_dump(mode="json") for c in cases])
        return 0
    print(f"Strategy {result.strategy.name}, {len(cases)} question(s)\n")
    for case in cases:
        labels = ", ".join(v for v in (case.category, case.difficulty, case.kind) if v)
        print(f"{case.case_id} [{labels}] {case.status}: {case.question}")
        if case.problem:
            print(f"  problem: {case.problem}")
        if case.metrics:
            shown = ("mrr", metric, metric.replace("ndcg", "recall"))
            print("  " + "  ".join(f"{name} {case.metrics[name]:.3f}" for name in shown))
        print(f"  {case.latency_ms:.0f} ms, {case.candidates} candidates")
        for rank, item in enumerate(case.retrieved, start=1):
            grade = "not judged" if item.grade is None else f"grade {item.grade}"
            rerank = "" if item.rerank_score is None else f", reranked {item.rerank_score:.4f}"
            print(f"  {rank}. {item.document} ({grade}, score {item.score:.4f}{rerank})")
        print()
    return 0


async def _answers(args: argparse.Namespace, settings: Settings) -> int:
    from ragforge.api.dependencies import get_fallback_llm_provider, get_primary_llm_provider
    from ragforge.evaluation.answers import (
        AnswerReport,
        BudgetedProvider,
        ExtractiveAnswerProvider,
        LLMJudge,
        Spending,
        evaluate_answers,
    )
    from ragforge.evaluation.strategies import select_strategies
    from ragforge.services.claim_verifier import LLMClaimVerifier
    from ragforge.services.llm_router import LLMRouter
    from ragforge.services.prompt import build_prompt_builder
    from ragforge.services.rag import RAGGenerationService

    if args.judge_model and not args.judge:
        raise ValueError("--judge-model needs --judge.")
    [strategy] = select_strategies([args.strategy], settings)
    evaluation_set = catalog.load(args.dataset)
    generator: dict[str, Any]
    spending, prices = Spending(args.max_cost_usd), LLMPrices(settings.llm_prices)
    prompt = build_prompt_builder(args.prompt_version or settings.rag_prompt_version)
    claim_check = args.claim_check or settings.claim_verification

    def budgeted(provider: BaseLLMProvider) -> BaseLLMProvider:
        return BudgetedProvider(provider, prices, spending)

    if args.generator == "extractive":
        router = LLMRouter(ExtractiveAnswerProvider())
        generator = {"provider": "extractive", "model": "extractive-v1"}
    else:
        fallback = get_fallback_llm_provider(settings)
        router = LLMRouter(
            budgeted(get_primary_llm_provider(settings)),
            budgeted(fallback) if fallback is not None else None,
            retries=1,
        )
        generator = {
            "provider": settings.llm_provider,
            "model": settings.llm_model or "provider default",
            "temperature": settings.llm_temperature,
        }
    generator |= {"prompt_version": prompt.version}
    if prompt.grounded:
        generator |= {"claim_check": claim_check}
    judge = (
        LLMJudge(
            budgeted(get_primary_llm_provider(settings)),
            model=args.judge_model or settings.llm_model,
        )
        if args.judge
        else None
    )
    async with _backend(args, settings, evaluation_set) as backend:
        selector = backend.selector_for(strategy)

        def select(question: str) -> Any:
            return selector.select(
                question, args.top_k, search_strategy=strategy.search, tenant=backend.tenant
            )

        report: AnswerReport = await evaluate_answers(
            evaluation_set,
            RAGGenerationService(
                backend.retrieval_for(strategy),
                router,
                prompt_builder=prompt,
                default_temperature=settings.llm_temperature,
                default_max_tokens=settings.llm_max_tokens,
                claim_verifier=(
                    LLMClaimVerifier(router) if prompt.grounded and claim_check == "llm" else None
                ),
            ),
            select,
            backend=backend.description,
            strategy=strategy.model_dump(mode="json"),
            generator=generator,
            top_k=args.top_k,
            judge=judge,
            usage=spending.to_dict,
        )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report.model_dump_json(indent=1) + "\n", encoding="utf-8")
        print(f"Written: {args.output}", file=sys.stderr)
    if args.json:
        print(report.model_dump_json(indent=1))
    else:
        print(
            f"{report.answers} answers by {report.generator['provider']} "
            f"({report.generator['model']}), {report.refused} refused, {report.failed} failed\n"
        )
        print("Outcomes")
        for name, value in report.outcomes.items():
            print(f"  {name:<24} {value:.3f}")
        if report.usage["calls"]:
            print(
                f"\n{report.usage['calls']} model calls, {report.usage['input_tokens']} input and "
                f"{report.usage['output_tokens']} output tokens, estimated "
                f"${report.usage['estimated_cost_usd']:.4f}"
            )
        print("\nDeterministic metrics (answers averaged over)")
        for name, value in report.metrics.items():
            print(f"  {name:<22} {value:.3f}  ({report.counts[name]})")
        if report.judge is not None:
            print(
                f"\nLLM judge {report.judge['model']}, prompt version "
                f"{report.judge['prompt_version']}, {report.judge_failures} failed"
            )
            for name, value in report.judge_metrics.items():
                print(f"  {name:<22} {value:.3f}")
    return GATE_FAILED if report.failed else 0


def run_evaluate_command(args: argparse.Namespace) -> int:
    """Entry point of the commands registered by :func:`register_commands`."""
    command = args.eval_target
    try:
        # These read files only: they work without any configuration.
        if command == "datasets":
            return _list_datasets(args)
        if command == "validate":
            return _validate(args)
        if command == "compare":
            return _compare(args)
        if command == "show":
            return _show(args)
        if command == "import-files":
            print(catalog.import_files(args.sources, args.directory, args.target))
            return 0
        if command == "import-beir":
            written = catalog.import_beir(
                args.source, args.target, name=args.name, dev_split=args.dev_split
            )
            print("\n".join(str(path) for path in written))
            return 0
        settings = get_settings()
        if getattr(args, "provider", None):
            settings = settings.model_copy(update={"embedding_provider": args.provider})
        setup_logging(settings.model_copy(update={"log_level": "WARNING"}))
        if command == "strategies":
            return _list_strategies(args, settings)
        return asyncio.run(_run(args, settings) if command == "run" else _answers(args, settings))
    except (RAGForgeError, ValueError, OSError) as exc:
        logger.debug("evaluate %s failed", command, exc_info=True)
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


__all__ = ["COMMANDS", "GATE_FAILED", "register_commands", "run_evaluate_command"]
