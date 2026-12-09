import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from qdrant_client import AsyncQdrantClient

from ragforge.adapters.embeddings import (
    DeterministicEmbeddingProvider,
    FastEmbedProvider,
)
from ragforge.adapters.fusion import ReciprocalRankFusion
from ragforge.adapters.lexical import BM25LexicalIndex
from ragforge.adapters.rerankers import DeterministicReranker
from ragforge.adapters.state import JsonFileIndexStateStore
from ragforge.adapters.vector_stores import (
    InMemoryVectorStore,
    QdrantVectorStore,
)
from ragforge.core.config import (
    Settings,
    get_settings,
    resolve_vector_dimension,
    unwrap_secret,
)
from ragforge.core.logging import setup_logging
from ragforge.domain.enums import SearchStrategy
from ragforge.domain.exceptions import (
    DatasetValidationError,
    DocumentNotFoundError,
    RAGForgeError,
)
from ragforge.domain.models import IndexingResult, RetrievalEvaluationReport
from ragforge.evaluation import EvaluationRunner, load_evaluation_dataset
from ragforge.ports.embeddings import BaseEmbeddingProvider
from ragforge.ports.fusion import BaseScoreFusion
from ragforge.ports.lexical import BaseLexicalIndex
from ragforge.ports.vector_store import BaseVectorStore
from ragforge.services.indexing import IndexingService
from ragforge.services.retrieval import RetrievalService

logger = logging.getLogger("ragforge.cli")


def build_parser() -> argparse.ArgumentParser:
    """Construct command-line argument parser for RAGForge CLI."""
    parser = argparse.ArgumentParser(
        prog="ragforge",
        description="RAGForge CLI — Production-oriented Agentic RAG Platform",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # 'index' subcommand
    index_parser = subparsers.add_parser(
        "index",
        help="Index documents from a file or directory into the vector store.",
    )
    index_parser.add_argument(
        "path",
        type=str,
        help="Path to a document file or directory containing documents to index.",
    )
    index_parser.add_argument(
        "--provider",
        type=str,
        choices=["deterministic", "fastembed"],
        default=None,
        help="Embedding provider identifier (default: from configuration or deterministic).",
    )
    index_parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size for chunk embedding and vector upsert (default: 32).",
    )
    index_parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Target Qdrant collection name (default: ragforge_chunks).",
    )
    index_parser.add_argument(
        "--qdrant-url",
        type=str,
        default=None,
        help="Qdrant server endpoint URL (default: http://localhost:6333).",
    )
    index_parser.add_argument(
        "--state-file",
        type=str,
        help=(
            "Path to JSON file tracking document indexing state "
            "(default: .ragforge/index_state.json)."
        ),
    )
    index_parser.add_argument(
        "--lexical-index-file",
        type=str,
        default=None,
        help="Path to JSON file persisting lexical BM25 index (default: from configuration).",
    )
    index_parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Use an in-memory vector store instead of Qdrant (useful for offline tests).",
    )
    # --prune flag
    index_parser.add_argument(
        "--force",
        action="store_true",
        help="Force reindex all discovered documents, ignoring saved index state.",
    )
    index_parser.add_argument(
        "--prune",
        action="store_true",
        help=(
            "Prune stale records for documents deleted under the target directory. "
            "Disabled by default."
        ),
    )
    index_parser.add_argument(
        "--hybrid",
        action="store_true",
        default=None,
        help="Enable hybrid lexical indexing alongside vector storage.",
    )
    index_parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Application logging verbosity level.",
    )

    # 'evaluate' subcommand
    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate RAG pipeline components.",
    )
    eval_subparsers = evaluate_parser.add_subparsers(
        dest="eval_target",
        help="Target subsystem to evaluate (e.g. retrieval).",
    )

    retrieval_parser = eval_subparsers.add_parser(
        "retrieval",
        help="Evaluate retrieval performance against an evaluation dataset.",
    )
    retrieval_parser.add_argument(
        "dataset",
        type=str,
        help="Path to evaluation dataset JSON or JSONL file.",
    )
    retrieval_parser.add_argument(
        "--index-path",
        "--index",
        type=str,
        default=None,
        dest="index_path",
        help="Optional path to document(s) to index before running evaluation.",
    )
    retrieval_parser.add_argument(
        "--provider",
        type=str,
        choices=["deterministic", "fastembed"],
        default=None,
        help="Embedding provider identifier (default: from configuration or deterministic).",
    )
    retrieval_parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Target Qdrant collection name (default: from configuration).",
    )
    retrieval_parser.add_argument(
        "--qdrant-url",
        type=str,
        default=None,
        help="Qdrant server endpoint URL (default: http://localhost:6333).",
    )
    retrieval_parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Use an in-memory vector store instead of Qdrant (useful for offline tests).",
    )
    retrieval_parser.add_argument(
        "-k",
        "--k-values",
        type=str,
        default="1,3,5",
        help="Comma-separated list of K cutoff values (default: 1,3,5).",
    )
    retrieval_parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Maximum chunks to retrieve per query (default: max of K values).",
    )
    retrieval_parser.add_argument(
        "--hybrid",
        action="store_true",
        default=None,
        help="Enable hybrid retrieval (dense + lexical BM25).",
    )
    retrieval_parser.add_argument(
        "--lexical-index-file",
        type=str,
        default=None,
        help="Path to JSON file persisting lexical BM25 index (default: from configuration).",
    )
    retrieval_parser.add_argument(
        "--rerank",
        action="store_true",
        help="Enable second-stage deterministic reranking before computing evaluation metrics.",
    )
    retrieval_parser.add_argument(
        "--candidate-k",
        type=int,
        default=None,
        help="Candidate retrieval depth when reranking is enabled (default: 20).",
    )
    retrieval_parser.add_argument(
        "--json",
        action="store_true",
        help="Output evaluation report in JSON format.",
    )
    retrieval_parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Application logging verbosity level.",
    )

    return parser


def print_indexing_report(path: str, result: IndexingResult) -> None:
    """Format and print a user-friendly report of the indexing run to stdout."""
    status_label = "SUCCESS" if result.is_success else "PARTIAL_SUCCESS"
    if result.total_processed == 0 and result.failed_documents > 0:
        status_label = "FAILED"

    print("\n" + "=" * 54)
    print(" RAGFORGE INDEXING REPORT")
    print("=" * 54)
    print(f" Target path:           {path}")
    print(f" Status:                {status_label}")
    print(f" Discovered documents:  {result.discovered_documents}")
    print(f" Indexed (new):         {result.indexed_documents}")
    print(f" Updated (changed):     {result.updated_documents}")
    print(f" Skipped (unchanged):   {result.skipped_documents}")
    print(f" Failed:                {result.failed_documents}")
    if result.pruned_documents > 0:
        print(f" Pruned (deleted):      {result.pruned_documents}")
    print(f" Chunks created:        {result.chunks_created}")
    print(f" Vectors upserted:      {result.vectors_upserted}")
    print(f" Duration:              {result.duration_seconds:.4f}s")
    print("=" * 54)

    if result.errors:
        print("\nFailures:")
        for err in result.errors:
            print(f" - {err}")
    print()


async def execute_indexing(args: argparse.Namespace, settings: Settings) -> IndexingResult:
    """Set up dependencies and execute the indexing pipeline."""
    batch_size = args.batch_size if args.batch_size is not None else settings.indexing_batch_size
    if batch_size <= 0:
        raise ValueError(f"--batch-size must be greater than 0, got {batch_size}")
    provider_name = (
        (args.provider if args.provider is not None else settings.embedding_provider)
        .strip()
        .lower()
    )
    collection_name = args.collection if args.collection is not None else settings.qdrant_collection
    qdrant_url = args.qdrant_url if args.qdrant_url is not None else settings.qdrant_url
    state_file = args.state_file if args.state_file is not None else settings.index_state_file

    # Initialize Embedding Provider
    provider: BaseEmbeddingProvider
    if provider_name == "fastembed":
        provider = FastEmbedProvider(
            model_name=settings.embedding_model,
            batch_size=batch_size,
            cache_dir=settings.embedding_cache_dir,
        )
    elif provider_name == "deterministic":
        provider = DeterministicEmbeddingProvider(dimension=settings.qdrant_vector_dimension)
    else:
        raise ValueError(
            f"Unsupported embedding provider '{provider_name}'. "
            "Supported providers: 'deterministic', 'fastembed'."
        )

    dimension = resolve_vector_dimension(
        settings,
        provider,
        provider_override=args.provider,
    )

    # Initialize Vector Store
    vector_store: BaseVectorStore
    qdrant_client: AsyncQdrantClient | None = None
    try:
        if args.in_memory:
            vector_store = InMemoryVectorStore(dimension=dimension)
        else:
            qdrant_client = AsyncQdrantClient(
                url=qdrant_url,
                api_key=unwrap_secret(settings.qdrant_api_key),
                check_compatibility=False,
            )
            store = QdrantVectorStore(
                client=qdrant_client,
                collection_name=collection_name,
                dimension=dimension,
            )
            await store.init_collection()
            vector_store = store

        # Initialize State Store
        state_store = JsonFileIndexStateStore(file_path=Path(state_file))

        # Initialize Lexical Index if hybrid retrieval is enabled
        lexical_index: BaseLexicalIndex | None = None
        is_hybrid = settings.hybrid_enabled
        if getattr(args, "hybrid", None) is not None:
            is_hybrid = bool(args.hybrid)
        elif getattr(args, "lexical_index_file", None) is not None:
            is_hybrid = True

        if is_hybrid:
            if (
                getattr(args, "in_memory", False)
                and getattr(args, "lexical_index_file", None) is None
            ):
                lexical_file = None
            else:
                raw_lex_file = getattr(args, "lexical_index_file", None)
                lexical_file = (
                    raw_lex_file if raw_lex_file is not None else settings.lexical_index_file
                )
            lexical_index = BM25LexicalIndex(index_file=lexical_file)

        # Instantiate Indexing Service
        service = IndexingService(
            embedding_provider=provider,
            vector_store=vector_store,
            state_store=state_store,
            batch_size=batch_size,
            lexical_index=lexical_index,
            collection_name=collection_name if not args.in_memory else "in_memory",
        )

        return await service.index_path(
            args.path,
            force=args.force,
            prune_missing=bool(getattr(args, "prune", False)),
        )

    finally:
        if qdrant_client is not None:
            await qdrant_client.close()


def run_index_command(args: argparse.Namespace) -> int:
    """Handler for 'index' subcommand."""
    settings = get_settings()
    if args.log_level:
        settings = settings.model_copy(update={"log_level": args.log_level})
    setup_logging(settings)

    try:
        result = asyncio.run(execute_indexing(args, settings))
        print_indexing_report(args.path, result)
        if not result.is_success:
            logger.error(
                "Indexing completed with %d failed document(s) for path '%s'.",
                result.failed_documents,
                args.path,
            )
            return 1
        return 0
    except DocumentNotFoundError as exc:
        logger.error("Indexing failed: document path not found (%s).", exc)
        print(f"\n[ERROR] Document path not found: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        logger.error("Indexing failed: invalid parameter (%s).", exc)
        print(f"\n[ERROR] Invalid parameter: {exc}", file=sys.stderr)
        return 1
    except RAGForgeError as exc:
        logger.error("Indexing failed (%s): %s", type(exc).__name__, exc)
        print(f"\n[ERROR] RAGForge error during indexing: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        logger.exception("Unexpected error during indexing: %s", type(exc).__name__)
        print(f"\n[FATAL] Unexpected error during indexing: {exc}", file=sys.stderr)
        return 1


def print_evaluation_report(
    report: RetrievalEvaluationReport,
    dataset_path: str,
    provider: str,
    store_desc: str,
) -> None:
    """Format and print structured retrieval evaluation metrics to stdout."""
    print("\n" + "=" * 54)
    print(" RAGFORGE RETRIEVAL EVALUATION REPORT")
    print("=" * 54)
    print(f" Dataset:      {dataset_path}")
    print(f" Provider:     {provider}")
    print(f" Store:        {store_desc}")
    print(f" Duration:     {report.duration_seconds:.4f}s")
    print("-" * 54)
    print("Evaluation Report")
    print("-----------------")
    print(f"Cases: {report.total_cases}")
    for k in report.k_values:
        print(f"Recall@{k}: {report.recall_at(k):.4f}")
    if 5 in report.k_values:
        print(f"Precision@5: {report.precision_at(5):.4f}")
    else:
        print(f"Precision@{max(report.k_values)}: {report.precision_at(max(report.k_values)):.4f}")
    print(f"MRR: {report.mean_reciprocal_rank:.4f}")
    print("=" * 54 + "\n")


async def execute_retrieval_evaluation(
    args: argparse.Namespace,
    settings: Settings,
) -> tuple[RetrievalEvaluationReport, str, str]:
    """Set up dependencies and execute the retrieval evaluation benchmark."""
    try:
        k_values = [int(x.strip()) for x in args.k_values.split(",") if x.strip()]
        if not k_values:
            raise ValueError("K values list is empty")
    except Exception as exc:
        raise ValueError(
            f"Invalid --k-values argument '{args.k_values}'. "
            "Expected comma-separated integers like '1,3,5'."
        ) from exc

    dataset = load_evaluation_dataset(args.dataset)

    provider_name = (
        (args.provider if args.provider is not None else settings.embedding_provider)
        .strip()
        .lower()
    )
    collection_name = args.collection if args.collection is not None else settings.qdrant_collection
    qdrant_url = args.qdrant_url if args.qdrant_url is not None else settings.qdrant_url
    batch_size = settings.indexing_batch_size

    # Initialize Embedding Provider
    provider: BaseEmbeddingProvider
    if provider_name == "fastembed":
        provider = FastEmbedProvider(
            model_name=settings.embedding_model,
            batch_size=batch_size,
            cache_dir=settings.embedding_cache_dir,
        )
    elif provider_name == "deterministic":
        provider = DeterministicEmbeddingProvider(dimension=settings.qdrant_vector_dimension)
    else:
        raise ValueError(
            f"Unsupported embedding provider '{provider_name}'. "
            "Supported providers: 'deterministic', 'fastembed'."
        )

    dimension = resolve_vector_dimension(
        settings,
        provider,
        provider_override=args.provider,
    )

    # Initialize Vector Store
    vector_store: BaseVectorStore
    qdrant_client: AsyncQdrantClient | None = None
    try:
        if args.in_memory:
            vector_store = InMemoryVectorStore(dimension=dimension)
            store_desc = "in-memory"
        else:
            qdrant_client = AsyncQdrantClient(
                url=qdrant_url,
                api_key=unwrap_secret(settings.qdrant_api_key),
                check_compatibility=False,
            )
            store = QdrantVectorStore(
                client=qdrant_client,
                collection_name=collection_name,
                dimension=dimension,
            )
            await store.init_collection()
            vector_store = store
            store_desc = f"Qdrant ({collection_name})"

        # Optionally index documents if index_path is supplied
        is_hybrid = settings.hybrid_enabled
        if getattr(args, "hybrid", None) is not None:
            is_hybrid = bool(args.hybrid)
        elif getattr(args, "lexical_index_file", None) is not None:
            is_hybrid = True

        lexical_index: BaseLexicalIndex | None = None
        fusion: BaseScoreFusion | None = None
        eval_strategy = SearchStrategy.HYBRID if is_hybrid else SearchStrategy.DENSE
        if is_hybrid:
            if (
                getattr(args, "in_memory", False)
                and getattr(args, "lexical_index_file", None) is None
            ):
                lexical_file = None
            else:
                raw_lex_file = getattr(args, "lexical_index_file", None)
                lexical_file = (
                    raw_lex_file if raw_lex_file is not None else settings.lexical_index_file
                )
            lexical_index = BM25LexicalIndex(index_file=lexical_file)

            if settings.fusion_strategy.lower() == "rrf":
                fusion = ReciprocalRankFusion(
                    k=settings.rrf_k,
                    dense_weight=settings.rrf_dense_weight,
                    lexical_weight=settings.rrf_lexical_weight,
                )
            else:
                raise ValueError(f"Unsupported fusion strategy: {settings.fusion_strategy}")

        if args.index_path:
            logger.info("Indexing documents from '%s' prior to evaluation", args.index_path)
            indexing_service = IndexingService(
                embedding_provider=provider,
                vector_store=vector_store,
                batch_size=batch_size,
                lexical_index=lexical_index,
                collection_name=collection_name if not args.in_memory else "in_memory",
            )
            await indexing_service.index_path(args.index_path)

        # Initialize RetrievalService and EvaluationRunner
        retrieval_service = RetrievalService(
            embedding_provider=provider,
            vector_store=vector_store,
            lexical_index=lexical_index,
            fusion=fusion,
            default_search_strategy=eval_strategy,
        )

        reranker = DeterministicReranker() if getattr(args, "rerank", False) else None
        runner = EvaluationRunner(
            retrieval_service=retrieval_service,
            k_values=k_values,
            reranker=reranker,
            candidate_k=getattr(args, "candidate_k", None),
            search_strategy=eval_strategy,
        )

        report = await runner.evaluate_dataset(
            dataset=dataset,
            top_k=args.top_k,
        )

        return report, provider_name, store_desc
    finally:
        if qdrant_client is not None:
            await qdrant_client.close()


def run_evaluate_retrieval_command(args: argparse.Namespace) -> int:
    """Handler for 'evaluate retrieval' subcommand."""
    settings = get_settings()
    if args.log_level:
        settings = settings.model_copy(update={"log_level": args.log_level})
    setup_logging(settings)

    try:
        report, provider_name, store_desc = asyncio.run(
            execute_retrieval_evaluation(args, settings)
        )
        if args.json:
            print(report.model_dump_json(indent=2))
        else:
            print_evaluation_report(
                report=report,
                dataset_path=args.dataset,
                provider=provider_name,
                store_desc=store_desc,
            )
        return 0
    except DocumentNotFoundError as exc:
        logger.error("Evaluation failed: file not found (%s).", exc)
        print(f"\n[ERROR] File not found: {exc}", file=sys.stderr)
        return 1
    except DatasetValidationError as exc:
        logger.error("Evaluation failed: dataset validation error (%s).", exc)
        print(f"\n[ERROR] Dataset validation error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        logger.error("Evaluation failed: invalid parameter (%s).", exc)
        print(f"\n[ERROR] Invalid parameter: {exc}", file=sys.stderr)
        return 1
    except RAGForgeError as exc:
        logger.error("Evaluation failed (%s): %s", type(exc).__name__, exc)
        print(f"\n[ERROR] RAGForge error during evaluation: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        logger.exception("Unexpected error during evaluation: %s", type(exc).__name__)
        print(f"\n[FATAL] Unexpected error during evaluation: {exc}", file=sys.stderr)
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Main CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "index":
        return run_index_command(args)

    if args.command == "evaluate":
        if getattr(args, "eval_target", None) == "retrieval":
            return run_evaluate_retrieval_command(args)
        parser.print_help()
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
