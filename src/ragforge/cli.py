import argparse
import asyncio
import inspect
import json
import logging
import signal
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragforge.adapters.chunkers import StructureChunker
from ragforge.adapters.embedding_space_registry import QdrantEmbeddingSpaceRegistry
from ragforge.adapters.embeddings import (
    DeterministicEmbeddingProvider,
    FastEmbedProvider,
)
from ragforge.adapters.embeddings.factory import (
    EmbeddingProviderOptions,
    configured_embedding_space_spec,
)
from ragforge.adapters.fusion import build_fusion
from ragforge.adapters.kafka import (
    KafkaConsumerGroupBacklogProbe,
    KafkaEventConsumer,
    KafkaEventPublisher,
    KafkaSecurity,
    KafkaTransportError,
    ensure_kafka_topics,
)
from ragforge.adapters.lexical import BM25LexicalIndex
from ragforge.adapters.loaders import ExtractedFileLoader
from ragforge.adapters.postgres import (
    PostgresOperations,
    PostgresUnitOfWork,
    PostgresUsageStore,
    create_postgres_engine,
    create_session_factory,
)
from ragforge.adapters.postgres.schema import require_current_schema
from ragforge.adapters.rerankers import DeterministicReranker
from ragforge.adapters.state import JsonFileIndexStateStore
from ragforge.adapters.vector_stores import (
    InMemoryVectorStore,
    QdrantVectorStore,
)
from ragforge.adapters.vector_stores.qdrant import CONNECTION_LIMITS
from ragforge.cli_api_keys import register_parser as register_api_keys_parser
from ragforge.cli_api_keys import run_api_keys_command
from ragforge.cli_documents import register_parsers as register_documents_parsers
from ragforge.cli_documents import run_documents_command
from ragforge.cli_embeddings import register_parser as register_embeddings_parser
from ragforge.cli_embeddings import run_embeddings_command
from ragforge.cli_evaluate import COMMANDS as EVALUATE_COMMANDS
from ragforge.cli_evaluate import register_commands as register_evaluate_commands
from ragforge.cli_evaluate import run_evaluate_command
from ragforge.cli_ops import register_parsers as register_ops_parsers
from ragforge.cli_ops import run_ops_command
from ragforge.cli_outbox import register_parser as register_outbox_parser
from ragforge.cli_outbox import run_outbox_command
from ragforge.cli_usage import register_parser as register_usage_parser
from ragforge.cli_usage import run_usage_command
from ragforge.core.config import (
    Settings,
    get_settings,
    resolve_vector_dimension,
    unwrap_secret,
)
from ragforge.core.heartbeat import HeartbeatFile
from ragforge.core.logging import setup_logging
from ragforge.core.metrics import PipelineMetrics
from ragforge.core.production import require_production_config
from ragforge.domain.enums import OutboxEventType, SearchStrategy
from ragforge.domain.exceptions import (
    DatasetValidationError,
    DocumentNotFoundError,
    PersistenceError,
    RAGForgeError,
)
from ragforge.domain.models import (
    EventEnvelope,
    IndexingResult,
    RetrievalEvaluationReport,
)
from ragforge.evaluation import EvaluationRunner, load_evaluation_dataset
from ragforge.extraction.runner import build_extractor
from ragforge.ports.embeddings import BaseEmbeddingProvider
from ragforge.ports.fusion import BaseScoreFusion
from ragforge.ports.lexical import BaseLexicalIndex
from ragforge.ports.state import BaseIndexStateStore
from ragforge.ports.vector_store import BaseVectorStore
from ragforge.services.distributed_ingestion import (
    DistributedIngestionService,
    DistributedIngestReceipt,
    EmbeddingSpaceProvisioning,
    derive_collection_uuid,
    derive_tenant_uuid,
)
from ragforge.services.indexing import IndexingService
from ragforge.services.indexing_worker import DistributedIndexingWorker
from ragforge.services.outbox_publisher import OutboxPublisher
from ragforge.services.reconciliation import QdrantReconciliationService, ReconciliationReport
from ragforge.services.retrieval import RetrievalService
from ragforge.services.usage import UsageRecorder

logger = logging.getLogger("ragforge.cli")


async def _close_resources(*resources: Any) -> None:
    """Best-effort, deduplicated close of initialized CLI adapters and clients on shutdown."""
    seen_ids: set[int] = set()
    for resource in resources:
        if resource is None or id(resource) in seen_ids:
            continue
        seen_ids.add(id(resource))
        if hasattr(resource, "close"):
            try:
                res = resource.close()
                if inspect.isawaitable(res):
                    await res
            except Exception as exc:
                logger.warning("Error closing CLI resource during cleanup: %s", exc)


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
        "--distributed",
        action="store_true",
        help="Enqueue documents into PostgreSQL + transactional outbox instead of local indexing.",
    )
    index_parser.add_argument(
        "--tenant-id",
        type=str,
        default=None,
        help="Explicit tenant UUID when --distributed is enabled.",
    )
    index_parser.add_argument(
        "--tenant-slug",
        type=str,
        default="default",
        help="Tenant slug used to derive deterministic tenant UUID (default: default).",
    )
    index_parser.add_argument(
        "--collection-id",
        type=str,
        default=None,
        help="Explicit collection UUID when --distributed is enabled.",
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
        help="Evaluate retrieval and answers, compare strategies.",
    )
    eval_subparsers = evaluate_parser.add_subparsers(
        dest="eval_target",
        help="What to do; 'run' compares retrieval strategies.",
    )

    register_evaluate_commands(eval_subparsers)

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

    # 'worker' subcommand
    worker_parser = subparsers.add_parser(
        "worker",
        help="Run asynchronous outbox or Kafka indexing workers.",
    )
    worker_subparsers = worker_parser.add_subparsers(
        dest="worker_target",
        help="Worker role to run (outbox or indexing).",
    )

    outbox_parser = worker_subparsers.add_parser(
        "outbox",
        help="Run PostgreSQL transactional outbox publisher to Kafka.",
    )
    outbox_parser.add_argument(
        "--once",
        action="store_true",
        help="Process a single claim/publish cycle and exit.",
    )
    outbox_parser.add_argument(
        "--worker-id",
        type=str,
        default=None,
        help="Explicit worker identifier for lease attribution.",
    )
    outbox_parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Application logging verbosity level.",
    )

    idx_worker_parser = worker_subparsers.add_parser(
        "indexing",
        help="Run Kafka distributed indexing worker syncing chunks into Qdrant.",
    )
    idx_worker_parser.add_argument(
        "--provider",
        type=str,
        choices=["deterministic", "fastembed"],
        default=None,
        help="Embedding provider override.",
    )
    idx_worker_parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Target Qdrant collection name (default: from configuration).",
    )
    idx_worker_parser.add_argument(
        "--qdrant-url",
        type=str,
        default=None,
        help="Qdrant server endpoint URL (default: from configuration).",
    )
    idx_worker_parser.add_argument(
        "--worker-id",
        type=str,
        default=None,
        help="Explicit worker identifier.",
    )
    idx_worker_parser.add_argument(
        "--once",
        action="store_true",
        help="Poll one batch, process durably, and exit.",
    )
    idx_worker_parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Application logging verbosity level.",
    )

    # 'api-keys' subcommand (managed tenant credentials)
    register_api_keys_parser(subparsers)
    register_embeddings_parser(subparsers)
    register_outbox_parser(subparsers)
    register_ops_parsers(subparsers)
    register_usage_parser(subparsers)
    register_documents_parsers(subparsers)

    # 'reconcile' subcommand
    reconcile_parser = subparsers.add_parser(
        "reconcile",
        help="Detect and optionally repair PostgreSQL vs Qdrant drift for a collection.",
    )
    reconcile_parser.add_argument(
        "--tenant-id",
        type=str,
        default=None,
        help="Owning tenant UUID (defaults to deterministic UUID from --tenant-slug).",
    )
    reconcile_parser.add_argument(
        "--tenant-slug",
        type=str,
        default="default",
        help="Tenant slug when --tenant-id is omitted (default: default).",
    )
    reconcile_parser.add_argument(
        "--collection-id",
        type=str,
        default=None,
        help="Target collection UUID (defaults to deterministic UUID from --collection).",
    )
    reconcile_parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Qdrant collection name (default: from configuration).",
    )
    reconcile_parser.add_argument(
        "--qdrant-url",
        type=str,
        default=None,
        help="Qdrant server endpoint URL (default: from configuration).",
    )
    reconcile_parser.add_argument(
        "--provider",
        type=str,
        choices=["deterministic", "fastembed"],
        default=None,
        help="Embedding provider used when repairing missing points.",
    )
    reconcile_parser.add_argument(
        "--all",
        action="store_true",
        dest="all_collections",
        help="Reconcile every collection of every tenant (rebuild after losing Qdrant).",
    )
    reconcile_parser.add_argument(
        "--repair",
        action="store_true",
        help="Repair missing/stale/orphaned Qdrant points from authoritative PostgreSQL state.",
    )
    reconcile_parser.add_argument(
        "--json",
        action="store_true",
        help="Output reconciliation report in JSON format.",
    )
    reconcile_parser.add_argument(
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
            cache_dir=settings.embedding_cache_dir,
            threads=settings.embedding_threads,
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
    vector_store: BaseVectorStore | None = None
    state_store: BaseIndexStateStore | None = None
    lexical_index: BaseLexicalIndex | None = None
    qdrant_client: AsyncQdrantClient | None = None
    try:
        if args.in_memory:
            vector_store = InMemoryVectorStore(dimension=dimension)
        else:
            qdrant_client = AsyncQdrantClient(
                url=qdrant_url,
                api_key=unwrap_secret(settings.qdrant_api_key),
                check_compatibility=False,
                limits=CONNECTION_LIMITS,
                timeout=settings.qdrant_timeout_seconds,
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
            file_loader=ExtractedFileLoader(build_extractor(settings)),
            structure_chunker=StructureChunker(
                settings.structure_chunk_chars, settings.structure_chunk_overlap
            ),
        )

        return await service.index_path(
            args.path,
            force=args.force,
            prune_missing=bool(getattr(args, "prune", False)),
        )

    finally:
        await _close_resources(lexical_index, state_store, vector_store, qdrant_client)


def _build_embedding_provider(
    settings: Settings,
    *,
    provider_override: str | None,
) -> tuple[BaseEmbeddingProvider, str, int]:
    provider_name = (
        (provider_override if provider_override is not None else settings.embedding_provider)
        .strip()
        .lower()
    )
    provider: BaseEmbeddingProvider
    if provider_name == "fastembed":
        provider = FastEmbedProvider(
            model_name=settings.embedding_model,
            cache_dir=settings.embedding_cache_dir,
            threads=settings.embedding_threads,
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
        provider_override=provider_override,
    )
    return provider, provider_name, dimension


def _space_registry(settings: Settings, client: AsyncQdrantClient) -> QdrantEmbeddingSpaceRegistry:
    """Registry sharing the command's Qdrant client (the command closes the client)."""
    return QdrantEmbeddingSpaceRegistry(
        client,
        provider_options=EmbeddingProviderOptions(
            cache_dir=settings.embedding_cache_dir,
            threads=settings.embedding_threads,
        ),
    )


def _install_stop_signal_handlers(
    loop: asyncio.AbstractEventLoop,
    stop_event: asyncio.Event,
) -> None:
    """Install graceful shutdown signal handlers where supported by the OS event loop."""
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            signal.signal(sig, lambda *_args: stop_event.set())


def print_distributed_ingestion_report(path: str, receipts: list[DistributedIngestReceipt]) -> None:
    """Print summary for asynchronous PostgreSQL + outbox ingestion."""
    queued = sum(1 for r in receipts if r.status == "pending")
    unchanged = sum(1 for r in receipts if r.status == "skipped")
    chunks = sum(r.chunk_count for r in receipts)
    print("\n" + "=" * 54)
    print(" RAGFORGE DISTRIBUTED INGESTION REPORT")
    print("=" * 54)
    print(f" Target path:           {path}")
    print(f" Files scanned:         {len(receipts)}")
    print(f" Queued (outbox):       {queued}")
    print(f" Unchanged (skipped):   {unchanged}")
    print(f" Authoritative chunks:  {chunks}")
    print("=" * 54 + "\n")


async def execute_distributed_indexing(
    args: argparse.Namespace,
    settings: Settings,
    failures: list[str] | None = None,
) -> list[DistributedIngestReceipt]:
    """Commit document metadata, chunks, and outbox events into PostgreSQL.

    Files that cannot be extracted are skipped and named in ``failures``.
    """
    if getattr(args, "in_memory", False):
        raise ValueError("--in-memory cannot be combined with --distributed.")
    batch_size = args.batch_size if args.batch_size is not None else settings.indexing_batch_size
    if batch_size <= 0:
        raise ValueError(f"--batch-size must be greater than 0, got {batch_size}")

    provider, provider_name, dimension = _build_embedding_provider(
        settings,
        provider_override=args.provider,
    )
    tenant_id = (
        UUID(args.tenant_id)
        if getattr(args, "tenant_id", None)
        else derive_tenant_uuid(getattr(args, "tenant_slug", "default"))
    )
    collection_name = args.collection if args.collection is not None else settings.qdrant_collection
    collection_id = (
        UUID(args.collection_id)
        if getattr(args, "collection_id", None)
        else derive_collection_uuid(tenant_id, collection_name)
    )

    engine = create_postgres_engine(settings)
    session_factory = create_session_factory(engine)
    try:
        service = DistributedIngestionService(
            uow_factory=lambda: PostgresUnitOfWork(session_factory),
            embedding_provider=provider,
            # New collections are bound to the space of the index the workers write to
            # (the same --collection / RAGFORGE_QDRANT_COLLECTION the worker uses).
            provisioning_space=EmbeddingSpaceProvisioning(
                spec=configured_embedding_space_spec(
                    provider_name, settings.embedding_model, dimension
                ),
                qdrant_collection=collection_name,
            ),
            extractor=build_extractor(settings),
            structure_chunker=StructureChunker(
                settings.structure_chunk_chars, settings.structure_chunk_overlap
            ),
        )
        failed = failures if failures is not None else []
        return await service.ingest_path(
            args.path,
            tenant_id=tenant_id,
            collection_id=collection_id,
            force=bool(args.force),
            auto_provision=True,
            tenant_slug=getattr(args, "tenant_slug", "default"),
            collection_name=collection_name,
            embedding_provider_name=provider_name,
            embedding_model=settings.embedding_model,
            vector_dimension=dimension,
            on_failure=lambda path, reason: failed.append(f"{path.name}: {reason}"),
        )
    finally:
        await engine.dispose()


async def _ensure_topics(settings: Settings, security: KafkaSecurity) -> None:
    if not settings.kafka_auto_create_topics:
        return
    await ensure_kafka_topics(
        settings.kafka_bootstrap_servers,
        [settings.kafka_indexing_topic, settings.kafka_dlq_topic],
        num_partitions=settings.kafka_topic_partitions,
        replication_factor=settings.kafka_replication_factor,
        client_id=f"{settings.kafka_client_id}-admin",
        security=security,
    )


async def _verify_schema(session_factory: async_sessionmaker[AsyncSession]) -> None:
    """Stop a worker deployed ahead of its migration. An unreachable database is not an
    error here: the worker loops already wait out PostgreSQL outages."""
    try:
        async with session_factory() as session:
            await require_current_schema(session)
    except PersistenceError as exc:
        logger.warning("Schema version not verified (%s); continuing.", type(exc).__name__)


async def execute_outbox_worker(args: argparse.Namespace, settings: Settings) -> int:
    """Run PostgreSQL -> Kafka outbox publisher worker."""
    require_production_config(settings, "publisher")
    security = KafkaSecurity.from_settings(settings)
    try:
        await _ensure_topics(settings, security)
    except (KafkaTransportError, OSError, TimeoutError) as exc:
        # Only broker reachability is tolerated; any other failure is a bug or a
        # misconfiguration and still stops the worker at startup.
        if getattr(args, "once", False):
            raise
        # Broker down at boot: start anyway. Nothing is claimed until the producer can
        # start, and publish failures while it is down never spend outbox attempts.
        logger.warning(
            "Kafka topic check failed at startup (%s); the publisher waits for the broker.",
            type(exc).__name__,
        )
    engine = create_postgres_engine(settings)
    session_factory = create_session_factory(engine)
    publisher = KafkaEventPublisher(
        settings.kafka_bootstrap_servers,
        client_id=f"{settings.kafka_client_id}-outbox",
        security=security,
    )
    outbox = OutboxPublisher(
        uow_factory=lambda: PostgresUnitOfWork(session_factory),
        publisher=publisher,
        topic=settings.kafka_indexing_topic,
        dlq_topic=settings.kafka_dlq_topic,
        worker_id=getattr(args, "worker_id", None),
        batch_size=settings.outbox_batch_size,
        lease_seconds=settings.outbox_lease_seconds,
        poll_interval_seconds=settings.outbox_poll_interval_seconds,
        retry_base_seconds=settings.outbox_retry_base_seconds,
        retry_max_seconds=settings.outbox_retry_max_seconds,
        metrics=PipelineMetrics(),
        metrics_log_interval_seconds=settings.worker_metrics_log_interval_seconds,
        fair_scheduling=settings.outbox_fair_scheduling,
        max_inflight_events=settings.outbox_max_inflight_events,
        backlog_probe_interval_seconds=settings.outbox_backlog_probe_interval_seconds,
        outage_backoff_max_seconds=settings.outbox_outage_backoff_max_seconds,
        heartbeat=HeartbeatFile(settings.worker_heartbeat_file),
        backlog_probe=(
            KafkaConsumerGroupBacklogProbe(
                settings.kafka_bootstrap_servers,
                topic=settings.kafka_indexing_topic,
                group_id=settings.kafka_consumer_group,
                client_id=f"{settings.kafka_client_id}-backlog",
                security=security,
            )
            if settings.outbox_max_inflight_events > 0
            else None
        ),
    )
    try:
        if getattr(args, "once", False):
            await publisher.start()
            try:
                published = await outbox.publish_once()
                logger.info("Outbox --once published %d event(s).", published)
            finally:
                await outbox.close()
            return 0

        stop_event = asyncio.Event()
        _install_stop_signal_handlers(asyncio.get_running_loop(), stop_event)
        await _verify_schema(session_factory)
        await outbox.run(stop_event=stop_event)
        return 0
    finally:
        await engine.dispose()


async def execute_indexing_worker(args: argparse.Namespace, settings: Settings) -> int:
    """Run Kafka -> FastEmbed -> Qdrant indexing consumer worker."""
    require_production_config(settings, "indexer")
    security = KafkaSecurity.from_settings(settings)
    provider, _provider_name, dimension = _build_embedding_provider(
        settings,
        provider_override=getattr(args, "provider", None),
    )
    collection_name = (
        args.collection if getattr(args, "collection", None) else settings.qdrant_collection
    )
    qdrant_url = args.qdrant_url if getattr(args, "qdrant_url", None) else settings.qdrant_url

    await _ensure_topics(settings, security)

    engine = create_postgres_engine(settings)
    session_factory = create_session_factory(engine)
    qdrant_client = AsyncQdrantClient(
        url=qdrant_url,
        api_key=unwrap_secret(settings.qdrant_api_key),
        check_compatibility=False,
        limits=CONNECTION_LIMITS,
        timeout=settings.qdrant_timeout_seconds,
    )
    vector_store = QdrantVectorStore(
        client=qdrant_client,
        collection_name=collection_name,
        dimension=dimension,
    )
    await vector_store.init_collection()

    from uuid import uuid4 as _uuid4

    dlq_publisher = KafkaEventPublisher(
        settings.kafka_bootstrap_servers,
        client_id=f"{settings.kafka_client_id}-dlq",
        security=security,
    )
    metrics = PipelineMetrics()

    async def _handle_malformed(
        src_topic: str,
        partition: int,
        offset: int,
        raw_bytes: bytes,
        error_text: str,
    ) -> None:
        metrics.inc_dead_letters()
        nil_id = UUID(int=0)
        poison_env = EventEnvelope(
            schema_version=1,
            event_id=_uuid4(),
            event_type=f"{OutboxEventType.UPSERT_VERSION_CHUNKS.value}.poison",
            aggregate_type="kafka_record",
            aggregate_id=nil_id,
            tenant_id=nil_id,
            collection_id=nil_id,
            collection_generation=1,
            generation=0,
            idempotency_key=f"poison:{src_topic}:{partition}:{offset}",
            payload={
                "source_topic": src_topic,
                "partition": partition,
                "offset": offset,
                "error": error_text[:512],
                "payload_size": len(raw_bytes),
            },
        )
        await dlq_publisher.publish(settings.kafka_dlq_topic, poison_env)

    consumer = KafkaEventConsumer(
        settings.kafka_bootstrap_servers,
        topics=[settings.kafka_indexing_topic],
        group_id=settings.kafka_consumer_group,
        client_id=f"{settings.kafka_client_id}-consumer",
        on_malformed_record=_handle_malformed,
        security=security,
    )
    usage = (
        UsageRecorder.from_settings(settings, PostgresUsageStore(session_factory), metrics)
        if settings.usage_tracking_enabled
        else None
    )
    worker = DistributedIndexingWorker(
        uow_factory=lambda: PostgresUnitOfWork(session_factory),
        consumer=consumer,
        embedding_provider=provider,
        vector_store=vector_store,
        dlq_publisher=dlq_publisher,
        dlq_topic=settings.kafka_dlq_topic,
        worker_id=getattr(args, "worker_id", None),
        max_retries=settings.worker_max_retries,
        retry_base_seconds=settings.worker_retry_base_seconds,
        retry_max_seconds=settings.worker_retry_max_seconds,
        poll_timeout_ms=settings.worker_poll_timeout_ms,
        batch_size=settings.worker_batch_size,
        metrics=metrics,
        space_registry=_space_registry(settings, qdrant_client),
        metrics_log_interval_seconds=settings.worker_metrics_log_interval_seconds,
        heartbeat=HeartbeatFile(settings.worker_heartbeat_file),
    )
    try:
        if getattr(args, "once", False):
            await consumer.start()
            await dlq_publisher.start()
            try:
                handled = await worker.process_once()
                logger.info("Indexing worker --once processed %d event(s).", handled)
            finally:
                await consumer.stop()
                await dlq_publisher.stop()
            return 0

        stop_event = asyncio.Event()
        _install_stop_signal_handlers(asyncio.get_running_loop(), stop_event)
        await _verify_schema(session_factory)
        if usage is not None:
            usage.start(settings.usage_flush_seconds)
        await worker.run(stop_event=stop_event)
        return 0
    finally:
        if usage is not None:
            await usage.close()
        await _close_resources(vector_store, qdrant_client)
        await engine.dispose()


async def execute_reconciliation(
    args: argparse.Namespace,
    settings: Settings,
) -> list[ReconciliationReport]:
    """Compare authoritative PostgreSQL chunks with Qdrant points, per collection."""
    provider, _provider_name, dimension = _build_embedding_provider(
        settings,
        provider_override=getattr(args, "provider", None),
    )
    tenant_id = (
        UUID(args.tenant_id)
        if getattr(args, "tenant_id", None)
        else derive_tenant_uuid(getattr(args, "tenant_slug", "default"))
    )
    collection_name = (
        args.collection if getattr(args, "collection", None) else settings.qdrant_collection
    )
    collection_id = (
        UUID(args.collection_id)
        if getattr(args, "collection_id", None)
        else derive_collection_uuid(tenant_id, collection_name)
    )
    qdrant_url = args.qdrant_url if getattr(args, "qdrant_url", None) else settings.qdrant_url

    engine = create_postgres_engine(settings)
    session_factory = create_session_factory(engine)
    qdrant_client = AsyncQdrantClient(
        url=qdrant_url,
        api_key=unwrap_secret(settings.qdrant_api_key),
        check_compatibility=False,
        limits=CONNECTION_LIMITS,
        timeout=settings.qdrant_timeout_seconds,
    )
    vector_store = QdrantVectorStore(
        client=qdrant_client,
        collection_name=collection_name,
        dimension=dimension,
    )
    try:
        service = QdrantReconciliationService(
            uow_factory=lambda: PostgresUnitOfWork(session_factory),
            vector_store=vector_store,
            embedding_provider=provider,
            batch_size=settings.reconcile_batch_size,
            metrics=PipelineMetrics(),
            space_registry=_space_registry(settings, qdrant_client),
        )
        targets = [(tenant_id, collection_id)]
        if getattr(args, "all_collections", False):
            targets = await PostgresOperations(session_factory).list_collections()
        return [
            await service.reconcile_collection(
                tenant_id=tenant,
                collection_id=collection,
                repair=bool(getattr(args, "repair", False)),
            )
            for tenant, collection in targets
        ]
    finally:
        await _close_resources(vector_store, qdrant_client)
        await engine.dispose()


def run_index_command(args: argparse.Namespace) -> int:
    """Handler for 'index' subcommand."""
    settings = get_settings()
    if args.log_level:
        settings = settings.model_copy(update={"log_level": args.log_level})
    setup_logging(settings)

    try:
        if getattr(args, "distributed", False):
            failures: list[str] = []
            receipts = asyncio.run(execute_distributed_indexing(args, settings, failures))
            print_distributed_ingestion_report(args.path, receipts)
            for failure in failures:
                print(f"[ERROR] {failure}", file=sys.stderr)
            return 1 if failures else 0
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
            cache_dir=settings.embedding_cache_dir,
            threads=settings.embedding_threads,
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
    vector_store: BaseVectorStore | None = None
    lexical_index: BaseLexicalIndex | None = None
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
                limits=CONNECTION_LIMITS,
                timeout=settings.qdrant_timeout_seconds,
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

            fusion = build_fusion(
                settings.fusion_strategy,
                rrf_k=settings.rrf_k,
                dense_weight=settings.rrf_dense_weight,
                lexical_weight=settings.rrf_lexical_weight,
            )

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
        await _close_resources(lexical_index, vector_store, qdrant_client)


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


def run_worker_command(args: argparse.Namespace) -> int:
    """Handler for 'worker' subcommands."""
    settings = get_settings()
    if getattr(args, "log_level", None):
        settings = settings.model_copy(update={"log_level": args.log_level})
    setup_logging(settings)

    try:
        if args.worker_target == "outbox":
            return asyncio.run(execute_outbox_worker(args, settings))
        if args.worker_target == "indexing":
            return asyncio.run(execute_indexing_worker(args, settings))
        return 0
    except ValueError as exc:
        logger.error("Worker failed: invalid configuration (%s).", exc)
        print(f"\n[ERROR] Invalid configuration: {exc}", file=sys.stderr)
        return 1
    except RAGForgeError as exc:
        logger.error("Worker failed (%s): %s", type(exc).__name__, exc)
        print(f"\n[ERROR] Worker error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        logger.exception("Unexpected worker error: %s", type(exc).__name__)
        print(f"\n[FATAL] Unexpected worker error: {exc}", file=sys.stderr)
        return 1


def _reconciliation_payload(report: ReconciliationReport) -> dict[str, Any]:
    return {
        "tenant_id": str(report.tenant_id),
        "collection_id": str(report.collection_id),
        "active_collection_generation": report.active_collection_generation,
        "expected_active_points": report.expected_active_points,
        "qdrant_points_scanned": report.qdrant_points_scanned,
        "missing_count": len(report.missing_point_ids),
        "stale_count": len(report.stale_point_ids),
        "orphaned_count": len(report.orphaned_point_ids),
        "repaired_missing": report.repaired_missing,
        "repaired_deleted": report.repaired_deleted,
        "total_discrepancies": report.total_discrepancies,
    }


def run_reconcile_command(args: argparse.Namespace) -> int:
    """Handler for 'reconcile' subcommand."""
    settings = get_settings()
    if getattr(args, "log_level", None):
        settings = settings.model_copy(update={"log_level": args.log_level})
    setup_logging(settings)

    try:
        reports = asyncio.run(execute_reconciliation(args, settings))
        payloads = [_reconciliation_payload(report) for report in reports]
        if getattr(args, "json", False):
            single = not getattr(args, "all_collections", False)
            print(json.dumps(payloads[0] if single else payloads, indent=2))
        else:
            for payload in payloads:
                print("\n" + "=" * 54)
                print(" RAGFORGE QDRANT RECONCILIATION REPORT")
                print("=" * 54)
                for key, val in payload.items():
                    print(f" {key:<30} {val}")
                print("=" * 54 + "\n")
        return 0
    except ValueError as exc:
        logger.error("Reconciliation failed: invalid parameter (%s).", exc)
        print(f"\n[ERROR] Invalid parameter: {exc}", file=sys.stderr)
        return 1
    except RAGForgeError as exc:
        logger.error("Reconciliation failed (%s): %s", type(exc).__name__, exc)
        print(f"\n[ERROR] Reconciliation error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        logger.exception("Unexpected reconciliation error: %s", type(exc).__name__)
        print(f"\n[FATAL] Unexpected reconciliation error: {exc}", file=sys.stderr)
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Main CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "index":
        return run_index_command(args)

    if args.command == "worker":
        if getattr(args, "worker_target", None) in {"outbox", "indexing"}:
            return run_worker_command(args)
        parser.print_help()
        return 0

    if args.command == "reconcile":
        return run_reconcile_command(args)

    if args.command == "api-keys":
        if getattr(args, "api_keys_command", None):
            return run_api_keys_command(args)
        parser.print_help()
        return 0

    if args.command == "embeddings":
        if getattr(args, "embeddings_command", None):
            return run_embeddings_command(args)
        parser.print_help()
        return 0

    if args.command == "outbox":
        if getattr(args, "outbox_command", None):
            return run_outbox_command(args)
        parser.print_help()
        return 0

    if args.command == "documents":
        if getattr(args, "documents_command", None):
            return run_documents_command(args)
        parser.print_help()
        return 0

    if args.command in {"ops", "config"}:
        if getattr(args, f"{args.command}_command", None):
            return run_ops_command(args)
        parser.print_help()
        return 0

    if args.command == "usage":
        return run_usage_command(args)

    if args.command == "evaluate":
        if getattr(args, "eval_target", None) == "retrieval":
            return run_evaluate_retrieval_command(args)
        if getattr(args, "eval_target", None) in EVALUATE_COMMANDS:
            return run_evaluate_command(args)
        parser.print_help()
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
