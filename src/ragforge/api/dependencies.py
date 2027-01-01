"""Application dependency providers and wiring for FastAPI and domain services."""

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from typing import Annotated, Any, cast

from fastapi import Depends, Request
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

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
from ragforge.adapters.lexical import BM25LexicalIndex
from ragforge.adapters.llm import GroqLLMProvider, OpenAILLMProvider
from ragforge.adapters.loaders import ExtractedFileLoader
from ragforge.adapters.postgres import (
    PostgresDocumentCatalog,
    PostgresOperations,
    PostgresTenantChunkAuthority,
    PostgresUnitOfWork,
    PostgresUsageStore,
    create_postgres_engine,
    create_session_factory,
)
from ragforge.adapters.rerankers import DeterministicReranker
from ragforge.adapters.state import JsonFileIndexStateStore
from ragforge.adapters.vector_stores import QdrantVectorStore
from ragforge.adapters.vector_stores.qdrant import CONNECTION_LIMITS
from ragforge.core.config import (
    Settings,
    get_settings,
    resolve_vector_dimension,
    unwrap_secret,
)
from ragforge.core.metrics import PipelineMetrics
from ragforge.core.pricing import LLMPrices
from ragforge.domain.exceptions import (
    ConfigurationError,
    LLMConfigurationError,
    PersistenceError,
)
from ragforge.domain.models import is_valid_qdrant_collection_name
from ragforge.extraction.runner import build_extractor
from ragforge.ports.catalog import BaseDocumentCatalog
from ragforge.ports.embedding_spaces import BaseEmbeddingSpaceRegistry
from ragforge.ports.embeddings import BaseEmbeddingProvider
from ragforge.ports.extraction import BaseDocumentExtractor
from ragforge.ports.fusion import BaseScoreFusion
from ragforge.ports.lexical import BaseLexicalIndex
from ragforge.ports.llm import BaseLLMProvider
from ragforge.ports.reranker import BaseReranker
from ragforge.ports.retrieval_authority import BaseTenantChunkAuthority
from ragforge.ports.state import BaseIndexStateStore
from ragforge.ports.usage import BaseUsageStore
from ragforge.ports.vector_store import BaseVectorStore
from ragforge.services.api_credentials import ApiCredentialService
from ragforge.services.claim_verifier import LLMClaimVerifier
from ragforge.services.distributed_ingestion import (
    DistributedIngestionService,
    EmbeddingSpaceProvisioning,
)
from ragforge.services.indexing import IndexingService
from ragforge.services.llm_budget import LLMBudget
from ragforge.services.llm_router import LLMRouter
from ragforge.services.prompt import build_prompt_builder
from ragforge.services.rag import RAGGenerationService
from ragforge.services.reconciliation import QdrantReconciliationService
from ragforge.services.retrieval import RetrievalService
from ragforge.services.tenant_quota import TenantQuotaGuard, TenantQuotas
from ragforge.services.usage import UsageRecorder

logger = logging.getLogger(__name__)

# Shared lexical index and metrics for standalone usage across services
_shared_lexical_index: BM25LexicalIndex | None = None
_shared_metrics: PipelineMetrics | None = None


class _PostgresEngineResource:
    """Lifecycle wrapper exposing async close() for an AsyncEngine."""

    def __init__(
        self,
        engine: AsyncEngine,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        self.engine = engine
        self.session_factory = session_factory

    async def close(self) -> None:
        await self.engine.dispose()


def reset_dependencies() -> None:
    """Reset shared dependency singletons (useful for test isolation)."""
    global _shared_lexical_index, _shared_metrics
    _shared_lexical_index = None
    _shared_metrics = None


def _register_closable(request: Request | None, resource: Any) -> None:
    """Register a closable adapter onto request.app.state for shutdown cleanup."""
    if request is None:
        return
    closables = getattr(request.app.state, "_closables", None)
    if closables is None:
        closables = []
        request.app.state._closables = closables
    if not any(existing is resource for existing in closables) and hasattr(resource, "close"):
        closables.append(resource)


def _resolve_settings(settings: Settings | None, request: Request | None) -> Settings:
    """Resolve Settings instance preferring explicit argument, then app.state, then global."""
    if isinstance(settings, Settings):
        return settings
    if request is not None:
        app_settings = getattr(request.app.state, "settings", None)
        if isinstance(app_settings, Settings):
            return app_settings
    return get_settings()


def get_lexical_index(
    settings: Settings | None = None,
    request: Request = None,  # type: ignore[assignment]
) -> BaseLexicalIndex | None:
    """Get application-scoped or shared BM25LexicalIndex if hybrid retrieval is enabled.

    Returns None if hybrid retrieval is disabled in configuration.
    When enabled, ensures the lexical index instance is shared between
    IndexingService and RetrievalService within the application scope.
    """
    if request is not None and get_lexical_index in request.app.dependency_overrides:
        return cast(BaseLexicalIndex | None, request.app.dependency_overrides[get_lexical_index]())

    global _shared_lexical_index
    app_settings = _resolve_settings(settings, request)
    if not app_settings.hybrid_enabled:
        return None

    if request is not None:
        lexical = getattr(request.app.state, "lexical_index", None)
        if lexical is None:
            logger.info(
                "Initializing app-scoped BM25LexicalIndex for hybrid retrieval (index_file=%s).",
                app_settings.lexical_index_file,
            )
            lexical = BM25LexicalIndex(index_file=app_settings.lexical_index_file)
            request.app.state.lexical_index = lexical
            _register_closable(request, lexical)
        return cast(BaseLexicalIndex, lexical)

    if _shared_lexical_index is None:
        logger.info(
            "Initializing shared BM25LexicalIndex instance for hybrid retrieval (index_file=%s).",
            app_settings.lexical_index_file,
        )
        _shared_lexical_index = BM25LexicalIndex(index_file=app_settings.lexical_index_file)
    return _shared_lexical_index


def get_fusion(
    settings: Settings | None = None,
    request: Request = None,  # type: ignore[assignment]
) -> BaseScoreFusion | None:
    """Get the configured score fusion adapter if hybrid retrieval is enabled.

    Returns None if hybrid retrieval is disabled in configuration.
    """
    if request is not None and get_fusion in request.app.dependency_overrides:
        return cast(BaseScoreFusion | None, request.app.dependency_overrides[get_fusion]())

    app_settings = _resolve_settings(settings, request)
    if not app_settings.hybrid_enabled:
        return None

    if request is not None:
        fusion = getattr(request.app.state, "fusion", None)
        if fusion is not None:
            return cast(BaseScoreFusion, fusion)

    try:
        fusion = build_fusion(
            app_settings.fusion_strategy,
            rrf_k=app_settings.rrf_k,
            dense_weight=app_settings.rrf_dense_weight,
            lexical_weight=app_settings.rrf_lexical_weight,
        )
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc

    if request is not None:
        request.app.state.fusion = fusion
    return fusion


def get_embedding_provider(
    settings: Annotated[Settings | None, Depends(get_settings)] = None,
    request: Request = None,  # type: ignore[assignment]
) -> BaseEmbeddingProvider:
    """Instantiate or retrieve the application-scoped embedding provider adapter."""
    if request is not None and get_embedding_provider in request.app.dependency_overrides:
        return cast(
            BaseEmbeddingProvider, request.app.dependency_overrides[get_embedding_provider]()
        )

    app_settings = _resolve_settings(settings, request)
    if request is not None:
        cached_provider = getattr(request.app.state, "embedding_provider", None)
        if cached_provider is not None:
            return cast(BaseEmbeddingProvider, cached_provider)

    provider_name = app_settings.embedding_provider.strip().lower()
    provider: BaseEmbeddingProvider
    if provider_name == "fastembed":
        provider = FastEmbedProvider(
            model_name=app_settings.embedding_model,
            cache_dir=app_settings.embedding_cache_dir,
            threads=app_settings.embedding_threads,
        )
    elif provider_name == "deterministic":
        provider = DeterministicEmbeddingProvider(dimension=app_settings.qdrant_vector_dimension)
    else:
        raise ConfigurationError(
            f"Unsupported embedding provider '{app_settings.embedding_provider}'. "
            "Supported providers: 'deterministic', 'fastembed'."
        )

    if request is not None:
        request.app.state.embedding_provider = provider
    return provider


def get_vector_store(
    settings: Settings | None = None,
    request: Request = None,  # type: ignore[assignment]
) -> BaseVectorStore:
    """Instantiate or retrieve the application-scoped vector store adapter."""
    if request is not None and get_vector_store in request.app.dependency_overrides:
        return cast(BaseVectorStore, request.app.dependency_overrides[get_vector_store]())

    app_settings = _resolve_settings(settings, request)
    if request is not None:
        store = getattr(request.app.state, "vector_store", None)
        if store is not None:
            return cast(BaseVectorStore, store)

    embedding_provider = get_embedding_provider(app_settings, request=request)
    dimension = resolve_vector_dimension(app_settings, embedding_provider)

    store = QdrantVectorStore(
        url=app_settings.qdrant_url,
        timeout=app_settings.qdrant_timeout_seconds,
        api_key=unwrap_secret(app_settings.qdrant_api_key),
        collection_name=app_settings.qdrant_collection,
        dimension=dimension,
    )
    if request is not None:
        request.app.state.vector_store = store
        _register_closable(request, store)
    return store


def get_primary_llm_provider(
    settings: Settings | None = None,
    request: Request = None,  # type: ignore[assignment]
) -> BaseLLMProvider:
    """Instantiate primary LLM provider adapter."""
    if request is not None and get_primary_llm_provider in request.app.dependency_overrides:
        return cast(BaseLLMProvider, request.app.dependency_overrides[get_primary_llm_provider]())

    app_settings = _resolve_settings(settings, request)
    if request is not None:
        provider = getattr(request.app.state, "primary_llm_provider", None)
        if provider is not None:
            return cast(BaseLLMProvider, provider)

    llm_provider_name = app_settings.llm_provider.strip().lower()
    if llm_provider_name == "openai":
        provider = OpenAILLMProvider(
            api_key=unwrap_secret(app_settings.openai_api_key),
            model=app_settings.llm_model,
            temperature=app_settings.llm_temperature,
            max_tokens=app_settings.llm_max_tokens,
            timeout=app_settings.llm_timeout,
            max_retries=0,  # the router repeats calls, where the budget sees it
        )
    elif llm_provider_name == "groq":
        provider = GroqLLMProvider(
            api_key=unwrap_secret(app_settings.groq_api_key),
            model=app_settings.llm_model,
            temperature=app_settings.llm_temperature,
            max_tokens=app_settings.llm_max_tokens,
            timeout=app_settings.llm_timeout,
            max_retries=0,  # the router repeats calls, where the budget sees it
        )
    else:
        raise LLMConfigurationError(
            f"Unsupported primary LLM provider '{app_settings.llm_provider}'.",
            provider=app_settings.llm_provider,
        )

    if request is not None:
        request.app.state.primary_llm_provider = provider
    return provider


def get_fallback_llm_provider(
    settings: Settings | None = None,
    request: Request = None,  # type: ignore[assignment]
) -> BaseLLMProvider | None:
    """Instantiate fallback LLM provider adapter if configured."""
    if request is not None and get_fallback_llm_provider in request.app.dependency_overrides:
        return cast(
            BaseLLMProvider | None, request.app.dependency_overrides[get_fallback_llm_provider]()
        )

    app_settings = _resolve_settings(settings, request)
    if request is not None and hasattr(request.app.state, "fallback_llm_provider"):
        return cast(BaseLLMProvider | None, request.app.state.fallback_llm_provider)

    provider: BaseLLMProvider | None = None
    openai_api_key = unwrap_secret(app_settings.openai_api_key)
    groq_api_key = unwrap_secret(app_settings.groq_api_key)
    fallback_name = (
        app_settings.llm_fallback_provider.strip().lower()
        if app_settings.llm_fallback_provider is not None
        else None
    )
    if fallback_name == "openai":
        if openai_api_key:
            provider = OpenAILLMProvider(
                api_key=openai_api_key,
                model=app_settings.llm_fallback_model,
                temperature=app_settings.llm_temperature,
                max_tokens=app_settings.llm_max_tokens,
                timeout=app_settings.llm_timeout,
                max_retries=0,
            )
    elif fallback_name == "groq":
        if groq_api_key:
            provider = GroqLLMProvider(
                api_key=groq_api_key,
                model=app_settings.llm_fallback_model,
                temperature=app_settings.llm_temperature,
                max_tokens=app_settings.llm_max_tokens,
                timeout=app_settings.llm_timeout,
                max_retries=0,
            )
    elif fallback_name:
        raise LLMConfigurationError(
            f"Unsupported fallback LLM provider '{app_settings.llm_fallback_provider}'.",
            provider=app_settings.llm_fallback_provider,
        )
    if fallback_name and provider is None:
        logger.warning(
            "There is no fallback LLM provider: %s_API_KEY is not set. Provide it, or set "
            "RAGFORGE_LLM_FALLBACK_PROVIDER to an empty value.",
            fallback_name.upper(),
        )

    if request is not None:
        request.app.state.fallback_llm_provider = provider
    return provider


def get_reranker(
    settings: Settings | None = None,
    request: Request = None,  # type: ignore[assignment]
) -> BaseReranker | None:
    """Instantiate the configured reranker adapter if reranking is enabled."""
    if request is not None and get_reranker in request.app.dependency_overrides:
        return cast(BaseReranker | None, request.app.dependency_overrides[get_reranker]())

    app_settings = _resolve_settings(settings, request)
    if not app_settings.reranking_enabled:
        return None

    if request is not None:
        reranker = getattr(request.app.state, "reranker", None)
        if reranker is not None:
            return cast(BaseReranker, reranker)

    reranker_name = app_settings.reranker_provider.strip().lower()
    if reranker_name == "deterministic":
        reranker = DeterministicReranker()
    elif reranker_name == "cross_encoder":
        from ragforge.adapters.rerankers.cross_encoder import CrossEncoderReranker

        reranker = CrossEncoderReranker(
            app_settings.reranker_model,
            cache_dir=app_settings.embedding_cache_dir,
            threads=app_settings.embedding_threads,
            weight=app_settings.reranker_weight,
        )
        if request is not None:
            _register_closable(request, reranker)
    else:
        raise ConfigurationError(
            f"Unsupported reranker provider '{app_settings.reranker_provider}'. "
            "Supported providers: 'deterministic', 'cross_encoder'."
        )

    if request is not None:
        request.app.state.reranker = reranker
    return reranker


def get_embedding_space_registry(
    settings: Settings | None = None,
    request: Request = None,  # type: ignore[assignment]
) -> BaseEmbeddingSpaceRegistry | None:
    """App-scoped registry of embedding-space runtimes, or None without a database.

    Embedding spaces live in PostgreSQL; without ``RAGFORGE_DATABASE_URL`` no collection
    can be bound to one and every path stays on the configured provider and index.
    """
    if request is not None and get_embedding_space_registry in request.app.dependency_overrides:
        return cast(
            BaseEmbeddingSpaceRegistry | None,
            request.app.dependency_overrides[get_embedding_space_registry](),
        )
    app_settings = _resolve_settings(settings, request)
    if request is not None:
        cached = getattr(request.app.state, "embedding_space_registry", None)
        if cached is not None:
            return cast(BaseEmbeddingSpaceRegistry, cached)
    if app_settings.database_url is None:
        return None
    registry = QdrantEmbeddingSpaceRegistry(
        AsyncQdrantClient(
            url=app_settings.qdrant_url,
            api_key=unwrap_secret(app_settings.qdrant_api_key),
            check_compatibility=False,
            limits=CONNECTION_LIMITS,
            timeout=app_settings.qdrant_timeout_seconds,
        ),
        provider_options=EmbeddingProviderOptions(
            cache_dir=app_settings.embedding_cache_dir,
            threads=app_settings.embedding_threads,
        ),
        owns_client=True,
    )
    if request is not None:
        request.app.state.embedding_space_registry = registry
        _register_closable(request, registry)
    return registry


def get_retrieval_service(
    settings: Annotated[Settings | None, Depends(get_settings)] = None,
    request: Request = None,  # type: ignore[assignment]
) -> RetrievalService:
    """Dependency provider instantiating RetrievalService with wired ports."""
    if request is not None and get_retrieval_service in request.app.dependency_overrides:
        return cast(RetrievalService, request.app.dependency_overrides[get_retrieval_service]())

    app_settings = _resolve_settings(settings, request)
    if request is not None:
        cached_service = getattr(request.app.state, "retrieval_service", None)
        if cached_service is not None:
            return cast(RetrievalService, cached_service)

    embedding_provider = get_embedding_provider(app_settings, request=request)
    vector_store = get_vector_store(app_settings, request=request)
    lexical_index = get_lexical_index(app_settings, request=request)
    fusion = get_fusion(app_settings, request=request)
    chunk_authority = get_tenant_chunk_authority(app_settings, request=request)

    service = RetrievalService(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        lexical_index=lexical_index,
        fusion=fusion,
        default_search_strategy=app_settings.default_search_strategy,
        chunk_authority=chunk_authority,
        space_registry=get_embedding_space_registry(app_settings, request=request),
        metrics=get_metrics(request) if request is not None else None,
    )
    if request is not None:
        request.app.state.retrieval_service = service
    return service


def get_state_store(
    settings: Settings | None = None,
    request: Request = None,  # type: ignore[assignment]
) -> BaseIndexStateStore:
    """Instantiate or retrieve the application-scoped index state store adapter."""
    if request is not None and get_state_store in request.app.dependency_overrides:
        return cast(BaseIndexStateStore, request.app.dependency_overrides[get_state_store]())

    app_settings = _resolve_settings(settings, request)
    if request is not None:
        cached_state_store = getattr(request.app.state, "state_store", None)
        if cached_state_store is not None:
            return cast(BaseIndexStateStore, cached_state_store)

    state_store = JsonFileIndexStateStore(file_path=app_settings.index_state_file)
    if request is not None:
        request.app.state.state_store = state_store
        _register_closable(request, state_store)
    return state_store


def get_indexing_service(
    settings: Annotated[Settings | None, Depends(get_settings)] = None,
    request: Request = None,  # type: ignore[assignment]
) -> IndexingService:
    """Dependency provider instantiating IndexingService with wired ports."""
    if request is not None and get_indexing_service in request.app.dependency_overrides:
        return cast(IndexingService, request.app.dependency_overrides[get_indexing_service]())

    app_settings = _resolve_settings(settings, request)
    if request is not None:
        cached_service = getattr(request.app.state, "indexing_service", None)
        if cached_service is not None:
            return cast(IndexingService, cached_service)

    embedding_provider = get_embedding_provider(app_settings, request=request)
    vector_store = get_vector_store(app_settings, request=request)
    lexical_index = get_lexical_index(app_settings, request=request)
    state_store = get_state_store(app_settings, request=request)

    service = IndexingService(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        state_store=state_store,
        batch_size=app_settings.indexing_batch_size,
        lexical_index=lexical_index,
        collection_name=app_settings.qdrant_collection,
        file_loader=ExtractedFileLoader(get_document_extractor(app_settings, request=request)),
        structure_chunker=StructureChunker(
            app_settings.structure_chunk_chars, app_settings.structure_chunk_overlap
        ),
    )
    if request is not None:
        request.app.state.indexing_service = service
    return service


def get_rag_service(
    settings: Annotated[Settings | None, Depends(get_settings)] = None,
    request: Request = None,  # type: ignore[assignment]
) -> RAGGenerationService:
    """Dependency provider instantiating the default RAG generation service."""
    if request is not None and get_rag_service in request.app.dependency_overrides:
        return cast(RAGGenerationService, request.app.dependency_overrides[get_rag_service]())

    app_settings = _resolve_settings(settings, request)
    if request is not None:
        cached_rag = getattr(request.app.state, "rag_service", None)
        if cached_rag is not None:
            return cast(RAGGenerationService, cached_rag)

    retrieval_service = get_retrieval_service(app_settings, request=request)
    primary_provider = get_primary_llm_provider(app_settings, request=request)
    fallback_provider = get_fallback_llm_provider(app_settings, request=request)
    reranker = get_reranker(app_settings, request=request)

    budget = getattr(request.app.state, "llm_budget", None) if request is not None else None
    if request is not None and budget is None:
        # The application sets it at startup; an answer without the limit would be worse than none.
        LLMBudget.from_settings(app_settings, None, None, None)
    llm_router = LLMRouter(
        primary_provider=primary_provider,
        fallback_provider=fallback_provider,
        metrics=get_metrics(request) if request is not None else None,
        prices=LLMPrices(app_settings.llm_prices),
        budget=budget,
        # Only without a fallback, which is the better second attempt: repeating a call that hangs
        # would use up the time of the whole query before the fallback had its turn.
        retries=1,
    )
    service = RAGGenerationService(
        retrieval_service=retrieval_service,
        llm_router=llm_router,
        reranker=reranker,
        reranking_enabled=app_settings.reranking_enabled,
        candidate_k=app_settings.rerank_candidate_k,
        default_top_k=app_settings.rerank_top_k if app_settings.reranking_enabled else 5,
        default_temperature=app_settings.llm_temperature,
        default_max_tokens=app_settings.llm_max_tokens,
        hybrid_candidate_k=app_settings.hybrid_candidate_k,
        rerank_timeout_seconds=app_settings.rerank_timeout_seconds,
        metrics=get_metrics(request) if request is not None else None,
        prompt_builder=build_prompt_builder(app_settings.rag_prompt_version),
        claim_verifier=(
            LLMClaimVerifier(llm_router) if app_settings.claim_verification == "llm" else None
        ),
        withhold_unsupported=app_settings.withhold_unsupported_answers,
    )
    if request is not None:
        request.app.state.rag_service = service
    return service


def get_metrics(request: Request = None) -> PipelineMetrics:  # type: ignore[assignment]
    """Return application-scoped observability metrics recorder."""
    if request is not None and get_metrics in request.app.dependency_overrides:
        return cast(PipelineMetrics, request.app.dependency_overrides[get_metrics]())

    global _shared_metrics
    if request is not None:
        metrics = getattr(request.app.state, "metrics", None)
        if metrics is None:
            metrics = PipelineMetrics()
            request.app.state.metrics = metrics
        return cast(PipelineMetrics, metrics)

    if _shared_metrics is None:
        _shared_metrics = PipelineMetrics()
    return _shared_metrics


def get_uow_factory(
    settings: Settings | None = None,
    request: Request = None,  # type: ignore[assignment]
) -> Callable[[], PostgresUnitOfWork]:
    """Build or retrieve an app-scoped PostgreSQL Unit of Work factory."""
    if request is not None and get_uow_factory in request.app.dependency_overrides:
        return cast(
            Callable[[], PostgresUnitOfWork],
            request.app.dependency_overrides[get_uow_factory](),
        )

    app_settings = _resolve_settings(settings, request)
    if request is not None:
        cached = getattr(request.app.state, "postgres_resource", None)
        if isinstance(cached, _PostgresEngineResource):
            session_factory = cached.session_factory
            return lambda: PostgresUnitOfWork(session_factory)

    if app_settings.database_url is None:
        raise ConfigurationError(
            "RAGFORGE_DATABASE_URL must be configured to use PostgreSQL persistence."
        )

    engine = create_postgres_engine(app_settings)
    session_factory = create_session_factory(engine)
    resource = _PostgresEngineResource(engine=engine, session_factory=session_factory)
    if request is not None:
        request.app.state.postgres_resource = resource
        _register_closable(request, resource)

    return lambda: PostgresUnitOfWork(session_factory)


def _postgres_operations(request: Request) -> PostgresOperations | None:
    if _resolve_settings(None, request).database_url is None:
        return None
    if get_uow_factory in request.app.dependency_overrides:
        return None  # test wiring without an engine of its own
    get_uow_factory(request=request)  # creates the app-scoped engine on first use
    resource = request.app.state.postgres_resource
    return PostgresOperations(resource.session_factory)


def get_tenant_quota_guard(request: Request) -> TenantQuotaGuard | None:
    """App-scoped tenant quota guard, or None without a database."""
    cached = getattr(request.app.state, "tenant_quota_guard", None)
    if cached is not None:
        return cast(TenantQuotaGuard, cached)
    operations = _postgres_operations(request)
    if operations is None:
        return None
    settings = _resolve_settings(None, request)
    guard = TenantQuotaGuard(
        operations,
        TenantQuotas(
            max_documents=settings.tenant_max_documents,
            max_collections=settings.tenant_max_collections,
            max_pending_events=settings.tenant_max_pending_events,
        ),
        cache_seconds=settings.tenant_usage_cache_seconds,
    )
    request.app.state.tenant_quota_guard = guard
    return guard


_BACKLOG_TIMEOUT_SECONDS = 5.0


async def get_pipeline_backlog(request: Request) -> dict[str, Any] | None:
    """Backlog gauges from PostgreSQL, cached; None when unavailable or not configured.

    A failure is cached too, so scraping never adds load to a struggling database.
    """
    state = request.app.state
    now = time.monotonic()
    measured_at, backlog = getattr(state, "pipeline_backlog", (float("-inf"), None))
    if now - measured_at < _resolve_settings(None, request).metrics_backlog_cache_seconds:
        return cast(dict[str, Any] | None, backlog)
    operations = _postgres_operations(request)
    if operations is None:
        return None
    state.pipeline_backlog = (now, backlog)  # concurrent scrapes reuse the previous value
    try:
        async with asyncio.timeout(_BACKLOG_TIMEOUT_SECONDS):
            backlog = (await operations.pipeline_backlog()).to_dict()
    except (PersistenceError, TimeoutError) as exc:
        logger.warning("Pipeline backlog is unavailable: %s", type(exc).__name__)
        backlog = None
    state.pipeline_backlog = (now, backlog)
    return backlog


def get_tenant_chunk_authority(
    settings: Settings | None = None,
    request: Request = None,  # type: ignore[assignment]
) -> BaseTenantChunkAuthority | None:
    """PostgreSQL authority for tenant-scoped retrieval, or None without a database.

    Without ``RAGFORGE_DATABASE_URL`` tenant-scoped retrieval is unavailable and the
    retrieval service fails closed for any tenant request; the legacy single-tenant path
    is unaffected. The engine is created lazily (no connection until first use).
    """
    if request is not None and get_tenant_chunk_authority in request.app.dependency_overrides:
        return cast(
            BaseTenantChunkAuthority | None,
            request.app.dependency_overrides[get_tenant_chunk_authority](),
        )
    app_settings = _resolve_settings(settings, request)
    if app_settings.database_url is None:
        return None
    return PostgresTenantChunkAuthority(
        get_uow_factory(app_settings, request=request),
        lexical_ranking=app_settings.lexical_ranking,
        rank_normalization=app_settings.lexical_rank_normalization,
        rerank_candidates=app_settings.lexical_rerank_candidates,
    )


def get_api_credential_service(
    settings: Annotated[Settings | None, Depends(get_settings)] = None,
    request: Request = None,  # type: ignore[assignment]
) -> ApiCredentialService | None:
    """Managed API credential service, or None when no database is configured.

    ``None`` never means "allow": without a credential store, managed keys are refused
    and production-like environments refuse to start (see ``validate_api_auth_configuration``).
    """
    if request is not None and get_api_credential_service in request.app.dependency_overrides:
        return cast(
            ApiCredentialService | None,
            request.app.dependency_overrides[get_api_credential_service](),
        )
    app_settings = _resolve_settings(settings, request)
    if request is not None:
        cached = getattr(request.app.state, "api_credential_service", None)
        if cached is not None:
            return cast(ApiCredentialService, cached)
    if app_settings.database_url is None:
        return None
    service = ApiCredentialService(
        get_uow_factory(app_settings, request=request),
        metrics=get_metrics(request=request),
        last_used_interval_seconds=app_settings.api_key_last_used_interval_seconds,
    )
    if request is not None:
        request.app.state.api_credential_service = service
    return service


_extractor_creation = threading.Lock()


def get_document_extractor(
    settings: Annotated[Settings | None, Depends(get_settings)] = None,
    request: Request = None,  # type: ignore[assignment]
) -> BaseDocumentExtractor:
    """App-scoped extractor; its limits on concurrent files hold for the whole process."""
    if request is not None and get_document_extractor in request.app.dependency_overrides:
        return cast(
            BaseDocumentExtractor, request.app.dependency_overrides[get_document_extractor]()
        )
    app_settings = _resolve_settings(settings, request)
    if request is None:
        return build_extractor(app_settings)
    # Requests get here in parallel threads. Two extractors would each allow the whole limit.
    with _extractor_creation:
        extractor = getattr(request.app.state, "document_extractor", None)
        if extractor is None:
            extractor = build_extractor(app_settings, metrics=get_metrics(request))
            request.app.state.document_extractor = extractor
            _register_closable(request, extractor)
    return cast(BaseDocumentExtractor, extractor)


def get_document_catalog(request: Request) -> BaseDocumentCatalog:
    """Reader of stored documents.

    Raises:
        ConfigurationError: no database is configured.
    """
    get_uow_factory(request=request)  # creates the app-scoped engine on first use
    return PostgresDocumentCatalog(request.app.state.postgres_resource.session_factory)


def get_usage_store(request: Request) -> BaseUsageStore:
    """Store of usage statistics.

    Raises:
        ConfigurationError: no database is configured.
    """
    get_uow_factory(request=request)  # creates the app-scoped engine on first use
    return PostgresUsageStore(request.app.state.postgres_resource.session_factory)


def start_usage_recorder(request: Request) -> UsageRecorder | None:
    """Count the usage of this process in PostgreSQL, or None if that is off."""
    settings = _resolve_settings(None, request)
    if (
        not settings.usage_tracking_enabled
        or settings.database_url is None
        or get_uow_factory in request.app.dependency_overrides  # test wiring without an engine
    ):
        LLMBudget.from_settings(settings, None, None, None)  # refuses to start with a limit
        return None
    store, metrics = get_usage_store(request), get_metrics(request)
    recorder = UsageRecorder.from_settings(settings, store, metrics)
    request.app.state.llm_budget = LLMBudget.from_settings(settings, recorder, store, metrics)
    recorder.start(settings.usage_flush_seconds)
    return recorder


def get_distributed_ingestion_service(
    settings: Annotated[Settings | None, Depends(get_settings)] = None,
    request: Request = None,  # type: ignore[assignment]
) -> DistributedIngestionService:
    """Dependency provider for transactional PostgreSQL + Outbox ingestion service."""
    if (
        request is not None
        and get_distributed_ingestion_service in request.app.dependency_overrides
    ):
        return cast(
            DistributedIngestionService,
            request.app.dependency_overrides[get_distributed_ingestion_service](),
        )

    app_settings = _resolve_settings(settings, request)
    if request is not None:
        cached = getattr(request.app.state, "distributed_ingestion_service", None)
        if cached is not None:
            return cast(DistributedIngestionService, cached)

    uow_factory = get_uow_factory(app_settings, request=request)
    service = DistributedIngestionService(
        uow_factory=uow_factory,
        provisioning_space=configured_provisioning_space(app_settings, request=request),
        extractor=get_document_extractor(app_settings, request=request),
        structure_chunker=StructureChunker(
            app_settings.structure_chunk_chars, app_settings.structure_chunk_overlap
        ),
    )
    if request is not None:
        request.app.state.distributed_ingestion_service = service
    return service


def configured_provisioning_space(
    settings: Settings,
    request: Request = None,  # type: ignore[assignment]
) -> EmbeddingSpaceProvisioning | None:
    """Space that newly provisioned collections are bound to: the configured index.

    The workers' configured Qdrant collection really holds those vectors, so binding new
    collections to it changes nothing about where they are written or read.
    """
    if not is_valid_qdrant_collection_name(settings.qdrant_collection):
        logger.warning(
            "Configured Qdrant collection name is not a valid embedding-space index name; "
            "new collections stay unbound."
        )
        return None
    provider = get_embedding_provider(settings, request=request)
    dimension = resolve_vector_dimension(settings, provider)
    return EmbeddingSpaceProvisioning(
        spec=configured_embedding_space_spec(
            settings.embedding_provider, settings.embedding_model, dimension
        ),
        qdrant_collection=settings.qdrant_collection,
    )


def get_reconciliation_service(
    settings: Annotated[Settings | None, Depends(get_settings)] = None,
    request: Request = None,  # type: ignore[assignment]
) -> QdrantReconciliationService:
    """Dependency provider for PostgreSQL vs Qdrant reconciliation."""
    if request is not None and get_reconciliation_service in request.app.dependency_overrides:
        return cast(
            QdrantReconciliationService,
            request.app.dependency_overrides[get_reconciliation_service](),
        )

    app_settings = _resolve_settings(settings, request)
    uow_factory = get_uow_factory(app_settings, request=request)
    vector_store = get_vector_store(app_settings, request=request)
    if not isinstance(vector_store, QdrantVectorStore):
        raise ConfigurationError("QdrantVectorStore is required for Qdrant reconciliation.")
    embedding_provider = get_embedding_provider(app_settings, request=request)
    metrics = get_metrics(request=request)
    return QdrantReconciliationService(
        uow_factory=uow_factory,
        vector_store=vector_store,
        embedding_provider=embedding_provider,
        metrics=metrics,
        space_registry=get_embedding_space_registry(app_settings, request=request),
    )


__all__ = [
    "get_api_credential_service",
    "get_distributed_ingestion_service",
    "get_embedding_provider",
    "get_embedding_space_registry",
    "get_fallback_llm_provider",
    "get_fusion",
    "get_indexing_service",
    "get_lexical_index",
    "get_metrics",
    "get_primary_llm_provider",
    "get_rag_service",
    "get_reconciliation_service",
    "get_tenant_chunk_authority",
    "get_reranker",
    "get_retrieval_service",
    "get_state_store",
    "get_uow_factory",
    "get_usage_store",
    "get_vector_store",
    "reset_dependencies",
    "start_usage_recorder",
]
