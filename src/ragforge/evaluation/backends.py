"""Where an experiment retrieves from.

``memory_backend`` indexes the evaluation corpus in this process: no service, no network
with the deterministic embeddings, nothing left behind. ``collection_backend`` reads an
existing tenant collection through the production adapters, including authorization by
PostgreSQL and serving-epoch validation. Neither writes to an index or a database.
"""

import hashlib
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import AsyncQdrantClient

from ragforge.adapters.chunkers import StructureChunker
from ragforge.adapters.embedding_space_registry import QdrantEmbeddingSpaceRegistry
from ragforge.adapters.embeddings.factory import (
    EmbeddingProviderOptions,
    configured_embedding_space_spec,
)
from ragforge.adapters.fusion import build_fusion
from ragforge.adapters.lexical import BM25LexicalIndex
from ragforge.adapters.postgres import (
    PostgresUnitOfWork,
    create_postgres_engine,
    create_session_factory,
)
from ragforge.adapters.postgres.retrieval import PostgresTenantChunkAuthority
from ragforge.adapters.rerankers import DeterministicReranker
from ragforge.adapters.vector_stores.in_memory import InMemoryVectorStore
from ragforge.adapters.vector_stores.qdrant import CONNECTION_LIMITS, QdrantVectorStore
from ragforge.core.config import Settings, unwrap_secret
from ragforge.domain.enums import MimeType
from ragforge.domain.exceptions import ConfigurationError, EvaluationError
from ragforge.domain.models import Document, EmbeddingSpaceSpec, TenantContext
from ragforge.evaluation.catalog import CorpusDocument, EvaluationSet
from ragforge.evaluation.experiment import RetrievalStrategy
from ragforge.evaluation.multi_query import MultiQuerySelector
from ragforge.ports.chunkers import BaseChunker
from ragforge.ports.embeddings import BaseEmbeddingProvider
from ragforge.ports.fusion import BaseScoreFusion
from ragforge.ports.reranker import BaseReranker
from ragforge.services.context import ContextSelector
from ragforge.services.retrieval import RetrievalService


@dataclass
class EvaluationBackend:
    """An index plus the factory of the components of a strategy."""

    description: dict[str, Any]
    retrieval_for: Callable[[RetrievalStrategy], RetrievalService]
    settings: Settings
    tenant: TenantContext | None = None
    _rerankers: dict[tuple[Any, ...], BaseReranker] = field(default_factory=dict)

    def selector_for(self, strategy: RetrievalStrategy) -> ContextSelector | MultiQuerySelector:
        """The selector production would build from the settings of ``strategy``."""
        selector = ContextSelector(
            self.retrieval_for(strategy),
            self._reranker(strategy),
            rerank_candidate_k=strategy.rerank_candidate_k,
            hybrid_candidate_k=strategy.hybrid_candidate_k,
            # Unlimited: a slow computer should show as latency, not as other results.
            rerank_timeout_seconds=None,
            drop_near_duplicates=strategy.drop_near_duplicates,
        )
        return MultiQuerySelector(selector) if strategy.query_expansion != "none" else selector

    def _reranker(self, strategy: RetrievalStrategy) -> BaseReranker | None:
        if strategy.reranker == "none":
            return None
        key = (strategy.reranker, strategy.reranker_model, strategy.reranker_weight)
        if key not in self._rerankers:
            if strategy.reranker == "deterministic":
                self._rerankers[key] = DeterministicReranker()
            else:
                from ragforge.adapters.rerankers.cross_encoder import CrossEncoderReranker

                self._rerankers[key] = CrossEncoderReranker(
                    strategy.reranker_model or self.settings.reranker_model,
                    cache_dir=self.settings.embedding_cache_dir,
                    threads=self.settings.embedding_threads,
                    weight=strategy.reranker_weight,
                )
        return self._rerankers[key]

    def close(self) -> None:
        for reranker in self._rerankers.values():
            close = getattr(reranker, "close", None)
            if close is not None:
                close()


def _space(spec: EmbeddingSpaceSpec) -> dict[str, Any]:
    return {
        "provider": spec.provider,
        "model": spec.model,
        "dimension": spec.dimension,
        "fingerprint": spec.fingerprint,
    }


def _fusion(strategy: RetrievalStrategy) -> BaseScoreFusion:
    return build_fusion(
        strategy.fusion,
        rrf_k=strategy.rrf_k,
        dense_weight=strategy.rrf_dense_weight,
        lexical_weight=strategy.rrf_lexical_weight,
    )


def _document(source: CorpusDocument) -> Document:
    return Document(
        id=uuid5(NAMESPACE_URL, f"ragforge-evaluation:{source.path}"),
        title=source.title,
        source_type=MimeType.TXT,
        content_hash=hashlib.sha256(source.content.encode("utf-8")).hexdigest(),
        raw_content=source.content,
        file_path=source.path,
        layout=source.layout,
    )


@asynccontextmanager
async def memory_backend(
    documents: Iterable[CorpusDocument],
    provider: BaseEmbeddingProvider,
    settings: Settings,
    chunker: BaseChunker | None = None,
) -> AsyncIterator[EvaluationBackend]:
    """Index ``documents`` in memory: exact vector search and BM25.

    The lexical channel is not PostgreSQL's, so ``lexical_ranking`` has no effect here.

    Args:
        documents: The corpus.
        provider: Embedding provider.
        settings: Settings of the reranker and the chunker.
        chunker: Default: what ingestion uses, which is by structure for documents with a
            layout and by characters for the others.
    """
    chunker = chunker or StructureChunker(
        settings.structure_chunk_chars, settings.structure_chunk_overlap
    )
    store = InMemoryVectorStore(dimension=provider.dimension)
    lexical = BM25LexicalIndex(index_file=None)
    count = 0
    for source in documents:
        chunks = []
        for chunk in chunker.chunk(_document(source)):
            extra = {
                **chunk.metadata.extra,
                "file_path": source.path,
                "document_title": source.title,
            }
            metadata = chunk.metadata.model_copy(update={"extra": extra})
            chunks.append(chunk.model_copy(update={"metadata": metadata}))
        vectors = await provider.embed_texts([c.content for c in chunks])
        embedded = [
            c.model_copy(update={"dense_vector": v}) for c, v in zip(chunks, vectors, strict=True)
        ]
        await store.upsert(embedded)
        await lexical.index_chunks(embedded)
        count += len(chunks)

    def retrieval_for(strategy: RetrievalStrategy) -> RetrievalService:
        return RetrievalService(
            provider,
            store,
            lexical_index=lexical,
            fusion=_fusion(strategy),
            default_search_strategy=strategy.search,
            adaptive_fusion=strategy.adaptive_fusion,
        )

    model = getattr(provider, "model_name", "")
    spec = configured_embedding_space_spec(
        "fastembed" if model else "deterministic", model, provider.dimension
    )
    backend = EvaluationBackend(
        description={
            "type": "memory",
            "vector_index": "exact, in memory",
            "lexical_index": "BM25, in memory",
            "chunking": type(chunker).__name__,
            "chunks": count,
            "embedding_space": _space(spec),
        },
        retrieval_for=retrieval_for,
        settings=settings,
    )
    try:
        yield backend
    finally:
        backend.close()


@asynccontextmanager
async def collection_backend(
    evaluation_set: EvaluationSet,
    tenant: TenantContext,
    provider: BaseEmbeddingProvider,
    settings: Settings,
) -> AsyncIterator[EvaluationBackend]:
    """Read the tenant collection that ``evaluation_set``'s corpus was ingested into.

    Raises:
        TenantScopeError: the collection does not exist for this tenant.
        EvaluationError: judged documents are missing, so that scores would be too low.
    """
    if settings.database_url is None:
        raise ConfigurationError("RAGFORGE_DATABASE_URL is required to evaluate a collection.")
    engine = create_postgres_engine(settings)
    sessions = create_session_factory(engine)

    def uow() -> PostgresUnitOfWork:
        return PostgresUnitOfWork(sessions)

    client = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=unwrap_secret(settings.qdrant_api_key),
        check_compatibility=False,
        limits=CONNECTION_LIMITS,
        timeout=settings.qdrant_timeout_seconds,
    )
    backend: EvaluationBackend | None = None
    try:
        authority = PostgresTenantChunkAuthority(uow)
        scope = await authority.resolve_scope(tenant)
        judged = {
            path
            for case in evaluation_set.dataset.cases
            for path, grade in case.judgments.items()
            if grade > 0
        }
        missing = judged - await authority.servable_documents(scope, judged)
        if missing:
            raise EvaluationError(
                f"{len(missing)} of {len(judged)} judged documents are not served by the "
                f"collection, for example {min(missing)!r}. Ingest the corpus of the dataset "
                "with its paths first."
            )
        registry = QdrantEmbeddingSpaceRegistry(
            client,
            provider_options=EmbeddingProviderOptions(
                cache_dir=settings.embedding_cache_dir, threads=settings.embedding_threads
            ),
            owns_client=False,
        )
        store = QdrantVectorStore(
            client=client,
            collection_name=settings.qdrant_collection,
            dimension=provider.dimension,
        )

        def retrieval_for(strategy: RetrievalStrategy) -> RetrievalService:
            return RetrievalService(
                provider,
                store,
                fusion=_fusion(strategy),
                default_search_strategy=strategy.search,
                chunk_authority=PostgresTenantChunkAuthority(
                    uow,
                    lexical_ranking=strategy.lexical_ranking,
                    rank_normalization=settings.lexical_rank_normalization,
                    rerank_candidates=settings.lexical_rerank_candidates,
                ),
                space_registry=registry,
                adaptive_fusion=strategy.adaptive_fusion,
            )

        spec = (
            scope.embedding_space.spec
            if scope.embedding_space is not None
            else configured_embedding_space_spec(
                settings.embedding_provider, settings.embedding_model, provider.dimension
            )
        )
        backend = EvaluationBackend(
            description={
                "type": "collection",
                "vector_index": "Qdrant",
                "lexical_index": "PostgreSQL full-text search",
                "collection_generation": scope.collection_generation,
                "serving_epoch": scope.serving_epoch,
                "embedding_space": _space(spec),
            },
            retrieval_for=retrieval_for,
            settings=settings,
            tenant=tenant,
        )
        yield backend
    finally:
        if backend is not None:
            backend.close()
        await client.close()
        await engine.dispose()
