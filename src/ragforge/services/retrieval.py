import asyncio
import logging
from collections.abc import Sequence
from typing import Any

from ragforge.core.metrics import PipelineMetrics
from ragforge.domain.enums import SearchStrategy
from ragforge.domain.exceptions import (
    ConfigurationError,
    RetrievalConsistencyError,
    VectorStoreError,
)
from ragforge.domain.models import Chunk, Query, RetrievedChunk, TenantContext, TenantScope
from ragforge.ports.embedding_spaces import BaseEmbeddingSpaceRegistry
from ragforge.ports.embeddings import BaseEmbeddingProvider
from ragforge.ports.fusion import BaseScoreFusion
from ragforge.ports.lexical import BaseLexicalIndex
from ragforge.ports.retrieval_authority import BaseTenantChunkAuthority
from ragforge.ports.vector_store import BaseVectorStore
from ragforge.services.query_analysis import analyze_query

# Dense candidates over-fetched per requested result in tenant mode: the vector index may
# still hold staged or superseded generations that the authority will reject.
TENANT_DENSE_OVERFETCH = 4
TENANT_DENSE_MAX_CANDIDATES = 400
# Executions of one tenant query before giving up on a stable serving epoch.
TENANT_EPOCH_MAX_ATTEMPTS = 3

logger = logging.getLogger(__name__)


class RetrievalService:
    """Application retrieval service orchestrating dense, sparse, and hybrid search.

    Coordinates dense retrieval by translating raw text or domain Query objects into
    vector representations via an injected BaseEmbeddingProvider port and delegating
    k-NN search to an injected BaseVectorStore port. Optionally coordinates lexical search
    via an injected BaseLexicalIndex port, and multi-channel result combination via an
    injected BaseScoreFusion port.
    """

    def __init__(
        self,
        embedding_provider: BaseEmbeddingProvider,
        vector_store: BaseVectorStore,
        lexical_index: BaseLexicalIndex | None = None,
        fusion: BaseScoreFusion | None = None,
        default_search_strategy: SearchStrategy = SearchStrategy.DENSE,
        chunk_authority: BaseTenantChunkAuthority | None = None,
        space_registry: BaseEmbeddingSpaceRegistry | None = None,
        metrics: PipelineMetrics | None = None,
        adaptive_fusion: bool = False,
    ) -> None:
        """Initialize the service.

        ``adaptive_fusion`` weights the channels of hybrid search by the form of the question
        (:mod:`ragforge.services.query_analysis`).
        """
        self._adaptive_fusion = adaptive_fusion
        self._metrics = metrics
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store
        self._lexical_index = lexical_index
        self._fusion = fusion
        self._default_search_strategy = default_search_strategy
        self._chunk_authority = chunk_authority
        self._space_registry = space_registry

    @property
    def default_search_strategy(self) -> SearchStrategy:
        """Strategy of requests that do not name one."""
        return self._default_search_strategy

    async def retrieve(
        self,
        query: Query | str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
        search_strategy: SearchStrategy | None = None,
        *,
        tenant: TenantContext | None = None,
    ) -> list[RetrievedChunk]:
        """Execute retrieval for a query string or domain Query model.

        ``tenant`` given: every channel is confined to that tenant's collection and to
        PostgreSQL-authorized active generations. ``tenant`` omitted: the legacy
        single-tenant partition only (the vector store never returns tenant data then).

        Supports dense vector search, lexical BM25 search, or hybrid multi-channel
        search with score fusion.

        Args:
            query: Query string or domain Query object.
            top_k: Optional top_k override. If None, falls back to Query.top_k or default 10.
            filters: Optional metadata filters override.
            score_threshold: Optional minimum cosine similarity score threshold (dense only).
            search_strategy: Optional search strategy override (DENSE, SPARSE, HYBRID).

        Returns:
            List of RetrievedChunk models sorted by descending score with ranks.

        Raises:
            VectorStoreError: If top_k <= 0 or if both retrieval channels fail.
            ValueError: If a required port for the requested search strategy is missing.
        """
        if isinstance(query, str):
            raw_query = query
            effective_top_k = top_k if top_k is not None else 10
            effective_filters = filters
            effective_threshold = score_threshold
            effective_strategy = search_strategy or self._default_search_strategy
        else:
            raw_query = query.raw_query
            effective_top_k = top_k if top_k is not None else query.top_k
            effective_filters = filters if filters is not None else query.filters
            effective_threshold = (
                score_threshold if score_threshold is not None else query.score_threshold
            )
            if search_strategy is not None:
                effective_strategy = search_strategy
            elif "search_strategy" in query.model_fields_set:
                effective_strategy = query.search_strategy
            else:
                effective_strategy = self._default_search_strategy

        if effective_top_k <= 0:
            raise VectorStoreError(f"top_k must be a positive integer, got {effective_top_k}.")

        if not raw_query or not raw_query.strip():
            return []

        if tenant is not None:
            return await self._tenant_retrieve(
                tenant=tenant,
                raw_query=raw_query,
                top_k=effective_top_k,
                filters=effective_filters,
                score_threshold=effective_threshold,
                strategy=effective_strategy,
            )

        if effective_strategy == SearchStrategy.DENSE:
            return await self._dense_search(
                raw_query=raw_query,
                top_k=effective_top_k,
                filters=effective_filters,
                score_threshold=effective_threshold,
            )

        if effective_strategy == SearchStrategy.SPARSE:
            return await self._sparse_search(
                raw_query=raw_query,
                top_k=effective_top_k,
                filters=effective_filters,
            )

        if effective_strategy == SearchStrategy.HYBRID:
            return await self._hybrid_search(
                raw_query=raw_query,
                top_k=effective_top_k,
                filters=effective_filters,
                score_threshold=effective_threshold,
            )

        raise ValueError(f"Unsupported search strategy: {effective_strategy}")

    def _fusion_for(self, fusion: BaseScoreFusion, raw_query: str) -> BaseScoreFusion:
        if not self._adaptive_fusion:
            return fusion
        return fusion.weighted(*analyze_query(raw_query).channel_weights)

    async def _dense_search(
        self,
        raw_query: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        query_vector = await self._embedding_provider.embed_query(raw_query)
        retrieved_chunks = await self._vector_store.search(
            query_vector=query_vector,
            top_k=top_k,
            filters=filters,
        )

        if score_threshold is not None:
            retrieved_chunks = [c for c in retrieved_chunks if c.score >= score_threshold]

        results: list[RetrievedChunk] = []
        for rank, item in enumerate(retrieved_chunks, start=1):
            results.append(
                RetrievedChunk(
                    chunk=item.chunk,
                    score=item.score,
                    retrieval_type="dense",
                    rank=rank,
                    dense_score=item.dense_score if item.dense_score is not None else item.score,
                    lexical_score=None,
                )
            )
        return results

    async def _sparse_search(
        self,
        raw_query: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        if self._lexical_index is None:
            raise ValueError("Lexical index is required for SPARSE retrieval strategy.")

        retrieved_chunks = await self._lexical_index.search(
            query=raw_query,
            top_k=top_k,
            filters=filters,
        )

        results: list[RetrievedChunk] = []
        for rank, item in enumerate(retrieved_chunks, start=1):
            results.append(
                RetrievedChunk(
                    chunk=item.chunk,
                    score=item.score,
                    retrieval_type=item.retrieval_type or "lexical",
                    rank=rank,
                    dense_score=None,
                    lexical_score=(
                        item.lexical_score if item.lexical_score is not None else item.score
                    ),
                )
            )
        return results

    async def _hybrid_search(
        self,
        raw_query: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        if self._lexical_index is None:
            raise ValueError("Lexical index is required for HYBRID retrieval strategy.")
        if self._fusion is None:
            raise ValueError("Score fusion is required for HYBRID retrieval strategy.")

        dense_task = self._dense_search(
            raw_query=raw_query,
            top_k=top_k,
            filters=filters,
            score_threshold=score_threshold,
        )
        lexical_task = self._sparse_search(
            raw_query=raw_query,
            top_k=top_k,
            filters=filters,
        )

        dense_outcome, lexical_outcome = await asyncio.gather(
            dense_task,
            lexical_task,
            return_exceptions=True,
        )

        if isinstance(dense_outcome, BaseException):
            if isinstance(lexical_outcome, BaseException):
                logger.error(
                    "Hybrid retrieval: both channels failed. Dense error: %s; Lexical error: %s",
                    dense_outcome,
                    lexical_outcome,
                )
                raise VectorStoreError(
                    f"Both retrieval channels failed during hybrid retrieval: "
                    f"dense error: {dense_outcome}; lexical error: {lexical_outcome}"
                ) from dense_outcome

            logger.warning(
                "Dense retrieval failed during hybrid search; continuing with lexical: %s",
                dense_outcome,
            )
            return lexical_outcome

        if isinstance(lexical_outcome, BaseException):
            logger.warning(
                "Lexical retrieval failed during hybrid search; continuing with dense: %s",
                lexical_outcome,
            )
            return dense_outcome

        dense_results: list[RetrievedChunk] = dense_outcome
        lexical_results: list[RetrievedChunk] = lexical_outcome

        if not dense_results and not lexical_results:
            return []

        if not lexical_results:
            logger.debug("Lexical results empty in hybrid search; returning dense results.")
            return dense_results

        if not dense_results:
            logger.debug("Dense results empty in hybrid search; returning lexical results.")
            return lexical_results

        return self._fusion_for(self._fusion, raw_query).fuse(
            dense_results=dense_results,
            lexical_results=lexical_results,
            top_k=top_k,
        )

    # ------------------------------------------------------------------------------------
    # Tenant-scoped retrieval
    # ------------------------------------------------------------------------------------

    async def _tenant_retrieve(
        self,
        *,
        tenant: TenantContext,
        raw_query: str,
        top_k: int,
        filters: dict[str, Any] | None,
        score_threshold: float | None,
        strategy: SearchStrategy,
    ) -> list[RetrievedChunk]:
        if self._chunk_authority is None:
            # Fail closed: without the authority we cannot prove what is servable.
            raise ConfigurationError(
                "Tenant-scoped retrieval requires a configured chunk authority."
            )
        if filters:
            raise ValueError("Metadata filters are not supported for tenant-scoped retrieval.")

        # Serving-epoch validation. An activation or rollback can commit while the query
        # runs: dense and lexical halves (separate transactions) may then straddle the
        # switch, or results authorized just before it would be returned after it. Every
        # execution is therefore bracketed by two scope resolutions, and results are only
        # returned when the serving epoch (generation, embedding space, dimension) is the
        # same after execution as before it. Otherwise the query is re-run on the new
        # epoch; if no stable epoch is observed the request fails closed.
        scope = await self._chunk_authority.resolve_scope(tenant)
        for attempt in range(1, TENANT_EPOCH_MAX_ATTEMPTS + 1):
            results = await self._tenant_execute(scope, raw_query, top_k, score_threshold, strategy)
            current = await self._chunk_authority.resolve_scope(tenant)
            if self._same_serving_epoch(scope, current):
                return results
            logger.info(
                "Serving epoch changed during tenant retrieval (cg %d -> %d, epoch %d -> %d, "
                "attempt %d/%d); discarding results and retrying",
                scope.collection_generation,
                current.collection_generation,
                scope.serving_epoch,
                current.serving_epoch,
                attempt,
                TENANT_EPOCH_MAX_ATTEMPTS,
            )
            if self._metrics is not None:
                self._metrics.inc_retrieval_epoch_retries()
            scope = current
        if self._metrics is not None:
            self._metrics.inc_retrieval_consistency_failures()
        raise RetrievalConsistencyError(
            "The collection's serving generation changed during every retrieval attempt."
        )

    @staticmethod
    def _same_serving_epoch(before: TenantScope, after: TenantScope) -> bool:
        def space_id(scope: TenantScope) -> Any:
            return scope.embedding_space.id if scope.embedding_space is not None else None

        return (
            before.tenant_id == after.tenant_id
            and before.collection_id == after.collection_id
            and before.collection_generation == after.collection_generation
            # The epoch catches A -> B -> A switches the generation number cannot.
            and before.serving_epoch == after.serving_epoch
            and before.vector_dimension == after.vector_dimension
            and space_id(before) == space_id(after)
        )

    async def _scope_components(
        self, scope: TenantScope
    ) -> tuple[BaseEmbeddingProvider, BaseVectorStore]:
        """Query provider and index of the scope's embedding space (fail closed)."""
        if scope.embedding_space is None:
            provider, store = self._embedding_provider, self._vector_store
        else:
            if self._space_registry is None:
                raise ConfigurationError(
                    "Collection is served from an embedding space but no embedding-space "
                    "registry is configured."
                )
            runtime = await self._space_registry.runtime(scope.embedding_space)
            provider, store = runtime.provider, runtime.store
        provider_dim = getattr(provider, "dimension", None)
        if isinstance(provider_dim, int) and provider_dim != scope.vector_dimension:
            raise ConfigurationError(
                "Collection vector dimension does not match the query embedding provider."
            )
        return provider, store

    async def _tenant_execute(
        self,
        scope: TenantScope,
        raw_query: str,
        top_k: int,
        score_threshold: float | None,
        strategy: SearchStrategy,
    ) -> list[RetrievedChunk]:
        assert self._chunk_authority is not None
        # Resolved for every strategy: a misconfigured space fails closed even for lexical.
        provider, store = await self._scope_components(scope)
        if strategy == SearchStrategy.DENSE:
            return await self._tenant_dense(
                scope, provider, store, raw_query, top_k, score_threshold
            )
        if strategy == SearchStrategy.SPARSE:
            return self._rerank_positions(
                await self._chunk_authority.lexical_search(scope, raw_query, top_k), "lexical"
            )
        if strategy == SearchStrategy.HYBRID:
            if self._fusion is None:
                raise ValueError("Score fusion is required for HYBRID retrieval strategy.")
            dense, lexical = await asyncio.gather(
                self._tenant_dense(scope, provider, store, raw_query, top_k, score_threshold),
                self._chunk_authority.lexical_search(scope, raw_query, top_k),
            )
            authorized_ids = {c.chunk.id for c in dense} | {c.chunk.id for c in lexical}
            if not dense or not lexical:
                return dense or self._rerank_positions(lexical, "lexical")
            fused = self._fusion_for(self._fusion, raw_query).fuse(
                dense_results=dense, lexical_results=lexical, top_k=top_k
            )
            # Fusion may only reorder/merge authorized inputs; enforce it rather than trust it.
            return [c for c in fused if c.chunk.id in authorized_ids]
        raise ValueError(f"Unsupported search strategy: {strategy}")

    async def _tenant_dense(
        self,
        scope: TenantScope,
        provider: BaseEmbeddingProvider,
        store: BaseVectorStore,
        raw_query: str,
        top_k: int,
        score_threshold: float | None,
    ) -> list[RetrievedChunk]:
        assert self._chunk_authority is not None
        query_vector = await provider.embed_query(raw_query)
        if len(query_vector) != scope.vector_dimension:
            # Never let a vector of another geometry reach the index.
            raise ConfigurationError(
                "Query embedding dimension does not match the collection's embedding space."
            )
        candidates = await store.search(
            query_vector=query_vector,
            top_k=min(top_k * TENANT_DENSE_OVERFETCH, TENANT_DENSE_MAX_CANDIDATES),
            scope=scope,
        )
        if score_threshold is not None:
            candidates = [c for c in candidates if c.score >= score_threshold]
        authorized = await self._chunk_authority.authorize_candidates(scope, candidates)
        results = [
            c.model_copy(update={"dense_score": c.score, "lexical_score": None})
            for c in authorized[:top_k]
        ]
        return self._rerank_positions(results, "dense")

    @staticmethod
    def _rerank_positions(items: list[RetrievedChunk], retrieval_type: str) -> list[RetrievedChunk]:
        return [
            item.model_copy(update={"rank": rank, "retrieval_type": retrieval_type})
            for rank, item in enumerate(items, start=1)
        ]

    async def index_chunks(self, chunks: Sequence[Chunk]) -> None:
        """Embed a collection of chunks and upsert them into the vector store and lexical index."""
        if not chunks:
            return
        texts = [chunk.content for chunk in chunks]
        vectors = await self._embedding_provider.embed_texts(texts)
        for chunk, vector in zip(chunks, vectors, strict=True):
            chunk.dense_vector = vector
        await self._vector_store.upsert(chunks)
        if self._lexical_index is not None:
            await self._lexical_index.index_chunks(chunks)
