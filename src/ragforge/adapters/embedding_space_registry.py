"""Qdrant-backed runtime registry: one verified provider + index per embedding space."""

import asyncio
import logging
from collections.abc import Callable

from qdrant_client import AsyncQdrantClient

from ragforge.adapters.embeddings.factory import (
    EmbeddingProviderOptions,
    build_embedding_provider,
)
from ragforge.adapters.vector_stores.qdrant import QdrantVectorStore
from ragforge.domain.enums import EmbeddingSpaceStatus
from ragforge.domain.exceptions import (
    EmbeddingSpaceCompatibilityError,
    EmbeddingSpaceStateError,
    VectorDimensionMismatchError,
    VectorDistanceMismatchError,
)
from ragforge.domain.models import EmbeddingSpaceRecord, EmbeddingSpaceSpec
from ragforge.ports.embedding_spaces import BaseEmbeddingSpaceRegistry, EmbeddingSpaceRuntime
from ragforge.ports.embeddings import BaseEmbeddingProvider

logger = logging.getLogger(__name__)

ProviderFactory = Callable[[EmbeddingSpaceSpec], BaseEmbeddingProvider]


class QdrantEmbeddingSpaceRegistry(BaseEmbeddingSpaceRegistry):
    """Resolves a registered space to its provider and its own Qdrant collection.

    Each space owns a separate Qdrant collection created with the space's dimension and
    distance; an existing collection with a different geometry is refused, so vectors of
    incompatible spaces can never share an index. Providers are cached per fingerprint
    (model loading is expensive) and stores per space.
    """

    def __init__(
        self,
        client: AsyncQdrantClient,
        *,
        provider_factory: ProviderFactory | None = None,
        provider_options: EmbeddingProviderOptions | None = None,
        owns_client: bool = False,
    ) -> None:
        self._client = client
        options = provider_options or EmbeddingProviderOptions()
        self._provider_factory: ProviderFactory = provider_factory or (
            lambda spec: build_embedding_provider(spec, options)
        )
        self._owns_client = owns_client
        self._providers: dict[str, BaseEmbeddingProvider] = {}
        self._runtimes: dict[str, EmbeddingSpaceRuntime] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _validate(space: EmbeddingSpaceRecord) -> None:
        if space.status != EmbeddingSpaceStatus.ACTIVE:
            raise EmbeddingSpaceStateError(f"Embedding space '{space.name}' is retired.")
        if not space.fingerprint_matches_spec:
            raise EmbeddingSpaceCompatibilityError(
                f"Embedding space '{space.name}' has a fingerprint that does not match its "
                "provider/model/dimension/distance; refusing to use it."
            )

    async def runtime(self, space: EmbeddingSpaceRecord) -> EmbeddingSpaceRuntime:
        self._validate(space)
        cache_key = f"{space.id}:{space.fingerprint}:{space.qdrant_collection}"
        cached = self._runtimes.get(cache_key)
        if cached is not None:
            return cached
        async with self._lock:
            cached = self._runtimes.get(cache_key)
            if cached is not None:
                return cached
            provider = self._providers.get(space.fingerprint)
            if provider is None:
                # Model construction may load weights from disk: keep the loop responsive.
                provider = await asyncio.to_thread(self._provider_factory, space.spec)
                self._providers[space.fingerprint] = provider
            if provider.dimension != space.dimension:
                raise EmbeddingSpaceCompatibilityError(
                    f"Provider for embedding space '{space.name}' produces "
                    f"{provider.dimension}-dimensional vectors; the space declares "
                    f"{space.dimension}."
                )
            store = QdrantVectorStore(
                client=self._client,
                collection_name=space.qdrant_collection,
                dimension=space.dimension,
                distance=space.spec.distance,
            )
            try:
                await store.init_collection()
            except (VectorDimensionMismatchError, VectorDistanceMismatchError) as exc:
                raise EmbeddingSpaceCompatibilityError(
                    f"Qdrant collection for embedding space '{space.name}' is incompatible: {exc}"
                ) from exc
            runtime = EmbeddingSpaceRuntime(space=space, provider=provider, store=store)
            self._runtimes[cache_key] = runtime
            return runtime

    async def drop_index(self, space: EmbeddingSpaceRecord) -> bool:
        async with self._lock:
            for key in [k for k in self._runtimes if k.startswith(f"{space.id}:")]:
                del self._runtimes[key]
            store = QdrantVectorStore(
                client=self._client,
                collection_name=space.qdrant_collection,
                dimension=space.dimension,
                distance=space.spec.distance,
            )
            return await store.drop_collection()

    async def close(self) -> None:
        self._runtimes.clear()
        if self._owns_client:
            await self._client.close()
