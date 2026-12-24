"""Abstract interfaces (ports) defining system component contracts."""

from ragforge.ports.chunkers import BaseChunker
from ragforge.ports.credentials import BaseApiCredentialRepository
from ragforge.ports.embedding_spaces import (
    BaseEmbeddingMigrationRepository,
    BaseEmbeddingSpaceRegistry,
    BaseEmbeddingSpaceRepository,
    EmbeddingSpaceRuntime,
)
from ragforge.ports.embeddings import BaseEmbeddingProvider
from ragforge.ports.fusion import BaseScoreFusion
from ragforge.ports.lexical import BaseLexicalIndex
from ragforge.ports.llm import BaseLLMProvider
from ragforge.ports.loaders import BaseDocumentLoader
from ragforge.ports.messaging import BaseEventConsumer, BaseEventPublisher, ConsumedEvent
from ragforge.ports.persistence import (
    BaseChunkRepository,
    BaseDocumentRepository,
    BaseDocumentVersionRepository,
    BaseIndexingJobRepository,
    BaseOutboxRepository,
    BaseUnitOfWork,
)
from ragforge.ports.reranker import BaseReranker
from ragforge.ports.retrieval_authority import BaseTenantChunkAuthority
from ragforge.ports.state import BaseIndexStateStore
from ragforge.ports.vector_store import BaseVectorStore

__all__ = [
    "BaseApiCredentialRepository",
    "BaseChunkRepository",
    "BaseChunker",
    "BaseDocumentLoader",
    "BaseDocumentRepository",
    "BaseDocumentVersionRepository",
    "BaseEmbeddingMigrationRepository",
    "BaseEmbeddingProvider",
    "BaseEmbeddingSpaceRegistry",
    "BaseEmbeddingSpaceRepository",
    "BaseEventConsumer",
    "BaseEventPublisher",
    "BaseIndexStateStore",
    "BaseIndexingJobRepository",
    "BaseLLMProvider",
    "BaseLexicalIndex",
    "BaseOutboxRepository",
    "BaseReranker",
    "BaseScoreFusion",
    "BaseTenantChunkAuthority",
    "BaseUnitOfWork",
    "BaseVectorStore",
    "ConsumedEvent",
    "EmbeddingSpaceRuntime",
]
