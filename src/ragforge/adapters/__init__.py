"""Concrete infrastructure and data-source adapters implementing domain ports."""

from ragforge.adapters.chunkers import (
    DeterministicChunker,
    approximate_token_count,
)
from ragforge.adapters.embeddings import (
    DeterministicEmbeddingProvider,
    FastEmbedProvider,
)
from ragforge.adapters.fusion import ReciprocalRankFusion
from ragforge.adapters.lexical import BM25LexicalIndex
from ragforge.adapters.llm import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_OPENAI_MODEL,
    GroqLLMProvider,
    OpenAILLMProvider,
)
from ragforge.adapters.loaders import (
    DOCUMENT_IDENTITY_VERSION,
    BaseFileLoader,
    MarkdownDocumentLoader,
    TextDocumentLoader,
    canonicalize_source_path,
    generate_document_id,
    generate_document_id_for_source,
)
from ragforge.adapters.rerankers import DeterministicReranker
from ragforge.adapters.state import (
    InMemoryIndexStateStore,
    JsonFileIndexStateStore,
)
from ragforge.adapters.vector_stores import (
    InMemoryVectorStore,
    QdrantVectorStore,
)

__all__ = [
    "BM25LexicalIndex",
    "BaseFileLoader",
    "DEFAULT_GROQ_MODEL",
    "DEFAULT_OPENAI_MODEL",
    "DOCUMENT_IDENTITY_VERSION",
    "DeterministicChunker",
    "DeterministicEmbeddingProvider",
    "DeterministicReranker",
    "FastEmbedProvider",
    "GroqLLMProvider",
    "InMemoryIndexStateStore",
    "InMemoryVectorStore",
    "JsonFileIndexStateStore",
    "MarkdownDocumentLoader",
    "OpenAILLMProvider",
    "QdrantVectorStore",
    "ReciprocalRankFusion",
    "TextDocumentLoader",
    "approximate_token_count",
    "canonicalize_source_path",
    "generate_document_id",
    "generate_document_id_for_source",
]
