from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from uuid import UUID

    from ragforge.domain.models import LLMUsage


class RAGForgeError(Exception):
    """Base exception for all domain-specific errors in RAGForge."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class DocumentNotFoundError(RAGForgeError):
    """Raised when a requested document cannot be located."""


class IngestionError(RAGForgeError):
    """Raised when document ingestion or parsing fails."""


class UnsupportedFileTypeError(IngestionError):
    """Raised when a document source has an unsupported MIME type or file extension."""


class EmptyDocumentError(IngestionError):
    """Raised when an ingested document contains no readable content."""


class DocumentExtractionError(IngestionError):
    """A file could not be turned into text.

    ``kind`` is a fixed code for clients and metrics: ``unsupported``, ``invalid``,
    ``encrypted``, ``empty``, ``crashed``, ``ocr_unavailable``, ``too_large``, ``memory``,
    ``timeout``, ``cancelled``, or one of :class:`ExtractionBusyError`. The message never
    quotes the document and may be shown to its owner.
    """

    def __init__(self, message: str, kind: str = "invalid") -> None:
        super().__init__(message)
        self.kind = kind


class DocumentTooLargeError(DocumentExtractionError):
    """A file exceeds a size, page, text or memory limit."""


class ExtractionTimeoutError(DocumentExtractionError):
    """Parsing a file took longer than allowed."""

    def __init__(self, message: str) -> None:
        super().__init__(message, kind="timeout")


class ExtractionBusyError(DocumentExtractionError):
    """There is no capacity for the file now; the request can be repeated.

    ``busy``: too many files wait. ``tenant_busy``: the tenant has too many of its own.
    ``queue_timeout``: no slot became free in time. ``unavailable``: this process has no
    capacity at all (too little memory, or it is shutting down).
    """

    def __init__(self, message: str, kind: str = "busy") -> None:
        super().__init__(message, kind=kind)


class ExtractionCancelledError(DocumentExtractionError):
    """Whoever asked for the extraction went away."""

    def __init__(self) -> None:
        super().__init__("The request was cancelled.", kind="cancelled")


class ChunkingError(RAGForgeError):
    """Raised when chunking fails or invalid chunker parameters are supplied."""


class VectorStoreError(RAGForgeError):
    """Raised when a vector store operation fails."""


class VectorDimensionMismatchError(VectorStoreError):
    """Raised when a vector dimension does not match the expected store dimension."""


class VectorDistanceMismatchError(VectorStoreError):
    """Raised when an existing vector index uses a different distance metric."""


class VectorStoreConnectionError(VectorStoreError):
    """Raised when connecting to the vector store fails or times out."""


class EmbeddingError(RAGForgeError):
    """Raised when embedding generation fails."""


class EmbeddingModelNotFoundError(EmbeddingError):
    """Raised when the specified embedding model cannot be found or loaded."""


class LLMError(RAGForgeError):
    """Base exception for all LLM provider and generation errors."""

    def __init__(
        self,
        message: str,
        provider: str | None = None,
        is_fallback_eligible: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.is_fallback_eligible = is_fallback_eligible
        # Tokens the provider charges although the call gave no answer.
        self.usage: LLMUsage | None = None


class LLMConfigurationError(LLMError):
    """Raised when an LLM provider is improperly configured (e.g. missing API key)."""

    def __init__(self, message: str, provider: str | None = None) -> None:
        super().__init__(message, provider=provider, is_fallback_eligible=False)


class LLMAuthenticationError(LLMError):
    """Raised when provider authentication fails (e.g. invalid API key)."""

    def __init__(self, message: str, provider: str | None = None) -> None:
        super().__init__(message, provider=provider, is_fallback_eligible=False)


class LLMInvalidRequestError(LLMError):
    """Raised when request payload or parameters are invalid."""

    def __init__(self, message: str, provider: str | None = None) -> None:
        super().__init__(message, provider=provider, is_fallback_eligible=False)


class LLMBudgetExceededError(LLMError):
    """The call could pass a daily spending limit; it was not made."""

    def __init__(self, scope: Literal["deployment", "tenant"], retry_after: float) -> None:
        super().__init__(f"The daily LLM budget of the {scope} is used up.")
        self.scope = scope
        self.retry_after = retry_after


class LLMTransientError(LLMError):
    """Base exception for transient/recoverable errors eligible for fallback."""

    def __init__(self, message: str, provider: str | None = None) -> None:
        super().__init__(message, provider=provider, is_fallback_eligible=True)


class LLMRateLimitError(LLMTransientError):
    """Raised when an LLM provider rate limit is exceeded."""


class LLMTimeoutError(LLMTransientError):
    """Raised when an LLM generation request times out."""


class LLMConnectionError(LLMTransientError):
    """Raised when network connection to an LLM provider fails."""


class LLMProviderUnavailableError(LLMTransientError):
    """Raised when an LLM provider service is overloaded or unavailable (5xx)."""


class AllLLMProvidersFailedError(LLMError):
    """Raised when both primary and fallback LLM providers fail."""

    def __init__(
        self,
        message: str | None = None,
        primary_provider: str | None = None,
        fallback_provider: str | None = None,
        primary_error: Exception | None = None,
        fallback_error: Exception | None = None,
    ) -> None:
        if not message:
            p_name = primary_provider or "primary"
            f_name = fallback_provider or "fallback"
            message = (
                f"All configured LLM providers failed: primary ({p_name}) failed with "
                f"[{primary_error}], fallback ({f_name}) failed with [{fallback_error}]."
            )
        super().__init__(message, provider=primary_provider, is_fallback_eligible=False)
        self.primary_provider = primary_provider
        self.fallback_provider = fallback_provider
        self.primary_error = primary_error
        self.fallback_error = fallback_error


class RAGGenerationError(RAGForgeError):
    """Raised when RAG generation pipeline encounters an error."""


class RerankingError(RAGForgeError):
    """Raised when retrieval reranking fails."""


class EvaluationError(RAGForgeError):
    """Base exception for evaluation-related errors."""


class DatasetValidationError(EvaluationError):
    """Raised when an evaluation dataset fails validation or parsing."""


class TenantScopeError(RAGForgeError):
    """Raised when a tenant retrieval scope cannot be established.

    Covers a collection that does not exist *for the authenticated tenant* (including one
    owned by another tenant). Messages surfaced to clients must stay generic so that the
    existence of other tenants' collections is never revealed.
    """


class RetrievalConsistencyError(RAGForgeError):
    """Raised when retrieval cannot prove its results come from the serving generation.

    The collection's serving generation (or embedding space) kept changing while the
    request executed, e.g. repeated activations/rollbacks. Failing closed is preferred to
    returning results of an obsolete generation; the request can simply be retried.
    """


class TenantQuotaExceededError(RAGForgeError):
    """A tenant reached a stored-resource quota (documents, collections)."""


class TenantBacklogExceededError(RAGForgeError):
    """A tenant has too much unindexed work queued; retry once the backlog drains."""


class ApiCredentialError(RAGForgeError):
    """Base class for API credential management and authentication failures."""


class ApiKeyAuthenticationError(ApiCredentialError):
    """The presented API key is malformed, unknown, wrong, revoked or expired.

    ``reason`` is a fixed machine code for logs/metrics/audit; it is never shown to
    clients, which always receive the same generic rejection.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(f"API key rejected ({reason}).")
        self.reason = reason


class ApiKeyAuthorizationError(ApiCredentialError):
    """A valid API key lacks the scope or tenant required by the request."""

    def __init__(self, reason: str, tenant_id: UUID | None = None) -> None:
        super().__init__(f"API key not authorized ({reason}).")
        self.reason = reason
        self.tenant_id = tenant_id  # whose key it is: the refusals are limited per tenant


class ApiCredentialNotFoundError(ApiCredentialError):
    """No credential with this key id exists for the given tenant."""


class ApiCredentialConflictError(ApiCredentialError):
    """A uniqueness rule was hit (key id collision or a concurrent rotation)."""


class ApiCredentialStateError(ApiCredentialError):
    """The requested lifecycle transition is not allowed in the credential's state."""


class EmbeddingSpaceError(RAGForgeError):
    """Base class for embedding-space registry and compatibility failures."""


class EmbeddingSpaceNotFoundError(EmbeddingSpaceError):
    """No embedding space with the given id or name exists."""


class EmbeddingSpaceConflictError(EmbeddingSpaceError):
    """An embedding space with the same name or index already exists."""


class EmbeddingSpaceCompatibilityError(EmbeddingSpaceError):
    """Vectors, provider or index do not match the embedding space they are used with."""


class EmbeddingSpaceStateError(EmbeddingSpaceError):
    """The embedding space cannot be used or retired in its current state."""


class EmbeddingMigrationError(RAGForgeError):
    """Base class for embedding-space migration failures."""


class EmbeddingMigrationNotFoundError(EmbeddingMigrationError):
    """No migration with the given id exists."""


class EmbeddingMigrationConflictError(EmbeddingMigrationError):
    """Another migration is already open for the collection."""


class EmbeddingMigrationStateError(EmbeddingMigrationError):
    """The requested lifecycle transition is not allowed in the migration's state."""


class EmbeddingMigrationNotReadyError(EmbeddingMigrationError):
    """The generation to be served is not completely indexed yet."""


class ConfigurationError(RAGForgeError, ValueError):
    """Raised when application/provider configuration is invalid or unsupported."""


class PersistenceError(RAGForgeError):
    """Base exception for local persistence and state-storage errors."""


class EventTransportUnavailableError(PersistenceError):
    """The event transport (broker) cannot accept or deliver events right now.

    The event itself is fine: callers must keep it (PostgreSQL stays authoritative), not
    spend its retry budget and not dead-letter it, and retry after backing off (M1.8).
    """


class CorruptPersistenceError(PersistenceError, ValueError):
    """Raised when persisted index or state data is corrupt or has unsupported schema."""
