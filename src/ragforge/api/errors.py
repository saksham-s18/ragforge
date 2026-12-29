"""Canonical domain-to-HTTP exception mapping for the FastAPI delivery layer."""

import logging
import math

from fastapi import status

from ragforge.adapters.postgres.exceptions import (
    PostgresConcurrencyError,
    PostgresConnectionError,
)
from ragforge.domain.exceptions import (
    AllLLMProvidersFailedError,
    ConfigurationError,
    DocumentExtractionError,
    DocumentNotFoundError,
    EmbeddingError,
    EmbeddingModelNotFoundError,
    LLMAuthenticationError,
    LLMBudgetExceededError,
    LLMConfigurationError,
    LLMError,
    LLMInvalidRequestError,
    LLMRateLimitError,
    LLMTransientError,
    PersistenceError,
    RAGForgeError,
    RAGGenerationError,
    RerankingError,
    RetrievalConsistencyError,
    TenantBacklogExceededError,
    TenantQuotaExceededError,
    TenantScopeError,
    VectorDimensionMismatchError,
    VectorStoreConnectionError,
    VectorStoreError,
)

logger = logging.getLogger(__name__)

CLIENT_CLOSED_REQUEST = 499

_EXCEPTION_MAPPINGS: list[tuple[type[RAGForgeError], int, str]] = [
    (
        # Deliberately generic: never reveal whether the collection exists for another tenant.
        TenantScopeError,
        status.HTTP_404_NOT_FOUND,
        "Collection not found.",
    ),
    (
        TenantBacklogExceededError,
        status.HTTP_429_TOO_MANY_REQUESTS,
        "Too many documents are waiting to be indexed; retry later.",
    ),
    (
        TenantQuotaExceededError,
        status.HTTP_403_FORBIDDEN,
        "Tenant storage quota reached.",
    ),
    (
        # Serving generation switched repeatedly mid-request: transient, safe to retry.
        RetrievalConsistencyError,
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "Collection is switching index generations; retry the request.",
    ),
    (
        DocumentNotFoundError,
        status.HTTP_404_NOT_FOUND,
        "Requested document could not be found.",
    ),
    (
        VectorDimensionMismatchError,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "Vector store dimension configuration mismatch.",
    ),
    (
        VectorStoreConnectionError,
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "Vector store is currently unavailable.",
    ),
    (
        VectorStoreError,
        status.HTTP_502_BAD_GATEWAY,
        "Vector store operation failed.",
    ),
    (
        EmbeddingModelNotFoundError,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "Configured embedding model could not be loaded.",
    ),
    (
        EmbeddingError,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "Embedding generation failed.",
    ),
    (
        RerankingError,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "Retrieval reranking failed.",
    ),
    (
        LLMConfigurationError,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "LLM provider configuration error.",
    ),
    (
        LLMAuthenticationError,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "Authentication failed with configured LLM provider.",
    ),
    (
        AllLLMProvidersFailedError,
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "All configured LLM providers are currently unavailable.",
    ),
    (
        LLMRateLimitError,
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "LLM provider is currently unavailable or rate-limited.",
    ),
    (
        LLMTransientError,
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "LLM provider is currently unavailable or rate-limited.",
    ),
    (
        LLMInvalidRequestError,
        status.HTTP_422_UNPROCESSABLE_CONTENT,
        "Generation request was rejected by the LLM provider.",
    ),
    (
        LLMError,
        status.HTTP_502_BAD_GATEWAY,
        "Failed to generate answer from upstream LLM provider.",
    ),
    (
        ConfigurationError,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "Application configuration error.",
    ),
    (
        # Deadlock / lock timeout / serialization failure: the transaction was rolled back
        # whole, nothing was acknowledged, and an identical retry is safe (M1.7).
        PostgresConcurrencyError,
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "Request conflicted with a concurrent operation; retry the request.",
    ),
    (
        PostgresConnectionError,
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "Database is currently unavailable.",
    ),
    (
        PersistenceError,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "Persistence storage error.",
    ),
    (
        RAGGenerationError,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "Failed to synthesize RAG response.",
    ),
]


# A file that cannot be read is the sender's to fix, except where noted.
_EXTRACTION_STATUS = {
    "unsupported": status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    "too_large": status.HTTP_413_CONTENT_TOO_LARGE,
    "memory": status.HTTP_413_CONTENT_TOO_LARGE,
    "tenant_busy": status.HTTP_429_TOO_MANY_REQUESTS,
    "busy": status.HTTP_503_SERVICE_UNAVAILABLE,
    "queue_timeout": status.HTTP_503_SERVICE_UNAVAILABLE,
    "unavailable": status.HTTP_503_SERVICE_UNAVAILABLE,
    # Nobody receives this one; it keeps the logs and metrics honest.
    "cancelled": CLIENT_CLOSED_REQUEST,
}
# Seconds after which it makes sense to send a refused file again.
_RETRY_AFTER = {"tenant_busy": 10, "busy": 10, "queue_timeout": 30, "unavailable": 60}


def retry_headers(exc: RAGForgeError) -> dict[str, str]:
    """``Retry-After`` for refusals that only lack of capacity caused."""
    if isinstance(exc, LLMBudgetExceededError):
        return {"Retry-After": str(max(1, math.ceil(exc.retry_after)))}
    seconds = _RETRY_AFTER.get(exc.kind) if isinstance(exc, DocumentExtractionError) else None
    return {} if seconds is None else {"Retry-After": str(seconds)}


def map_domain_exception(exc: RAGForgeError) -> tuple[int, str]:
    """Map a domain RAGForgeError to a safe HTTP status code and sanitized message."""
    if isinstance(exc, DocumentExtractionError):
        # These messages are written for the sender and never quote the document.
        code = _EXTRACTION_STATUS.get(exc.kind, status.HTTP_422_UNPROCESSABLE_CONTENT)
        return code, exc.message
    if isinstance(exc, LLMBudgetExceededError):
        if exc.scope == "tenant":
            return 429, "The daily budget of this tenant for generated answers is used up."
        return 503, "Generated answers are unavailable until tomorrow (UTC)."
    for exc_type, status_code, detail in _EXCEPTION_MAPPINGS:
        if isinstance(exc, exc_type):
            return status_code, detail
    return status.HTTP_500_INTERNAL_SERVER_ERROR, "Internal server error during RAG processing."
