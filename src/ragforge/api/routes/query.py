import asyncio
import logging
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import AfterValidator, BaseModel, Field, model_validator

from ragforge.api.dependencies import get_api_credential_service, get_rag_service
from ragforge.api.errors import map_domain_exception, retry_headers
from ragforge.api.limits import RequestLimiter
from ragforge.api.security import authenticate_request, effective_settings, request_limiter
from ragforge.api.validation import single_line_text, storable_text
from ragforge.core.config import Settings, get_settings
from ragforge.domain.enums import AnswerStatus, ApiScope, SearchStrategy
from ragforge.domain.exceptions import RAGForgeError
from ragforge.domain.models import AnswerCitation, AnswerClaim, SourceReference, TenantContext
from ragforge.services.api_credentials import ApiCredentialService
from ragforge.services.distributed_ingestion import derive_collection_uuid
from ragforge.services.rag import RAGGenerationService

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Query"])


class QueryRequest(BaseModel):
    """Input payload for RAG question-answering endpoint."""

    question: Annotated[str, AfterValidator(storable_text)] = Field(
        ...,
        description="User question to answer against indexed document context",
        min_length=1,
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description=(
            "Number of nearest chunks to retrieve for context (defaults to server configuration)"
        ),
    )
    candidate_k: int | None = Field(
        default=None,
        ge=1,
        le=100,
        description="Optional candidate retrieval count before reranking",
    )
    score_threshold: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Optional minimum cosine similarity cutoff for context chunks",
    )
    search_strategy: SearchStrategy | None = Field(
        default=None,
        description="Optional retrieval search strategy ('dense', 'sparse', 'hybrid'). "
        "Defaults to dense.",
    )
    collection_id: UUID | None = Field(
        default=None,
        description=(
            "Collection to search, within the tenant of the presented API key. Never selects "
            "the tenant: a collection of another tenant is reported as not found."
        ),
    )
    collection_name: Annotated[str, AfterValidator(single_line_text)] | None = Field(
        default=None,
        min_length=1,
        max_length=255,
        description=(
            "Logical collection name (resolved within the API key's tenant); defaults to the "
            "configured Qdrant collection name. Ignored when collection_id is given."
        ),
    )

    @model_validator(mode="after")
    def _validate_candidate_k_ge_top_k(self) -> "QueryRequest":
        if (
            self.candidate_k is not None
            and self.top_k is not None
            and self.candidate_k < self.top_k
        ):
            raise ValueError(
                f"candidate_k ({self.candidate_k}) cannot be smaller than top_k ({self.top_k})."
            )
        return self


class QueryResponse(BaseModel):
    """Response payload containing generated answer and provenance citations."""

    answer: str
    sources: list[SourceReference] = Field(default_factory=list)
    provider: str
    model: str
    status: AnswerStatus | None = Field(
        default=None,
        description="How far the documents answer the question (prompt version 2 only)",
    )
    citations: list[AnswerCitation] = Field(
        default_factory=list, description="The places that the numbers in the answer refer to"
    )
    claims: list[AnswerClaim] = Field(
        default_factory=list,
        description="Sentences of the answer with the result of an automatic check",
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate grounded RAG answer with source citations",
)
async def query_documents(
    payload: QueryRequest,
    request: Request,
    rag_service: Annotated[RAGGenerationService, Depends(get_rag_service)],
    settings: Annotated[Settings, Depends(get_settings)],
    credentials: Annotated[ApiCredentialService | None, Depends(get_api_credential_service)],
) -> QueryResponse:
    """Execute retrieval-augmented answer synthesis for a user question.

    With tenant API keys configured, the tenant comes exclusively from ``X-API-Key`` and
    retrieval, context and citations are confined to that tenant's collection. Without
    keys (development/test only; production refuses with 503) the legacy single-tenant
    index is queried, which never contains tenant-scoped content.
    """
    app_settings = effective_settings(request, settings)
    principal = await authenticate_request(request, app_settings, credentials, ApiScope.QUERY)
    tenant_id = principal.tenant_id if principal is not None else None
    tenant_context: TenantContext | None = None
    if tenant_id is not None:
        collection_id = payload.collection_id or derive_collection_uuid(
            tenant_id,
            (payload.collection_name or app_settings.qdrant_collection).strip(),
        )
        tenant_context = TenantContext(tenant_id=tenant_id, collection_id=collection_id)
    elif payload.collection_id is not None or payload.collection_name is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Collection-scoped queries require API key authentication.",
        )

    if not payload.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty or whitespace.",
        )

    if len(payload.question) > app_settings.max_question_chars:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Question exceeds {app_settings.max_question_chars} characters.",
        )

    if (
        payload.search_strategy in (SearchStrategy.HYBRID, SearchStrategy.SPARSE)
        and not settings.hybrid_enabled
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"'{payload.search_strategy.value}' retrieval is disabled in "
                "application configuration."
            ),
        )

    limiter = request_limiter(request) or RequestLimiter(app_settings)
    try:
        async with (
            limiter.query_slot(tenant_id),
            asyncio.timeout(app_settings.query_timeout_seconds),
        ):
            if tenant_context is None:
                rag_response = await rag_service.generate_answer(
                    question=payload.question,
                    top_k=payload.top_k,
                    candidate_k=payload.candidate_k,
                    score_threshold=payload.score_threshold,
                    search_strategy=payload.search_strategy,
                )
            else:
                rag_response = await rag_service.generate_answer(
                    question=payload.question,
                    top_k=payload.top_k,
                    candidate_k=payload.candidate_k,
                    score_threshold=payload.score_threshold,
                    search_strategy=payload.search_strategy,
                    tenant=tenant_context,
                )
        return QueryResponse(
            answer=rag_response.answer,
            sources=rag_response.sources,
            provider=rag_response.provider,
            model=rag_response.model,
            status=rag_response.status,
            citations=rag_response.citations,
            claims=rag_response.claims,
        )
    except RAGForgeError as exc:
        status_code, detail = map_domain_exception(exc)
        logger.error(
            "RAG query failed (%s, status=%d)",
            type(exc).__name__,
            status_code,
        )
        raise HTTPException(
            status_code=status_code,
            detail=detail,
            headers=retry_headers(exc),
        ) from exc
    except HTTPException:
        raise
    except TimeoutError as exc:
        logger.error("RAG query exceeded %.1fs", app_settings.query_timeout_seconds)
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="The query took too long to answer.",
        ) from exc
    except ValueError as exc:
        # The text can come from any library underneath: log it, never return it.
        logger.warning("Invalid query request parameter: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid query parameters.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during RAG query: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during RAG processing.",
        ) from exc


__all__ = ["QueryRequest", "QueryResponse", "get_rag_service", "query_documents", "router"]
