import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, model_validator

from ragforge.api.dependencies import get_rag_service
from ragforge.api.errors import map_domain_exception
from ragforge.core.config import Settings, get_settings
from ragforge.domain.enums import SearchStrategy
from ragforge.domain.exceptions import RAGForgeError
from ragforge.domain.models import SourceReference
from ragforge.services.rag import RAGGenerationService

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Query"])


class QueryRequest(BaseModel):
    """Input payload for RAG question-answering endpoint."""

    question: str = Field(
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


@router.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate grounded RAG answer with source citations",
)
async def query_documents(
    payload: QueryRequest,
    rag_service: Annotated[RAGGenerationService, Depends(get_rag_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> QueryResponse:
    """Execute retrieval-augmented answer synthesis for a user question."""
    if not payload.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty or whitespace.",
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

    try:
        rag_response = await rag_service.generate_answer(
            question=payload.question,
            top_k=payload.top_k,
            candidate_k=payload.candidate_k,
            score_threshold=payload.score_threshold,
            search_strategy=payload.search_strategy,
        )
        return QueryResponse(
            answer=rag_response.answer,
            sources=rag_response.sources,
            provider=rag_response.provider,
            model=rag_response.model,
        )
    except RAGForgeError as exc:
        status_code, detail = map_domain_exception(exc)
        logger.error(
            "RAG query failed (%s, status=%d): %s",
            type(exc).__name__,
            status_code,
            exc,
        )
        raise HTTPException(
            status_code=status_code,
            detail=detail,
        ) from exc
    except ValueError as exc:
        logger.warning("Invalid query request parameter: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during RAG query: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during RAG processing.",
        ) from exc


__all__ = ["QueryRequest", "QueryResponse", "get_rag_service", "query_documents", "router"]
