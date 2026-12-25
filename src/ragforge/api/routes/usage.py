"""Usage and indexing state of the caller's own tenant."""

from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from ragforge.api.dependencies import get_api_credential_service, get_usage_store
from ragforge.api.security import authenticate_request
from ragforge.core.config import Settings, get_settings
from ragforge.domain.enums import ApiScope
from ragforge.domain.usage import OPERATIONS
from ragforge.ports.usage import BaseUsageStore
from ragforge.services.api_credentials import ApiCredentialService

router = APIRouter(tags=["Usage"])

MAX_ROWS = 1000


class LatencySummaryResponse(BaseModel):
    """Milliseconds. Percentiles are estimated from a histogram; mean and max are exact."""

    mean: float | None
    p50: float | None
    p95: float | None
    p99: float | None
    max: float | None


class UsageRowResponse(BaseModel):
    bucket: datetime | None = Field(default=None, description="Start of the hour or day (UTC)")
    operation: str | None = None
    outcome: str | None = None
    key_id: str | None = Field(
        default=None, description="Public id of the API key; empty for background indexing"
    )
    scope: str | None = None
    provider: str | None = None
    model: str | None = None
    count: int
    items: int = Field(description="Chunks, texts or sources handled, depending on the operation")
    latency_ms: LatencySummaryResponse
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float = Field(description="Tokens at the configured list prices")
    calls_without_price: int = Field(
        description="Model calls missing in the estimate because their price or usage is unknown"
    )


class UsageResponse(BaseModel):
    tenant_id: UUID
    start: datetime
    end: datetime
    rows: list[UsageRowResponse]
    truncated: bool = Field(description=f"Only the first {MAX_ROWS} rows are returned")


class PipelineResponse(BaseModel):
    """Documents and indexing queue, read from PostgreSQL at the time of the request."""

    collections: int
    documents: int
    documents_searchable: int
    chunks: int
    jobs_pending: int
    jobs_running: int
    jobs_failed: int
    oldest_unfinished_seconds: float
    dead_letters: int
    documents_indexed_24h: int
    chunks_indexed_24h: int
    last_indexed_at: datetime | None


async def _tenant(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    credentials: Annotated[ApiCredentialService | None, Depends(get_api_credential_service)],
) -> UUID:
    """The API key's tenant. There is no way to ask for another one."""
    principal = await authenticate_request(request, settings, credentials, ApiScope.USAGE_READ)
    if principal is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, detail="Usage statistics require an API key."
        )
    return principal.tenant_id


_Tenant = Annotated[UUID, Depends(_tenant)]
_Store = Annotated[BaseUsageStore, Depends(get_usage_store)]
_Dimension = Literal["operation", "outcome", "key_id", "scope", "provider", "model"]


@router.get("/usage", response_model=UsageResponse, summary="Usage of the API key's tenant")
async def usage(
    tenant_id: _Tenant,
    store: _Store,
    days: Annotated[int, Query(ge=1, le=400, description="Today (UTC) and the days before")] = 7,
    group_by: Annotated[list[_Dimension] | None, Query(description="Repeatable")] = None,
    interval: Annotated[Literal["hour", "day"] | None, Query(description="Time series")] = None,
    operation: Annotated[str | None, Query(description="Only this operation")] = None,
) -> dict[str, Any]:
    """Requests, stages, latency, tokens and estimated cost.

    Requests (``query``, ``ingest``, ...) contain their stages (``retrieval``, ``generation``,
    ...): do not add them up. Counts appear after some seconds. Hourly rows exist for the
    configured retention, older ones as days.
    """
    if operation is not None and operation not in OPERATIONS:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unknown operation. Known: {', '.join(OPERATIONS)}.",
        )
    end = datetime.now(UTC)
    start = (end - timedelta(days=days - 1)).replace(hour=0, minute=0, second=0, microsecond=0)
    rows = await store.report(
        tenant_id,
        start,
        end,
        group_by=group_by or ["operation"],
        interval=interval,
        operation=operation,
        limit=MAX_ROWS + 1,
    )
    return {
        "tenant_id": tenant_id,
        "start": start,
        "end": end,
        "rows": [row.to_dict() for row in rows[:MAX_ROWS]],
        "truncated": len(rows) > MAX_ROWS,
    }


@router.get(
    "/usage/pipeline",
    response_model=PipelineResponse,
    summary="Documents, queue and freshness of the API key's tenant",
)
async def pipeline(tenant_id: _Tenant, store: _Store) -> PipelineResponse:
    return PipelineResponse.model_validate(await store.pipeline(tenant_id), from_attributes=True)


__all__ = ["router"]
