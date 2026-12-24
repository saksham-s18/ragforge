import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel
from sqlalchemy import text

from ragforge.adapters.postgres.schema import SchemaBehindError, require_current_schema
from ragforge.adapters.vector_stores.qdrant import QdrantVectorStore
from ragforge.api.dependencies import _resolve_settings, get_uow_factory, get_vector_store

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Health"])

# Each dependency probe must answer within this many seconds to count as available.
READINESS_PROBE_TIMEOUT_SECONDS = 2.0

CheckStatus = Literal["ok", "unavailable", "not_configured"]


class HealthResponse(BaseModel):
    """Response payload for health check endpoint."""

    status: str = "healthy"
    service: str = "ragforge"


class ReadinessResponse(BaseModel):
    """Dependency readiness. Statuses only: never error text, hosts or tenant data."""

    status: Literal["ready", "not_ready"]
    service: str = "ragforge"
    checks: dict[str, CheckStatus]


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Liveness: the process is up. Does not touch dependencies (use /health/ready)."""
    return HealthResponse(status="healthy", service="ragforge")


async def _probe(name: str, probe: Callable[[], Awaitable[None]]) -> CheckStatus:
    try:
        await asyncio.wait_for(probe(), timeout=READINESS_PROBE_TIMEOUT_SECONDS)
    except SchemaBehindError as exc:
        logger.error("Readiness probe failed dependency=%s: %s", name, exc)
        return "unavailable"
    except Exception as exc:
        # Exception type only: messages may carry connection strings or hostnames.
        logger.warning("Readiness probe failed dependency=%s error=%s", name, type(exc).__name__)
        return "unavailable"
    return "ok"


@router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    responses={503: {"model": ReadinessResponse}},
)
async def readiness_check(request: Request, response: Response) -> ReadinessResponse:
    """Readiness: 200 only when every configured dependency answers, else 503.

    PostgreSQL is checked when ``RAGFORGE_DATABASE_URL`` is configured (it is the source
    of truth for tenant data); Qdrant is always checked (it serves dense retrieval).
    """
    settings = _resolve_settings(None, request)
    checks: dict[str, CheckStatus] = {}

    if settings.database_url is None:
        checks["postgres"] = "not_configured"
    else:

        async def postgres_probe() -> None:
            async with get_uow_factory(request=request)() as uow:
                await uow.session.execute(text("SELECT 1"))
                if not getattr(request.app.state, "schema_verified", False):
                    await require_current_schema(uow.session)
                    request.app.state.schema_verified = True
                await uow.commit()

        checks["postgres"] = await _probe("postgres", postgres_probe)

    try:
        # Resolved outside the timed probe: the first call may build the embedding
        # provider (model load), which says nothing about Qdrant's availability.
        store = get_vector_store(request=request)
    except Exception as exc:
        logger.warning("Readiness probe failed dependency=qdrant error=%s", type(exc).__name__)
        checks["qdrant"] = "unavailable"
    else:
        if isinstance(store, QdrantVectorStore):
            checks["qdrant"] = await _probe("qdrant", store.ping)
        else:
            checks["qdrant"] = "not_configured"

    ready = all(status != "unavailable" for status in checks.values())
    if not ready:
        response.status_code = 503
    return ReadinessResponse(status="ready" if ready else "not_ready", checks=checks)
