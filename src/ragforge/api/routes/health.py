import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import text

from ragforge.adapters.postgres.schema import SchemaBehindError, require_current_schema
from ragforge.adapters.vector_stores.qdrant import QdrantVectorStore
from ragforge.api.dependencies import (
    _resolve_settings,
    get_metrics,
    get_uow_factory,
    get_vector_store,
)
from ragforge.core.config import Settings, unwrap_secret
from ragforge.core.metrics import PipelineMetrics

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Health"])

# Each dependency probe must answer within this many seconds to count as available.
READINESS_PROBE_TIMEOUT_SECONDS = 2.0
READINESS_CACHE_SECONDS = 1.0

CheckStatus = Literal["ok", "unavailable", "not_configured"]
# uploads: limited = fewer at once, or with less memory, than configured; unavailable = the
# container has no memory for them. llm_fallback: refused = the provider rejects its key.
FeatureStatus = Literal[
    "enabled", "disabled", "limited", "unavailable", "not_configured", "refused"
]


class HealthResponse(BaseModel):
    """Response payload for health check endpoint."""

    status: str = "healthy"
    service: str = "ragforge"


class ReadinessResponse(BaseModel):
    """Dependency readiness. Statuses only: never error text, hosts or tenant data."""

    status: Literal["ready", "not_ready"]
    service: str = "ragforge"
    checks: dict[str, CheckStatus]
    # What works only in part or is switched off. Never makes the service "not_ready":
    # questions are answered without these.
    features: dict[str, FeatureStatus] = Field(default_factory=dict)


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


def _uploads(settings: Settings, metrics: PipelineMetrics) -> FeatureStatus:
    if not settings.uploads_enabled:
        return "disabled"
    slots, memory = metrics.extraction_slots, metrics.extraction_memory_limit_bytes
    if slots is None or memory is None:
        return "enabled"  # not measured: no file was extracted and no startup check ran
    if slots == 0:
        return "unavailable"
    reduced = memory < settings.extraction_max_memory_mb * 1024 * 1024
    return "limited" if reduced or slots < settings.extraction_max_concurrent else "enabled"


def _llm_fallback(settings: Settings, metrics: PipelineMetrics) -> FeatureStatus:
    name = (settings.llm_fallback_provider or "").strip().lower()
    key = {"openai": settings.openai_api_key, "groq": settings.groq_api_key}.get(name)
    if not unwrap_secret(key):
        return "not_configured"
    return "refused" if metrics.llm_fallback_available is False else "enabled"


async def _checks(request: Request, settings: Settings) -> dict[str, CheckStatus]:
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
    return checks


async def _current_checks(request: Request, settings: Settings) -> dict[str, CheckStatus]:
    """Anybody may ask, so many questions at once cost one check of the dependencies."""
    state = request.app.state
    lock = getattr(state, "readiness_lock", None)
    if lock is None:
        lock = state.readiness_lock = asyncio.Lock()
    async with lock:
        known = getattr(state, "readiness", None)
        if known is None or time.monotonic() - known[0] >= READINESS_CACHE_SECONDS:
            checks = await _checks(request, settings)
            known = state.readiness = (time.monotonic(), checks)
    return dict(known[1])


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
    checks = await _current_checks(request, settings)
    ready = all(status != "unavailable" for status in checks.values())
    if not ready:
        response.status_code = 503
    metrics = get_metrics(request)
    return ReadinessResponse(
        status="ready" if ready else "not_ready",
        checks=checks,
        features={
            "uploads": _uploads(settings, metrics),
            "llm_fallback": _llm_fallback(settings, metrics),
        },
    )
