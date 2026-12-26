import asyncio
import inspect
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from ragforge.api.dependencies import (
    get_document_extractor,
    get_reranker,
    start_usage_recorder,
)
from ragforge.api.errors import map_domain_exception, retry_headers
from ragforge.api.limits import RequestBodyLimitMiddleware, RequestLimiter
from ragforge.api.observability import RequestMetricsMiddleware
from ragforge.api.routes.documents import FILE_ROUTES
from ragforge.api.routes.documents import router as documents_router
from ragforge.api.routes.health import router as health_router
from ragforge.api.routes.ingest import metrics_router
from ragforge.api.routes.ingest import router as ingest_router
from ragforge.api.routes.query import router as query_router
from ragforge.api.routes.usage import router as usage_router
from ragforge.api.security import validate_api_auth_configuration
from ragforge.core.config import Settings, get_settings, is_production_like
from ragforge.core.logging import setup_logging
from ragforge.core.metrics import PipelineMetrics
from ragforge.core.production import require_production_config
from ragforge.domain.exceptions import RAGForgeError

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan context manager handling startup and shutdown cleanup."""
    app_settings = getattr(app.state, "settings", None)
    if isinstance(app_settings, Settings):
        # Fail closed at startup: production-like servers never boot without a usable
        # API credential source (raises ConfigurationError, aborting startup).
        validate_api_auth_configuration(app_settings)
        require_production_config(app_settings, "api")
        if app_settings.reranking_enabled:
            # A missing model must stop the deployment, not the first question. The model is
            # shared by the process, so requests find it loaded.
            await asyncio.to_thread(get_reranker, app_settings)
        # Now rather than with the first file: it reports whether the memory suffices.
        get_document_extractor(app_settings, Request({"type": "http", "app": app}))
        if not app_settings.uploads_enabled:
            logger.warning("File uploads are disabled (RAGFORGE_UPLOADS_ENABLED=false)")
    # Dependencies are wired per request; this one belongs to the application.
    usage = start_usage_recorder(Request({"type": "http", "app": app}))
    yield
    if usage is not None:
        await usage.close()  # writes the rest, so before the database connections close
    # Shutdown: Release any application-scoped closables
    closables = getattr(app.state, "_closables", [])
    for resource in closables:
        if hasattr(resource, "close"):
            try:
                res = resource.close()
                if inspect.isawaitable(res):
                    await res
            except Exception as exc:
                logger.warning("Error closing resource during application shutdown: %s", exc)

    vector_store = getattr(app.state, "vector_store", None)
    if (
        vector_store is not None
        and vector_store not in closables
        and hasattr(vector_store, "close")
    ):
        try:
            res = vector_store.close()
            if inspect.isawaitable(res):
                await res
        except Exception as exc:
            logger.warning("Error closing vector store during application shutdown: %s", exc)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory that configures and returns a FastAPI instance."""
    app_settings = settings or get_settings()

    setup_logging(app_settings)

    # The interactive docs and the schema describe every endpoint to anyone who asks.
    expose_docs = app_settings.debug or not is_production_like(app_settings.env)
    app = FastAPI(
        title=app_settings.app_name,
        version="0.1.0",
        description="Production-oriented Agentic RAG Platform",
        docs_url="/docs" if expose_docs else None,
        redoc_url="/redoc" if expose_docs else None,
        openapi_url="/openapi.json" if expose_docs else None,
        lifespan=lifespan,
    )

    app.state.settings = app_settings
    app.state.request_limiter = RequestLimiter(app_settings)
    app.state.metrics = PipelineMetrics()
    app.add_middleware(
        RequestBodyLimitMiddleware,
        max_bytes=app_settings.max_request_body_bytes,
        timeout_seconds=app_settings.request_body_timeout_seconds,
        streamed_paths={app_settings.api_v1_prefix + path for path in FILE_ROUTES},
        on_reject=app.state.metrics.inc_upload_rejected,
    )
    app.add_middleware(RequestMetricsMiddleware, metrics=app.state.metrics)  # outermost

    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: app_settings

    @app.exception_handler(RAGForgeError)
    async def handle_ragforge_error(_request: Request, exc: RAGForgeError) -> JSONResponse:
        status_code, detail = map_domain_exception(exc)
        logger.log(
            logging.ERROR if status_code >= 500 else logging.WARNING,
            "Domain error handled at API boundary (%s, status=%d): %s",
            type(exc).__name__,
            status_code,
            exc,
        )
        return JSONResponse(
            status_code=status_code, content={"detail": detail}, headers=retry_headers(exc)
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # FastAPI's default echoes the rejected input: megabytes of document text, or
        # characters that cannot be encoded in the response at all (a 500).
        errors = [
            {
                "type": error["type"],
                "loc": [str(part).encode("utf-8", "replace").decode() for part in error["loc"]],
                "msg": error["msg"],
            }
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, content={"detail": errors}
        )

    @app.exception_handler(ValueError)
    async def handle_value_error(_request: Request, exc: ValueError) -> JSONResponse:
        logger.error("Unhandled configuration/validation error at API boundary: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Invalid server configuration or request parameter."},
        )

    # Register routes
    app.include_router(health_router)
    app.include_router(metrics_router)
    app.include_router(query_router, prefix=app_settings.api_v1_prefix)
    app.include_router(ingest_router, prefix=app_settings.api_v1_prefix)
    app.include_router(documents_router, prefix=app_settings.api_v1_prefix)
    app.include_router(usage_router, prefix=app_settings.api_v1_prefix)

    return app
