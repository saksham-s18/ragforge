"""Distributed ingestion, job status, dead-letter replay, and metrics endpoints."""

import hmac
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import AfterValidator, BaseModel, Field

from ragforge.api.dependencies import (
    get_api_credential_service,
    get_distributed_ingestion_service,
    get_embedding_provider,
    get_metrics,
    get_pipeline_backlog,
    get_tenant_quota_guard,
)
from ragforge.api.observability import PROMETHEUS_CONTENT_TYPE, render_prometheus
from ragforge.api.security import effective_settings, resolve_request_tenant
from ragforge.api.validation import (
    json_object_within,
    single_line_text,
    source_path_text,
    storable_text,
)
from ragforge.core.config import (
    Settings,
    get_settings,
    is_production_like,
    resolve_vector_dimension,
    unwrap_secret,
)
from ragforge.core.metrics import PipelineMetrics
from ragforge.core.resources import backup_status, container_usage
from ragforge.domain.enums import ApiScope, MimeType
from ragforge.ports.embeddings import BaseEmbeddingProvider
from ragforge.services.api_credentials import ApiCredentialService
from ragforge.services.distributed_ingestion import (
    DistributedIngestionService,
    DistributedIngestReceipt,
    derive_collection_uuid,
    derive_tenant_uuid,
)
from ragforge.services.tenant_quota import TenantQuotaGuard

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Ingestion"])
metrics_router = APIRouter(tags=["Observability"])


class IngestDocumentRequest(BaseModel):
    """Request payload for asynchronous PostgreSQL + Outbox document ingestion."""

    tenant_id: UUID | None = Field(
        default=None,
        description="Explicit tenant UUID; derived deterministically from tenant_slug if omitted.",
    )
    tenant_slug: Annotated[str, AfterValidator(single_line_text)] = Field(
        default="default",
        min_length=1,
        max_length=255,
        description="Tenant slug used to derive tenant_id when tenant_id is omitted.",
    )
    collection_id: UUID | None = Field(
        default=None,
        description=(
            "Existing collection of the tenant; derived from collection_name if omitted. "
            "Collections are only created under their derived id."
        ),
    )
    collection_name: Annotated[str, AfterValidator(single_line_text)] | None = Field(
        default=None,
        min_length=1,
        max_length=255,
        description="Logical collection name (defaults to configured Qdrant collection).",
    )
    source_path: Annotated[str, AfterValidator(source_path_text)] = Field(
        ..., min_length=1, max_length=2_048, description="Canonical source path identifier."
    )
    content: Annotated[str, AfterValidator(storable_text)] = Field(
        ..., min_length=1, description="Authoritative raw document text content."
    )
    title: Annotated[str, AfterValidator(storable_text)] | None = Field(
        default=None, max_length=1_024, description="Optional human-readable document title."
    )
    mime_type: MimeType = Field(default=MimeType.MARKDOWN, description="Document MIME type.")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional document metadata.",
    )
    force: bool = Field(
        default=False,
        description="Force creation of a new document generation even if content is unchanged.",
    )
    auto_provision: bool = Field(
        default=True,
        description="Automatically create missing tenant and collection metadata rows.",
    )


class IngestDocumentResponse(BaseModel):
    """Asynchronous ingestion receipt returned after ACID PostgreSQL commit."""

    job_id: UUID | None = None
    document_id: UUID
    version_id: UUID | None = None
    tenant_id: UUID
    collection_id: UUID
    collection_generation: int
    document_generation: int
    event_id: UUID | None = None
    correlation_id: UUID
    status: str
    chunk_count: int


class IndexingJobStatusResponse(BaseModel):
    """Persistent asynchronous indexing job status response."""

    job_id: UUID
    tenant_id: UUID
    collection_id: UUID
    job_type: str
    status: str
    target_path: str | None = None
    attempts: int
    max_attempts: int
    stats: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None


class OutboxReplayResponse(BaseModel):
    """Response returned after requeuing a dead-lettered outbox event."""

    event_id: UUID
    status: str


def _resolve_request_settings(request: Request, settings: Settings) -> Settings:
    return effective_settings(request, settings)


@dataclass(frozen=True)
class IngestTarget:
    collection_id: UUID
    collection_name: str
    auto_provision: bool


def resolve_ingest_target(
    settings: Settings,
    tenant_id: UUID,
    *,
    collection_id: UUID | None,
    collection_name: str | None,
    auto_provision: bool,
) -> IngestTarget:
    """Collection an ingestion writes to, and whether it may be created."""
    name = (collection_name or settings.qdrant_collection).strip()
    derived = derive_collection_uuid(tenant_id, name)
    chosen = collection_id or derived
    # Collection ids are globally unique, and derivable by anyone who knows a tenant id:
    # creating one under a caller-chosen id would let a tenant occupy another tenant's id
    # and block that tenant's ingestion for good.
    return IngestTarget(chosen, name, auto_provision and chosen == derived)


def ingest_response(
    receipt: DistributedIngestReceipt, tenant_id: UUID, collection_id: UUID
) -> IngestDocumentResponse:
    return IngestDocumentResponse(
        job_id=receipt.job_id,
        document_id=receipt.document_id,
        version_id=receipt.version_id,
        tenant_id=tenant_id,
        collection_id=collection_id,
        collection_generation=receipt.collection_generation,
        document_generation=receipt.document_generation,
        event_id=receipt.event_id,
        correlation_id=receipt.correlation_id,
        status=receipt.status,
        chunk_count=receipt.chunk_count,
    )


async def require_tenant(
    request: Request,
    settings: Settings,
    credentials: ApiCredentialService | None,
    scope: ApiScope,
    tenant_id: UUID | None,
) -> UUID:
    """Resolve the acting tenant: the API key's tenant, else (local dev) the explicit one."""
    app_settings = _resolve_request_settings(request, settings)
    tenant = await resolve_request_tenant(request, app_settings, credentials, scope, tenant_id)
    if tenant is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="tenant_id is required when API key authentication is not configured.",
        )
    return tenant


def _check_payload_size(payload: IngestDocumentRequest, settings: Settings) -> None:
    if len(payload.content) > settings.max_document_chars:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Document content exceeds {settings.max_document_chars} characters.",
        )
    if not json_object_within(payload.metadata, settings.max_metadata_bytes):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"metadata must be plain JSON of at most {settings.max_metadata_bytes} bytes "
                "without NaN, infinity, NUL characters or unpaired surrogates."
            ),
        )


@router.post(
    "/ingest",
    response_model=IngestDocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue document ingestion via PostgreSQL transactional outbox",
)
async def ingest_document(
    payload: IngestDocumentRequest,
    request: Request,
    ingestion_service: Annotated[
        DistributedIngestionService, Depends(get_distributed_ingestion_service)
    ],
    embedding_provider: Annotated[BaseEmbeddingProvider, Depends(get_embedding_provider)],
    settings: Annotated[Settings, Depends(get_settings)],
    credentials: Annotated[ApiCredentialService | None, Depends(get_api_credential_service)],
    quotas: Annotated[TenantQuotaGuard | None, Depends(get_tenant_quota_guard)],
) -> IngestDocumentResponse:
    """Persist authoritative document + chunks + outbox event in PostgreSQL and return 202."""
    app_settings = _resolve_request_settings(request, settings)
    # The authenticated API key decides the tenant; an explicit tenant_id / tenant_slug in
    # the body is only a consistency check (403 on mismatch), never a source of identity.
    requested_tenant = payload.tenant_id
    if requested_tenant is None and "tenant_slug" in payload.model_fields_set:
        requested_tenant = derive_tenant_uuid(payload.tenant_slug)
    tenant_id = await resolve_request_tenant(
        request, app_settings, credentials, ApiScope.INGEST, requested_tenant
    ) or derive_tenant_uuid(payload.tenant_slug)
    _check_payload_size(payload, app_settings)
    # Slugs are globally unique: a tenant may only register the slug that names it, or it
    # could take another tenant's slug and block that tenant's provisioning.
    slug_names_tenant = tenant_id == derive_tenant_uuid(payload.tenant_slug)
    effective_tenant_slug = (
        payload.tenant_slug if slug_names_tenant else f"tenant-{tenant_id.hex[:12]}"
    )
    target = resolve_ingest_target(
        app_settings,
        tenant_id,
        collection_id=payload.collection_id,
        collection_name=payload.collection_name,
        auto_provision=payload.auto_provision,
    )
    collection_id = target.collection_id
    if quotas is not None:
        await quotas.check_ingest(tenant_id, collection_id, payload.source_path)
    vector_dimension = resolve_vector_dimension(app_settings, embedding_provider)

    receipt = await ingestion_service.ingest_text_document(
        tenant_id=tenant_id,
        collection_id=collection_id,
        canonical_source_path=payload.source_path,
        content=payload.content,
        title=payload.title,
        mime_type=payload.mime_type,
        metadata=payload.metadata,
        force=payload.force,
        auto_provision=target.auto_provision,
        tenant_slug=effective_tenant_slug,
        collection_name=target.collection_name,
        embedding_provider_name=app_settings.embedding_provider,
        embedding_model=app_settings.embedding_model,
        vector_dimension=vector_dimension,
    )
    if quotas is not None and receipt.event_id is not None:
        quotas.record_accepted(tenant_id)
    return ingest_response(receipt, tenant_id, collection_id)


@router.delete(
    "/ingest/documents/{document_id}",
    response_model=IngestDocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Tombstone a document and enqueue asynchronous Qdrant vector cleanup",
)
async def delete_ingested_document(
    document_id: UUID,
    collection_id: Annotated[UUID, Query(..., description="Owning collection UUID")],
    request: Request,
    ingestion_service: Annotated[
        DistributedIngestionService, Depends(get_distributed_ingestion_service)
    ],
    settings: Annotated[Settings, Depends(get_settings)],
    credentials: Annotated[ApiCredentialService | None, Depends(get_api_credential_service)],
    tenant_id: Annotated[
        UUID | None,
        Query(description="Owning tenant UUID; defaults to the API key's tenant"),
    ] = None,
) -> IngestDocumentResponse:
    """Soft-delete document in PostgreSQL and enqueue Qdrant deletion via outbox."""
    tenant = await require_tenant(request, settings, credentials, ApiScope.DELETE, tenant_id)
    receipt = await ingestion_service.delete_document(
        tenant_id=tenant,
        collection_id=collection_id,
        document_id=document_id,
    )
    return ingest_response(receipt, tenant, collection_id)


@router.get(
    "/jobs/{job_id}",
    response_model=IndexingJobStatusResponse,
    summary="Inspect persistent indexing job status",
)
async def get_job_status(
    job_id: UUID,
    request: Request,
    ingestion_service: Annotated[
        DistributedIngestionService, Depends(get_distributed_ingestion_service)
    ],
    settings: Annotated[Settings, Depends(get_settings)],
    credentials: Annotated[ApiCredentialService | None, Depends(get_api_credential_service)],
    tenant_id: Annotated[
        UUID | None,
        Query(description="Tenant UUID owning the job; defaults to the API key's tenant"),
    ] = None,
) -> IndexingJobStatusResponse:
    """Fetch persistent indexing job status for a tenant."""
    tenant = await require_tenant(request, settings, credentials, ApiScope.JOBS_READ, tenant_id)
    job = await ingestion_service.get_job_status(tenant_id=tenant, job_id=job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Indexing job '{job_id}' was not found.",
        )
    return IndexingJobStatusResponse(
        job_id=job.id,
        tenant_id=job.tenant_id,
        collection_id=job.collection_id,
        job_type=job.job_type.value,
        status=job.status.value,
        target_path=job.target_path,
        attempts=job.attempts,
        max_attempts=job.max_attempts,
        stats=dict(job.stats),
        error_message=(
            "Indexing job failed; inspect server logs for details." if job.error_message else None
        ),
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
    )


@router.post(
    "/outbox/{event_id}/replay",
    response_model=OutboxReplayResponse,
    summary="Requeue a dead-lettered outbox event back to pending",
)
async def replay_outbox_dead_letter(
    event_id: UUID,
    request: Request,
    ingestion_service: Annotated[
        DistributedIngestionService, Depends(get_distributed_ingestion_service)
    ],
    settings: Annotated[Settings, Depends(get_settings)],
    credentials: Annotated[ApiCredentialService | None, Depends(get_api_credential_service)],
    tenant_id: Annotated[
        UUID | None,
        Query(description="Tenant UUID owning the event; defaults to the API key's tenant"),
    ] = None,
) -> OutboxReplayResponse:
    """Reset a dead-lettered outbox event for republication."""
    tenant = await require_tenant(request, settings, credentials, ApiScope.JOBS_REPLAY, tenant_id)
    replayed = await ingestion_service.replay_dead_letter(tenant_id=tenant, event_id=event_id)
    if not replayed:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Dead-letter event '{event_id}' not found for tenant or not in dead_letter state."
            ),
        )
    return OutboxReplayResponse(event_id=event_id, status="pending")


def _authorize_metrics(request: Request, settings: Settings) -> None:
    token = unwrap_secret(settings.metrics_token)
    if token is None:
        if is_production_like(settings.env):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")
        return
    scheme, _, presented = request.headers.get("Authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(
        presented.strip().encode("utf-8", "replace"), token.encode("utf-8")
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Metrics require a bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


@metrics_router.get("/metrics", summary="Process metrics and pipeline backlog")
async def get_pipeline_metrics(
    request: Request,
    metrics: Annotated[PipelineMetrics, Depends(get_metrics)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> Response:
    """Prometheus text when the client accepts text/plain or OpenMetrics, else JSON."""
    app_settings = effective_settings(request, settings)
    _authorize_metrics(request, app_settings)
    backlog = await get_pipeline_backlog(request)
    resources = {**container_usage(), **backup_status(app_settings.backup_status_file)}
    accept = request.headers.get("Accept", "")
    if "text/plain" in accept or "openmetrics" in accept:
        text = render_prometheus(metrics, backlog, resources)
        return Response(text, media_type=PROMETHEUS_CONTENT_TYPE)
    return JSONResponse({**metrics.snapshot(), "backlog": backlog, "resources": resources})
