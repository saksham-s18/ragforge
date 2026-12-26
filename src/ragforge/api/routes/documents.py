"""Files: upload, extraction preview, and inspection of what was stored."""

from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from ragforge.api.dependencies import (
    get_api_credential_service,
    get_distributed_ingestion_service,
    get_document_catalog,
    get_document_extractor,
    get_embedding_provider,
    get_metrics,
    get_tenant_quota_guard,
)
from ragforge.api.limits import client_gone, read_body
from ragforge.api.routes.ingest import (
    IngestDocumentResponse,
    ingest_response,
    require_tenant,
    resolve_ingest_target,
)
from ragforge.api.security import effective_settings, resolve_request_tenant
from ragforge.api.validation import single_line_text, source_path_text, storable_text
from ragforge.core.config import Settings, get_settings, resolve_vector_dimension
from ragforge.domain.enums import ApiScope
from ragforge.domain.models import Chunk
from ragforge.extraction.model import ExtractionReport
from ragforge.ports.catalog import BaseDocumentCatalog, ChunkView, DocumentSummary
from ragforge.ports.embeddings import BaseEmbeddingProvider
from ragforge.ports.extraction import BaseDocumentExtractor
from ragforge.services.api_credentials import ApiCredentialService
from ragforge.services.distributed_ingestion import (
    DistributedIngestionService,
    derive_collection_uuid,
)
from ragforge.services.document_preview import preview_document
from ragforge.services.tenant_quota import TenantQuotaGuard

router = APIRouter(tags=["Documents"])

# Their bodies are files, received only after the caller may send one.
FILE_ROUTES = ("/ingest/files", "/documents/preview")

_FILE_BODY: dict[str, Any] = {
    "requestBody": {
        "required": True,
        "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
    }
}
_SettingsParam = Annotated[Settings, Depends(get_settings)]
_Credentials = Annotated[ApiCredentialService | None, Depends(get_api_credential_service)]
_Extractor = Annotated[BaseDocumentExtractor, Depends(get_document_extractor)]
_TenantParam = Annotated[
    UUID | None, Query(description="Tenant UUID; defaults to the API key's tenant")
]
_CollectionName = Annotated[
    str | None,
    Query(min_length=1, max_length=255, description="Defaults to the configured collection"),
]


class DocumentPreviewResponse(BaseModel):
    """What ingesting a file would produce. Nothing is stored."""

    title: str
    properties: dict[str, str]
    report: ExtractionReport
    total_chunks: int
    chunks: list["ChunkResponse"]


class ChunkResponse(BaseModel):
    id: UUID | None = None
    index: int
    kind: str
    page: int | None = None
    page_end: int | None = None
    section_path: list[str] = Field(default_factory=list)
    token_count: int
    table: dict[str, Any] | None = None
    content: str


class DocumentResponse(BaseModel):
    id: UUID
    source_path: str
    title: str
    mime_type: str
    status: str
    searchable: bool
    chunk_count: int
    created_at: datetime
    updated_at: datetime
    metadata: dict[str, Any]


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    next_after: str | None = Field(
        default=None, description="Pass as ``after`` to get the next page; null on the last one"
    )


DocumentPreviewResponse.model_rebuild()


def _file_name(value: str) -> str:
    """Last part of a path or URL, which carries the extension."""
    return value.replace("\\", "/").rsplit("/", 1)[-1]


def _accept_file(
    request: Request, settings: Settings, extractor: BaseDocumentExtractor, tenant: UUID | None
) -> None:
    """Refuse a file before it is received. Call it after authentication.

    Raises:
        HTTPException: 503 when uploads are switched off, 413 when the file is too large.
        ExtractionBusyError: there is no capacity for it.
    """
    metrics = get_metrics(request)
    if not settings.uploads_enabled:
        metrics.inc_upload_rejected("disabled")
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, detail="File uploads are disabled."
        )
    size = request.headers.get("content-length", "")
    if size.isdigit() and int(size) > settings.extraction_max_file_bytes:
        metrics.inc_upload_rejected("too_large")
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"The file exceeds {settings.extraction_max_file_bytes} bytes.",
        )
    extractor.check_capacity(tenant)


def _query_text(value: str, *checks: Any) -> str:
    try:
        for check in checks:
            value = check(value)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    return value


def _preview_chunk(chunk: Chunk) -> ChunkResponse:
    extra = chunk.metadata.extra
    return ChunkResponse(
        index=chunk.chunk_index,
        kind=str(extra.get("kind", "text")),
        page=chunk.metadata.page_number,
        page_end=extra.get("page_end"),
        section_path=extra.get("section_path", []),
        token_count=chunk.token_count,
        table=extra.get("table"),
        content=chunk.content,
    )


def _stored_chunk(chunk: ChunkView) -> ChunkResponse:
    path = chunk.extra.get("section_path") or ([chunk.section] if chunk.section else [])
    return ChunkResponse(
        id=chunk.id,
        index=chunk.index,
        kind=str(chunk.extra.get("kind", "text")),
        page=chunk.page_number,
        page_end=chunk.extra.get("page_end"),
        section_path=path,
        token_count=chunk.token_count,
        table=chunk.extra.get("table"),
        content=chunk.content,
    )


def _document(document: DocumentSummary) -> DocumentResponse:
    return DocumentResponse.model_validate(document, from_attributes=True)


@router.post(
    "/ingest/files",
    response_model=IngestDocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Extract a PDF, DOCX, HTML, Markdown or text file and queue it for indexing",
    openapi_extra=_FILE_BODY,
)
async def ingest_file(
    request: Request,
    source_path: Annotated[str, Query(min_length=1, max_length=2_048)],
    ingestion_service: Annotated[
        DistributedIngestionService, Depends(get_distributed_ingestion_service)
    ],
    embedding_provider: Annotated[BaseEmbeddingProvider, Depends(get_embedding_provider)],
    extractor: _Extractor,
    settings: _SettingsParam,
    credentials: _Credentials,
    quotas: Annotated[TenantQuotaGuard | None, Depends(get_tenant_quota_guard)],
    title: Annotated[str | None, Query(max_length=1_024)] = None,
    tenant_id: _TenantParam = None,
    collection_id: UUID | None = None,
    collection_name: _CollectionName = None,
    force: bool = False,
    auto_provision: bool = True,
) -> IngestDocumentResponse:
    """The request body is the file itself; ``source_path`` names it and its type.

    The answer comes after the file was extracted and stored. A file that is unchanged since
    its last upload is answered with ``skipped`` without being parsed again. If the client
    closes the connection before the file is extracted, nothing is stored.
    """
    app_settings = effective_settings(request, settings)
    tenant = await require_tenant(request, settings, credentials, ApiScope.INGEST, tenant_id)
    _accept_file(request, app_settings, extractor, tenant)
    path = _query_text(source_path, source_path_text)
    label = _query_text(title, storable_text, single_line_text) if title else None
    target = resolve_ingest_target(
        app_settings,
        tenant,
        collection_id=collection_id,
        collection_name=(
            _query_text(collection_name, single_line_text) if collection_name else None
        ),
        auto_provision=auto_provision,
    )
    if quotas is not None:
        await quotas.check_ingest(tenant, target.collection_id, path)
    data = await read_body(request)
    if not data:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail="The file is empty.")
    receipt = await ingestion_service.ingest_file(
        tenant_id=tenant,
        collection_id=target.collection_id,
        canonical_source_path=path,
        data=data,
        file_name=_file_name(path),
        title=label,
        force=force,
        abandoned=lambda: client_gone(request),
        auto_provision=target.auto_provision,
        tenant_slug=f"tenant-{tenant.hex[:12]}",
        collection_name=target.collection_name,
        embedding_provider_name=app_settings.embedding_provider,
        embedding_model=app_settings.embedding_model,
        vector_dimension=resolve_vector_dimension(app_settings, embedding_provider),
    )
    if quotas is not None and receipt.event_id is not None:
        quotas.record_accepted(tenant)
    return ingest_response(receipt, tenant, target.collection_id)


@router.post(
    "/documents/preview",
    response_model=DocumentPreviewResponse,
    summary="Show what would be extracted from a file, without storing it",
    openapi_extra=_FILE_BODY,
)
async def preview_file(
    request: Request,
    file_name: Annotated[str, Query(min_length=1, max_length=2_048)],
    extractor: _Extractor,
    settings: _SettingsParam,
    credentials: _Credentials,
    kind: Literal["text", "table"] | None = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=0, le=200)] = 20,
) -> DocumentPreviewResponse:
    app_settings = effective_settings(request, settings)
    tenant = await resolve_request_tenant(request, app_settings, credentials, ApiScope.INGEST, None)
    _accept_file(request, app_settings, extractor, tenant)
    name = _file_name(_query_text(file_name, source_path_text))
    preview = await preview_document(
        extractor,
        name,
        await read_body(request),
        tenant_id=tenant,
        abandoned=lambda: client_gone(request),
        chunk_size=app_settings.structure_chunk_chars,
        chunk_overlap=app_settings.structure_chunk_overlap,
    )
    chunks = [_preview_chunk(chunk) for chunk in preview.chunks]
    if kind is not None:
        chunks = [chunk for chunk in chunks if chunk.kind == kind]
    return DocumentPreviewResponse(
        title=preview.title,
        properties=preview.extracted.properties,
        report=preview.extracted.report,
        total_chunks=len(preview.chunks),
        chunks=chunks[offset : offset + limit],
    )


async def _scope(
    request: Request,
    settings: Settings,
    credentials: ApiCredentialService | None,
    tenant_id: UUID | None,
    collection_id: UUID | None,
    collection_name: str | None,
) -> tuple[UUID, UUID]:
    # Reading stored text needs the permission that lets a caller query it.
    tenant = await require_tenant(request, settings, credentials, ApiScope.QUERY, tenant_id)
    name = collection_name or effective_settings(request, settings).qdrant_collection
    return tenant, collection_id or derive_collection_uuid(tenant, name.strip())


_NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, detail="Document not found.")
_Catalog = Annotated[BaseDocumentCatalog, Depends(get_document_catalog)]


@router.get(
    "/documents", response_model=DocumentListResponse, summary="List documents of a collection"
)
async def list_documents(
    request: Request,
    catalog: _Catalog,
    settings: _SettingsParam,
    credentials: _Credentials,
    tenant_id: _TenantParam = None,
    collection_id: UUID | None = None,
    collection_name: _CollectionName = None,
    after: Annotated[str | None, Query(max_length=2_048)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> DocumentListResponse:
    tenant, collection = await _scope(
        request, settings, credentials, tenant_id, collection_id, collection_name
    )
    after = _query_text(after, storable_text) if after else None
    found = await catalog.list_documents(tenant, collection, limit=limit, after=after)
    return DocumentListResponse(
        documents=[_document(document) for document in found],
        next_after=found[-1].source_path if len(found) == limit else None,
    )


@router.get(
    "/documents/{document_id}", response_model=DocumentResponse, summary="Inspect one document"
)
async def get_document(
    document_id: UUID,
    request: Request,
    catalog: _Catalog,
    settings: _SettingsParam,
    credentials: _Credentials,
    tenant_id: _TenantParam = None,
    collection_id: UUID | None = None,
    collection_name: _CollectionName = None,
) -> DocumentResponse:
    tenant, collection = await _scope(
        request, settings, credentials, tenant_id, collection_id, collection_name
    )
    found = await catalog.get_document(tenant, collection, document_id)
    if found is None:
        raise _NOT_FOUND
    return _document(found)


@router.get(
    "/documents/{document_id}/chunks",
    response_model=list[ChunkResponse],
    summary="Read the indexed chunks of a document, for example those an answer cites",
)
async def get_document_chunks(
    document_id: UUID,
    request: Request,
    catalog: _Catalog,
    settings: _SettingsParam,
    credentials: _Credentials,
    tenant_id: _TenantParam = None,
    collection_id: UUID | None = None,
    collection_name: _CollectionName = None,
    chunk_id: UUID | None = None,
    kind: Literal["text", "table"] | None = None,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[ChunkResponse]:
    tenant, collection = await _scope(
        request, settings, credentials, tenant_id, collection_id, collection_name
    )
    chunks = await catalog.list_chunks(
        tenant,
        collection,
        document_id,
        limit=limit,
        offset=offset,
        kind=kind,
        chunk_id=chunk_id,
    )
    if not chunks and await catalog.get_document(tenant, collection, document_id) is None:
        raise _NOT_FOUND
    return [_stored_chunk(chunk) for chunk in chunks]


__all__ = ["FILE_ROUTES", "router"]
