"""File upload, preview and inspection endpoints and the documents command (M2.4)."""

import json
import os
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from ragforge.api.app import create_app
from ragforge.api.dependencies import (
    get_api_credential_service,
    get_distributed_ingestion_service,
    get_document_catalog,
    get_document_extractor,
    get_tenant_quota_guard,
)
from ragforge.cli import main as cli_main
from ragforge.core.config import Settings, get_settings
from ragforge.domain.exceptions import (
    DocumentExtractionError,
    DocumentTooLargeError,
    ExtractionBusyError,
    ExtractionTimeoutError,
)
from ragforge.extraction.formats import detect_format, extract
from ragforge.extraction.model import ExtractedDocument, ExtractionFailure, ExtractionLimits
from ragforge.extraction.runner import build_extractor
from ragforge.ports.catalog import BaseDocumentCatalog, ChunkView, DocumentSummary
from ragforge.ports.extraction import BaseDocumentExtractor
from ragforge.services.distributed_ingestion import (
    DistributedIngestReceipt,
    derive_collection_uuid,
)
from tests.document_files import (
    HANDBOOK_HTML,
    docx_with_empty_runs,
    handbook_docx,
    handbook_pdf,
)

TENANT_A = UUID(int=0xA)
TENANT_B = UUID(int=0xB)
HEADERS_A = {"X-API-Key": "key-a"}
HEADERS_B = {"X-API-Key": "key-b"}


class InProcessExtractor(BaseDocumentExtractor):
    """The real parsers without a process per call."""

    def fingerprint_payload(self) -> dict[str, Any]:
        return {"version": 1}

    async def extract(self, name: str, data: bytes, **context: Any) -> ExtractedDocument:
        try:
            return extract(data, detect_format(name, data), ExtractionLimits())
        except ExtractionFailure as exc:
            raise DocumentExtractionError(exc.message, kind=exc.kind) from exc


class RecordingIngestion:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.error: Exception | None = None

    async def ingest_file(self, **kwargs: Any) -> DistributedIngestReceipt:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return DistributedIngestReceipt(
            job_id=uuid4(),
            document_id=uuid4(),
            version_id=uuid4(),
            collection_generation=1,
            document_generation=1,
            event_id=uuid4(),
            correlation_id=uuid4(),
            status="pending",
            chunk_count=3,
        )


class TenantCatalog(BaseDocumentCatalog):
    """Holds one document of tenant A; everything else is empty."""

    document_id = UUID(int=7)

    def __init__(self, settings: Settings) -> None:
        self._owner = (TENANT_A, derive_collection_uuid(TENANT_A, settings.qdrant_collection))

    def _summary(self) -> DocumentSummary:
        from datetime import UTC, datetime

        now = datetime.now(UTC)
        return DocumentSummary(
            self.document_id, "a.pdf", "A", "application/pdf", "active", True, 1, now, now
        )

    async def list_documents(
        self, tenant_id: UUID, collection_id: UUID, *, limit: int, after: str | None = None
    ) -> list[DocumentSummary]:
        return [self._summary()] if (tenant_id, collection_id) == self._owner and not after else []

    async def get_document(
        self, tenant_id: UUID, collection_id: UUID, document_id: UUID
    ) -> DocumentSummary | None:
        found = (tenant_id, collection_id, document_id) == (*self._owner, self.document_id)
        return self._summary() if found else None

    async def list_chunks(
        self,
        tenant_id: UUID,
        collection_id: UUID,
        document_id: UUID,
        *,
        limit: int,
        offset: int = 0,
        kind: str | None = None,
        chunk_id: UUID | None = None,
    ) -> list[ChunkView]:
        if await self.get_document(tenant_id, collection_id, document_id) is None:
            return []
        extra = {"section_path": ["Billing"], "kind": "table", "table": {"columns": ["a"]}}
        return [ChunkView(UUID(int=9), 0, "text", 1, 2, "Billing", extra)]


@pytest.fixture
def ingestion() -> RecordingIngestion:
    return RecordingIngestion()


@pytest.fixture
def client(ingestion: RecordingIngestion) -> TestClient:
    settings = Settings(
        _env_file=None,
        env="test",
        tenant_api_keys={str(TENANT_A): "key-a", str(TENANT_B): "key-b"},
        max_request_body_bytes=200_000,
    )
    app = create_app(settings)
    app.dependency_overrides |= {
        get_distributed_ingestion_service: lambda: ingestion,
        get_document_extractor: InProcessExtractor,
        get_document_catalog: lambda: TenantCatalog(settings),
        get_api_credential_service: lambda: None,
        get_tenant_quota_guard: lambda: None,
    }
    return TestClient(app)


UPLOAD = "/api/v1/ingest/files"
PREVIEW = "/api/v1/documents/preview"


def test_upload_goes_to_the_tenant_of_the_key(
    client: TestClient, ingestion: RecordingIngestion
) -> None:
    data = handbook_pdf()
    response = client.post(
        UPLOAD, params={"source_path": "docs/handbook.pdf"}, content=data, headers=HEADERS_A
    )
    assert response.status_code == 202
    assert response.json()["chunk_count"] == 3
    (call,) = ingestion.calls
    assert call["tenant_id"] == TENANT_A
    assert call["collection_id"] == derive_collection_uuid(TENANT_A, "ragforge_chunks")
    assert (call["data"], call["file_name"]) == (data, "handbook.pdf")
    assert call["auto_provision"] is True


def test_upload_needs_a_key_and_cannot_name_another_tenant(
    client: TestClient, ingestion: RecordingIngestion
) -> None:
    params = {"source_path": "a.txt"}
    assert client.post(UPLOAD, params=params, content=b"x").status_code == 401
    foreign = {**params, "tenant_id": str(TENANT_B)}
    assert client.post(UPLOAD, params=foreign, content=b"x", headers=HEADERS_A).status_code == 403
    # A collection id chosen by the caller is never created.
    chosen = {**params, "collection_id": str(uuid4())}
    assert client.post(UPLOAD, params=chosen, content=b"x", headers=HEADERS_A).status_code == 202
    assert [call["auto_provision"] for call in ingestion.calls] == [False]


@pytest.mark.parametrize("path", ["javascript:alert(1).pdf", "a\nb.pdf", " "])
def test_upload_refuses_unsafe_source_paths(
    client: TestClient, ingestion: RecordingIngestion, path: str
) -> None:
    response = client.post(UPLOAD, params={"source_path": path}, content=b"x", headers=HEADERS_A)
    assert response.status_code == 422
    assert ingestion.calls == []


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (DocumentExtractionError("Unsupported file type.", kind="unsupported"), 415),
        (DocumentExtractionError("Too many pages.", kind="too_large"), 413),
        (DocumentTooLargeError("The document needs too much memory.", kind="memory"), 413),
        (DocumentExtractionError("Protected by a password.", kind="encrypted"), 422),
        (ExtractionTimeoutError("Took too long."), 422),
        (ExtractionBusyError("Busy."), 503),
    ],
)
def test_extraction_errors_tell_the_sender_what_is_wrong(
    client: TestClient, ingestion: RecordingIngestion, error: Exception, status: int
) -> None:
    ingestion.error = error
    response = client.post(UPLOAD, params={"source_path": "a.pdf"}, content=b"x", headers=HEADERS_A)
    assert (response.status_code, response.json()["detail"]) == (status, str(error))


def test_empty_and_oversized_uploads(client: TestClient, ingestion: RecordingIngestion) -> None:
    params = {"source_path": "a.pdf"}
    assert client.post(UPLOAD, params=params, headers=HEADERS_A).status_code == 422
    big = client.post(UPLOAD, params=params, content=b"x" * 200_001, headers=HEADERS_A)
    assert big.status_code == 413
    assert ingestion.calls == []


def test_preview_shows_structure_without_storing(
    client: TestClient, ingestion: RecordingIngestion
) -> None:
    response = client.post(
        PREVIEW, params={"file_name": "handbook.pdf"}, content=handbook_pdf(), headers=HEADERS_A
    )
    body = response.json()
    assert (response.status_code, body["title"]) == (200, "Acme Handbook")
    assert (body["report"]["pages"], body["report"]["tables"]) == (4, 1)
    assert body["total_chunks"] == len(body["chunks"])
    tables = client.post(
        PREVIEW,
        params={"file_name": "handbook.pdf", "kind": "table"},
        content=handbook_pdf(),
        headers=HEADERS_A,
    ).json()["chunks"]
    assert [(t["page"], t["table"]["columns"][0]) for t in tables] == [(2, "Plan")]
    assert ingestion.calls == []


def test_preview_needs_a_key_and_reports_bad_files(client: TestClient) -> None:
    assert client.post(PREVIEW, params={"file_name": "a.txt"}, content=b"x").status_code == 401
    wrong = client.post(PREVIEW, params={"file_name": "a.pdf"}, content=b"x", headers=HEADERS_A)
    assert wrong.status_code == 415


@pytest.mark.skipif(os.name == "nt", reason="kernel limits exist on POSIX only")
def test_docx_beyond_the_memory_limit_is_too_large_not_unreadable(client: TestClient) -> None:
    extractor = build_extractor(Settings(_env_file=None))  # separate process, production limit
    client.app.dependency_overrides[get_document_extractor] = lambda: extractor  # type: ignore[attr-defined]
    answers = [
        client.post(PREVIEW, params={"file_name": "a.docx"}, content=content, headers=HEADERS_A)
        for content in (
            docx_with_empty_runs(12_000_000),
            b"PK\x03\x04 broken",
            handbook_docx(),
        )
    ]
    assert [answer.status_code for answer in answers] == [413, 422, 200]
    assert answers[0].json()["detail"] == "The document needs too much memory."
    assert answers[1].json()["detail"] == "The file is not a readable DOCX document."


def test_stored_documents_are_visible_to_their_tenant_only(client: TestClient) -> None:
    base = "/api/v1/documents"
    one = f"{base}/{TenantCatalog.document_id}"
    assert [d["title"] for d in client.get(base, headers=HEADERS_A).json()["documents"]] == ["A"]
    assert client.get(one, headers=HEADERS_A).json()["searchable"] is True
    (chunk,) = client.get(f"{one}/chunks", headers=HEADERS_A).json()
    assert (chunk["page"], chunk["section_path"], chunk["kind"]) == (2, ["Billing"], "table")

    owner = str(derive_collection_uuid(TENANT_A, "ragforge_chunks"))
    for params in ({}, {"collection_id": owner}):
        assert client.get(base, headers=HEADERS_B, params=params).json()["documents"] == []
        assert client.get(one, headers=HEADERS_B, params=params).status_code == 404
        assert client.get(f"{one}/chunks", headers=HEADERS_B, params=params).status_code == 404
    stolen = {"tenant_id": str(TENANT_A)}
    assert client.get(one, headers=HEADERS_B, params=stolen).status_code == 403
    assert client.get(base).status_code == 401


def test_documents_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(_env_file=None, env="test", log_level="ERROR")
    monkeypatch.setattr("ragforge.cli_documents.get_settings", lambda: settings)
    monkeypatch.setattr("ragforge.cli_documents.build_extractor", lambda _: InProcessExtractor())
    page = tmp_path / "faq.html"
    page.write_bytes(HANDBOOK_HTML)
    assert cli_main(["documents", "inspect", str(page)]) == 0
    assert "2 headings" in capsys.readouterr().out
    assert cli_main(["documents", "tables", str(page), "--json"]) == 0
    (table,) = json.loads(capsys.readouterr().out)
    assert table["table"]["columns"] == ["Priority", "Hours"]
    assert cli_main(["documents", "chunks", str(page)]) == 0
    assert "Questions > Opening hours" in capsys.readouterr().out
    assert cli_main(["documents", "text", str(tmp_path / "missing.pdf")]) == 1
    get_settings.cache_clear()
