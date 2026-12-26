"""What an upload may cost before, while and after it is received (M2.6)."""

import asyncio
import json
import socket
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from uuid import UUID

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request

from ragforge.api.app import create_app
from ragforge.api.dependencies import (
    get_api_credential_service,
    get_distributed_ingestion_service,
    get_document_extractor,
    get_rag_service,
    get_tenant_quota_guard,
)
from ragforge.api.limits import RequestBodyLimitMiddleware
from ragforge.api.observability import render_prometheus
from ragforge.cli import main as cli_main
from ragforge.core.config import Settings
from ragforge.core.production import production_config_issues
from ragforge.domain.exceptions import ExtractionBusyError
from ragforge.domain.models import RAGResponse
from ragforge.extraction.model import ExtractedDocument
from ragforge.ports.extraction import BaseDocumentExtractor
from tests.unit.test_api_documents import HEADERS_A, PREVIEW, TENANT_A, UPLOAD, RecordingIngestion

FILE = {"source_path": "a.txt", "file_name": "a.txt"}


class Extractor(BaseDocumentExtractor):
    def __init__(self) -> None:
        self.refusal: ExtractionBusyError | None = None
        self.checked: list[UUID | None] = []

    def fingerprint_payload(self) -> dict[str, Any]:
        return {}

    def check_capacity(self, tenant_id: UUID | None = None) -> None:
        self.checked.append(tenant_id)
        if self.refusal is not None:
            raise self.refusal

    async def extract(self, name: str, data: bytes, **context: Any) -> ExtractedDocument:
        raise AssertionError("not expected")


class Answers:
    async def generate_answer(self, *args: Any, **kwargs: Any) -> RAGResponse:
        return RAGResponse(question="?", answer="42", sources=[], provider="stub", model="stub")


def _app(extractor: BaseDocumentExtractor | None = None, **settings: Any) -> FastAPI:
    values = {"tenant_api_keys": {str(TENANT_A): "key-a"}, "max_request_body_bytes": 200_000}
    app = create_app(Settings(_env_file=None, env="test", **(values | settings)))
    app.state.ingestion = RecordingIngestion()
    app.dependency_overrides |= {
        get_distributed_ingestion_service: lambda: app.state.ingestion,
        get_document_extractor: lambda: extractor or app.state.extractor,
        get_api_credential_service: lambda: None,
        get_tenant_quota_guard: lambda: None,
    }
    app.state.extractor = Extractor()
    return app


class Upload:
    """One request at ASGI level, to see what is read and when the answer is sent."""

    def __init__(self, app: Any, path: str = UPLOAD, *, key: str | None = "key-a") -> None:
        self.app = app
        self.read = 0
        self.sent: list[dict[str, Any]] = []
        headers = [(b"x-api-key", key.encode())] if key else []
        self.scope = {
            "type": "http",
            "method": "POST",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"source_path=a.txt&file_name=a.txt",
            "headers": headers,
            "http_version": "1.1",
            "scheme": "http",
            "client": ("127.0.0.1", 1),
            "server": ("test", 80),
        }
        self.gone = asyncio.Event()

    async def run(self, chunks: list[bytes], *, then: str = "end") -> int:
        """``then``: "end" the body, "hang" without an end, or "leave"."""
        pending = iter([(c, i < len(chunks) - 1 or then != "end") for i, c in enumerate(chunks)])

        async def receive() -> dict[str, Any]:
            chunk = next(pending, None)
            if chunk is not None:
                self.read += len(chunk[0])
                return {"type": "http.request", "body": chunk[0], "more_body": chunk[1]}
            if then == "leave":
                return {"type": "http.disconnect"}
            await self.gone.wait()
            return {"type": "http.disconnect"}

        async def send(message: Any) -> None:
            self.sent.append({**message, "read": self.read})

        await self.app(self.scope, receive, send)
        return int(self.sent[0]["status"])

    @property
    def headers(self) -> dict[str, str]:
        return {k.decode(): v.decode() for k, v in self.sent[0]["headers"]}

    @property
    def detail(self) -> str:
        return str(json.loads(self.sent[1]["body"])["detail"])


@pytest.mark.parametrize("path", [UPLOAD, PREVIEW])
async def test_disabled_uploads_are_refused_unread(path: str) -> None:
    app = _app(uploads_enabled=False)
    upload = Upload(app, path)
    assert await upload.run([b"x" * 1000] * 5) == 503
    assert upload.detail == "File uploads are disabled."
    assert upload.sent[1]["read"] == 0  # the whole answer was sent before anything was read
    assert app.state.ingestion.calls == [] and app.state.extractor.checked == []
    # The switch does not answer strangers, and does not replace the check of the key.
    assert await Upload(app, path, key=None).run([b"x"]) == 401
    assert await Upload(app, path, key="wrong").run([b"x"]) == 403
    assert app.state.metrics.uploads_rejected_total == {"disabled": 1}


async def test_disabled_uploads_leave_everything_else_running() -> None:
    app = _app(uploads_enabled=False)

    class Text(RecordingIngestion):
        async def ingest_text_document(self, **kwargs: Any) -> Any:
            return await self.ingest_file(**kwargs)

    app.state.ingestion = Text()
    app.dependency_overrides[get_rag_service] = Answers
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        text = await client.post(
            "/api/v1/ingest", json={"source_path": "a.md", "content": "x"}, headers=HEADERS_A
        )
        assert text.status_code == 202
        answer = await client.post("/api/v1/query", json={"question": "?"}, headers=HEADERS_A)
        assert (answer.status_code, answer.json()["answer"]) == (200, "42")
        ready = (await client.get("/health/ready")).json()
        assert ready["features"]["uploads"] == "disabled"


def test_the_switch_is_an_environment_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings(_env_file=None).uploads_enabled is True
    monkeypatch.setenv("RAGFORGE_UPLOADS_ENABLED", "false")
    assert Settings(_env_file=None).uploads_enabled is False


@pytest.mark.parametrize(
    ("kind", "status", "retry"),
    [
        ("busy", 503, "10"),
        ("queue_timeout", 503, "30"),
        ("unavailable", 503, "60"),
        ("tenant_busy", 429, "10"),
    ],
)
async def test_without_capacity_a_file_is_refused_unread(
    kind: str, status: int, retry: str
) -> None:
    app = _app()
    app.state.extractor.refusal = ExtractionBusyError("Later.", kind=kind)
    upload = Upload(app)
    assert await upload.run([b"x" * 1000]) == status
    assert (upload.headers["retry-after"], upload.sent[1]["read"]) == (retry, 0)
    assert app.state.extractor.checked == [TENANT_A]


async def test_oversized_files_are_refused_as_early_as_possible() -> None:
    app = _app(extraction_max_file_bytes=2_000)
    announced = Upload(app)
    announced.scope["headers"].append((b"content-length", b"3000"))  # type: ignore[attr-defined]
    assert await announced.run([b"x" * 3000]) == 413
    assert announced.sent[1]["read"] == 0
    # Not announced: received up to the limit of a request, then no further.
    silent = Upload(app)
    assert await silent.run([b"x" * 50_000] * 40, then="hang") == 413
    assert silent.sent[1]["read"] == 250_000
    assert silent.read < 700_000  # the rest is discarded within bounds
    assert silent.headers["connection"] == "close"
    assert app.state.ingestion.calls == []
    assert app.state.metrics.uploads_rejected_total == {"too_large": 2}


async def test_a_slow_upload_ends_and_returns_its_memory() -> None:
    app = _app(request_body_timeout_seconds=0.1)
    slow = Upload(app)
    started = time.perf_counter()
    assert await slow.run([b"x" * 100_000], then="hang") == 408
    assert time.perf_counter() - started < 2
    left = Upload(app)
    assert await left.run([b"x" * 100_000], then="leave") == 499
    assert app.state.ingestion.calls == []
    # Eight large bodies fit; nothing of the two above still counts.
    results = await asyncio.gather(*(Upload(app).run([b"x" * 190_000]) for _ in range(8)))
    assert results == [202] * 8


async def test_large_uploads_share_a_memory_budget() -> None:
    release = asyncio.Event()

    async def handler(scope: Any, receive: Any, send: Any) -> None:
        while (await receive()).get("more_body"):
            pass
        await release.wait()
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    refused: list[str] = []
    app = RequestBodyLimitMiddleware(
        handler,
        max_bytes=100_000,
        timeout_seconds=5,
        streamed_paths=[UPLOAD],
        on_reject=refused.append,
    )

    async def one() -> int:
        try:
            return await Upload(app).run([b"x" * 100_000])
        except Exception as exc:  # the framework turns it into the answer
            return int(exc.status_code)  # type: ignore[attr-defined]

    tasks = [asyncio.create_task(one()) for _ in range(12)]
    await asyncio.sleep(0.05)
    release.set()
    assert sorted(await asyncio.gather(*tasks)) == [204] * 8 + [503] * 4
    assert refused == ["body_budget"] * 4
    assert app._large_bytes == 0


async def test_a_client_that_leaves_is_noticed_during_extraction() -> None:
    app = _app()
    noticed = asyncio.Event()

    class Slow(RecordingIngestion):
        async def ingest_file(self, **kwargs: Any) -> Any:
            await kwargs["abandoned"]()
            noticed.set()
            return await super().ingest_file(**kwargs)

    app.state.ingestion = Slow()
    upload = Upload(app)
    task = asyncio.create_task(upload.run([b"text"]))
    await asyncio.sleep(0.05)
    assert not noticed.is_set()
    upload.gone.set()
    await asyncio.wait_for(task, 2)
    assert noticed.is_set()


# --------------------------------------------------------------------------------------
# Over a real connection
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def server() -> Iterator[int]:
    app = _app(uploads_enabled=False, max_request_body_bytes=3_000_000)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", lifespan="off")
    instance = uvicorn.Server(config)
    thread = threading.Thread(target=instance.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not instance.started:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    yield port
    instance.should_exit = True
    thread.join(10)


def _request(port: int, length: int, *extra: str) -> socket.socket:
    connection = socket.create_connection(("127.0.0.1", port), timeout=10)
    lines = [
        f"POST {UPLOAD}?source_path=a.txt HTTP/1.1",
        "Host: x",
        "X-API-Key: key-a",
        f"Content-Length: {length}",
        *extra,
    ]
    connection.sendall("\r\n".join([*lines, "", ""]).encode())
    return connection


@pytest.mark.parametrize(("size", "status"), [(2_500_000, 503), (4_000_000, 413)])
def test_clients_that_send_everything_first_still_get_the_answer(
    server: int, size: int, status: int
) -> None:
    """Closing at once would reset the connection and hide the reason."""
    for _ in range(3):
        response = httpx.post(
            f"http://127.0.0.1:{server}{UPLOAD}",
            params=FILE,
            content=b"x" * size,
            headers=HEADERS_A,
        )
        assert response.status_code == status


def test_clients_that_ask_first_send_nothing(server: int) -> None:
    with _request(server, 2_500_000, "Expect: 100-continue") as connection:
        started = time.perf_counter()
        answer = connection.recv(65_536)
        assert answer.startswith(b"HTTP/1.1 503") and b"100 Continue" not in answer
        assert time.perf_counter() - started < 2


# --------------------------------------------------------------------------------------
# What operators see
# --------------------------------------------------------------------------------------


async def _features(app: FastAPI) -> dict[str, str]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        features = (await client.get("/health/ready")).json()["features"]
    assert isinstance(features, dict)
    return features


async def test_readiness_names_what_is_limited() -> None:
    app = _app(llm_fallback_provider="openai", openai_api_key=None)
    metrics = app.state.metrics
    assert await _features(app) == {"uploads": "enabled", "llm_fallback": "not_configured"}
    for slots, memory, expected in (
        (2, 192, "enabled"),
        (1, 192, "limited"),
        (2, 150, "limited"),
        (0, 192, "unavailable"),
    ):
        metrics.set_extraction_plan(slots, memory * 1024 * 1024)
        assert (await _features(app))["uploads"] == expected
    app = _app(llm_fallback_provider="openai", openai_api_key="sk-test")
    assert (await _features(app))["llm_fallback"] == "enabled"
    app.state.metrics.set_llm_fallback_available(False)
    assert (await _features(app))["llm_fallback"] == "refused"


async def test_metrics_show_load_limits_and_refusals_without_tenants() -> None:
    app = _app(uploads_enabled=False)
    await Upload(app).run([b"x"])
    metrics = app.state.metrics
    metrics.set_extraction_plan(2, 192 * 1024 * 1024)
    metrics.set_extraction_load(1, 3)
    metrics.observe_extraction(1.5, "memory", 5_000)
    metrics.observe_operation("generation", 1, outcome="auth_failed", provider="openai", model="m")
    text = render_prometheus(metrics, None)
    for line in (
        "ragforge_extraction_running 1",
        "ragforge_extraction_waiting 3",
        "ragforge_extraction_slots 2",
        "ragforge_extraction_peak_memory_bytes 5000",
        'ragforge_extractions_total{outcome="memory"} 1',
        'ragforge_uploads_rejected_total{reason="disabled"} 1',
        'ragforge_model_calls_total{provider="openai",model="m",outcome="auth_failed"} 1',
    ):
        assert line in text.splitlines()
    assert str(TENANT_A) not in text and "a.txt" not in text


def test_configuration_check_explains_memory_and_fallback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = Settings(_env_file=None, llm_fallback_provider="openai", openai_api_key=None)
    (issue,) = [i for i in production_config_issues(settings, "api") if "fallback" in i.message]
    assert (issue.setting, issue.severity) == ("OPENAI_API_KEY", "warning")
    small = Settings(_env_file=None, ocr_enabled=True)
    assert any("text recognition" in i.message for i in production_config_issues(small, "api"))
    monkeypatch.setattr("ragforge.cli_ops.get_settings", lambda: settings)
    cli_main(["config", "check", "--role", "api"])
    assert "a container memory limit of 1024 MB: 640 for the service" in capsys.readouterr().out


def test_simultaneous_first_requests_share_one_extractor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dependencies run in parallel threads; an extractor for each would multiply the limits."""

    def slow_build(*args: Any, **kwargs: Any) -> Extractor:
        time.sleep(0.05)
        return Extractor()

    monkeypatch.setattr("ragforge.api.dependencies.build_extractor", slow_build)
    app = create_app(Settings(_env_file=None, env="test"))
    request = Request({"type": "http", "app": app})
    with ThreadPoolExecutor(8) as pool:
        futures = [pool.submit(get_document_extractor, None, request) for _ in range(8)]
        assert len({id(future.result()) for future in futures}) == 1
