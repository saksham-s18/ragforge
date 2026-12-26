"""Live PostgreSQL + Qdrant tests: uploads under pressure (M2.6).

The API, authentication, extraction processes and storage are the real ones. See
test_m2_4_m2_5_integration.py for what the helpers do.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from typing import Any
from uuid import UUID

import pytest

from ragforge.adapters.embedding_space_registry import QdrantEmbeddingSpaceRegistry
from ragforge.api.dependencies import get_document_extractor
from ragforge.extraction.runner import SubprocessDocumentExtractor
from ragforge.services.outbox_publisher import OutboxPublisher
from tests.document_files import HANDBOOK_HTML, handbook_docx, handbook_pdf
from tests.integration import test_m1_9_operations_integration as m19
from tests.integration.test_m1_2_hardening_integration import TOPIC, _Collector, _Env
from tests.integration.test_m1_9_operations_integration import _Api, _scalar
from tests.integration.test_m2_4_m2_5_integration import _index, _upload, _with_model

env = m19.env
scratch_url = m19.scratch_url

pytestmark = pytest.mark.integration


async def _stored(env: _Env, tenant: UUID) -> dict[str, Any]:
    return {
        table: await _scalar(env, f"SELECT count(*) FROM {table} WHERE tenant_id = :t", t=tenant)  # noqa: S608
        for table in ("documents", "outbox_events", "indexing_jobs")
    }


async def _index_all(env: _Env) -> None:
    """Like ``_index`` for every tenant: that one publishes all events, but delivers one's."""
    events = _Collector()
    outbox = OutboxPublisher(env.uow, events, topic=TOPIC, worker_id="m26")
    while await outbox.publish_once():
        pass
    registry = QdrantEmbeddingSpaceRegistry(env.store._client)
    await env.deliver(events.events, env.worker(space_registry=registry))


async def test_concurrent_tenants_get_their_own_files_or_a_clear_refusal(
    env: _Env, scratch_url: str
) -> None:
    api = _Api(env, scratch_url, extraction_max_per_tenant=3)
    try:
        greedy, calm = await api.tenant(), await api.tenant()
        flood = [
            asyncio.create_task(_upload(api, greedy, f"g/{i}.pdf", handbook_pdf()))
            for i in range(10)
        ]
        await asyncio.sleep(0.3)
        files = {"c.docx": handbook_docx(), "c.html": HANDBOOK_HTML}
        served = [await _upload(api, calm, path, data) for path, data in files.items()]
        assert [response.status_code for response in served] == [202, 202]
        answers = await asyncio.gather(*flood)
        codes = Counter(response.status_code for response in answers)
        assert set(codes) == {202, 429} and codes[202] >= 3, codes
        assert all(r.headers["retry-after"] for r in answers if r.status_code == 429)

        # Exactly what was accepted exists, with its event and job, and belongs to its sender.
        for tenant, count in ((greedy, codes[202]), (calm, 2)):
            assert await _stored(env, tenant) == {
                "documents": count,
                "outbox_events": count,
                "indexing_jobs": count,
            }
        await _index_all(env)
        listed = (await api.call(calm, "GET", "/documents")).json()["documents"]
        assert {d["source_path"] for d in listed} == set(files)
        _with_model(api, "AES-256")
        question = {"question": "How is data encrypted at rest (AES-256)?", "top_k": 20}
        sources = (await api.call(calm, "POST", "/query", json=question)).json()["sources"]
        assert sources and {s["source_path"] for s in sources} <= set(files)
        metrics = api.app.state.metrics
        assert (metrics.extraction_running, metrics.extraction_waiting) == (0, 0)
    finally:
        await api.close()


async def test_a_cancelled_or_failed_upload_leaves_nothing_and_can_be_repeated(
    env: _Env, scratch_url: str
) -> None:
    api = _Api(env, scratch_url)
    nothing = {"documents": 0, "outbox_events": 0, "indexing_jobs": 0}
    try:
        tenant = await api.tenant()
        extractor = get_document_extractor(request=_request(api))
        assert isinstance(extractor, SubprocessDocumentExtractor)
        task = asyncio.create_task(_upload(api, tenant, "a.pdf", handbook_pdf()))
        while not extractor._processes:
            await asyncio.sleep(0.01)
        (process,) = extractor._processes
        task.cancel()
        await asyncio.wait([task])
        assert process.poll() is not None
        assert await _stored(env, tenant) == nothing

        task = asyncio.create_task(_upload(api, tenant, "a.pdf", handbook_pdf()))
        while not extractor._processes:
            await asyncio.sleep(0.01)
        next(iter(extractor._processes)).kill()  # as the kernel or a crash would
        assert (await task).status_code == 422
        assert await _stored(env, tenant) == nothing

        assert (await _upload(api, tenant, "a.pdf", handbook_pdf())).status_code == 202
        assert (await _stored(env, tenant))["documents"] == 1
    finally:
        await api.close()


async def test_switched_off_uploads_keep_documents_and_answers(env: _Env, scratch_url: str) -> None:
    before = _Api(env, scratch_url)
    after = _Api(env, scratch_url, uploads_enabled=False)
    try:
        tenant = await before.tenant()
        after.keys = before.keys
        assert (await _upload(before, tenant, "a.pdf", handbook_pdf())).status_code == 202
        refused = await _upload(after, tenant, "b.pdf", handbook_pdf())
        assert (refused.status_code, refused.json()["detail"]) == (
            503,
            "File uploads are disabled.",
        )
        assert (await after.ingest(tenant, "text.md")).status_code == 202
        await _index(env, tenant)
        _with_model(after, "AES-256")
        question = {"question": "How is data encrypted at rest (AES-256)?", "top_k": 20}
        answer = (await after.call(tenant, "POST", "/query", json=question)).json()
        assert "a.pdf" in {s["source_path"] for s in answer["sources"]}
        assert (await _stored(env, tenant))["documents"] == 2
    finally:
        await before.close()
        await after.close()


def _request(api: _Api) -> Any:
    from fastapi import Request

    return Request({"type": "http", "app": api.app})
