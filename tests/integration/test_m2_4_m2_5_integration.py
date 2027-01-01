"""Live PostgreSQL + Qdrant tests: files to cited answers (M2.4) and usage statistics (M2.5).

Every test has a database and a Qdrant collection of its own. The API, authentication,
extraction process, storage, indexing worker and retrieval are the real ones; only the
language model is replaced, and events are handed to the worker without Kafka.
"""

from __future__ import annotations

import asyncio
import json
import re
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import pytest
from alembic import command
from fastapi import Request
from sqlalchemy import text

from ragforge.adapters.embedding_space_registry import QdrantEmbeddingSpaceRegistry
from ragforge.adapters.postgres import PostgresUsageStore, create_postgres_engine
from ragforge.api.dependencies import (
    get_fallback_llm_provider,
    get_primary_llm_provider,
    start_usage_recorder,
)
from ragforge.cli import build_parser
from ragforge.cli_ops import execute_ops_command
from ragforge.cli_usage import execute_usage_command
from ragforge.core.config import Settings
from ragforge.core.metrics import PipelineMetrics
from ragforge.core.pricing import LLMPrice
from ragforge.domain.enums import ApiScope
from ragforge.domain.models import GenerationRequest, GenerationResponse, LLMUsage
from ragforge.domain.usage import UsageCounters, UsageKey
from ragforge.ports.llm import BaseLLMProvider
from ragforge.services.api_credentials import ApiCredentialService
from ragforge.services.distributed_ingestion import derive_collection_uuid
from ragforge.services.usage import UsageRecorder
from tests.document_files import handbook_docx, handbook_pdf
from tests.integration import test_m1_9_operations_integration as m19
from tests.integration.test_m1_2_hardening_integration import DIM, _Env
from tests.integration.test_m1_9_operations_integration import _alembic, _Api, _scalar

env = m19.env
scratch_url = m19.scratch_url

pytestmark = pytest.mark.integration

HOUR = datetime(2026, 12, 20, 10, tzinfo=UTC)


class QuotingModel(BaseLLMProvider):
    """Answers with the first sentence of the document that contains ``word``."""

    model = "fake"

    def __init__(self, word: str) -> None:
        self.word = word
        self.prompts: list[str] = []

    @property
    def provider_name(self) -> str:
        return "groq"

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.prompts.append(request.prompt)
        reply = (
            "I do not have sufficient information in the provided documents to answer this "
            "question.\nSTATUS: insufficient"
        )
        for number, body in re.findall(
            r"\[Document (\d+)\].*?BEGIN \w+\n(.*?)\nEND", request.prompt, re.S
        ):
            line = next((x for x in body.splitlines() if self.word in x), None)
            if line is not None:
                reply = f"{line.strip().rstrip('.')} [{number}].\nSTATUS: answered"
                break
        usage = LLMUsage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100)
        return GenerationResponse(text=reply, provider="groq", model="fake", usage=usage)


def _with_model(api: _Api, word: str) -> QuotingModel:
    model = QuotingModel(word)
    api.app.dependency_overrides[get_primary_llm_provider] = lambda: model
    api.app.dependency_overrides[get_fallback_llm_provider] = lambda: None
    return model


async def _index(env: _Env, tenant: UUID, metrics: PipelineMetrics | None = None) -> None:
    """Hand the tenant's events to a worker that knows the collections' embedding spaces."""
    registry = QdrantEmbeddingSpaceRegistry(env.store._client)
    worker = env.worker(metrics=metrics, space_registry=registry)
    await env.deliver(await env.publish(tenant), worker)
    assert await _scalar(env, "SELECT count(*) FROM outbox_events WHERE status='dead_letter'") == 0


async def _upload(api: _Api, tenant: UUID, path: str, data: bytes, **params: Any) -> Any:
    return await api.call(
        tenant, "POST", "/ingest/files", params={"source_path": path, **params}, content=data
    )


# --- files ----------------------------------------------------------------------------------


async def test_file_to_cited_answer_for_its_tenant_only(env: _Env, scratch_url: str) -> None:
    api = _Api(env, scratch_url, rag_prompt_version="2")
    try:
        owner, other = await api.tenant(), await api.tenant()
        accepted = await _upload(api, owner, "docs/handbook.pdf", handbook_pdf())
        assert accepted.status_code == 202, accepted.text
        document = accepted.json()["document_id"]
        await _index(env, owner)

        listed = (await api.call(owner, "GET", "/documents")).json()["documents"]
        assert [(d["source_path"], d["title"], d["searchable"]) for d in listed] == [
            ("docs/handbook.pdf", "Acme Handbook", True)
        ]
        tables = await api.call(
            owner, "GET", f"/documents/{document}/chunks", params={"kind": "table"}
        )
        (table,) = tables.json()
        assert table["page"] == 2 and "$29" in table["content"]

        model = _with_model(api, "AES-256")
        question = {"question": "How is data encrypted at rest (AES-256)?", "top_k": 5}
        answer = (await api.call(owner, "POST", "/query", json=question)).json()
        assert answer["status"] == "answered", answer
        (citation,) = answer["citations"]
        assert (citation["document_id"], citation["page_number"]) == (document, 3)
        assert citation["document_title"] == "Acme Handbook"
        assert answer["claims"][0]["status"] == "supported"
        cited = await api.call(
            owner, "GET", f"/documents/{document}/chunks", params={"chunk_id": citation["chunk_id"]}
        )
        assert "AES-256" in cited.json()[0]["content"]

        # The other tenant finds only its own document.
        assert (await api.call(other, "POST", "/query", json=question)).status_code == 404
        assert (await api.call(other, "GET", "/documents")).json()["documents"] == []
        await api.ingest(other, "lunch.md", content="Lunch is served at noon.")
        await _index(env, other)
        foreign = (await api.call(other, "POST", "/query", json=question)).json()
        assert foreign["status"] == "insufficient" and foreign["citations"] == []
        assert "Lunch" in model.prompts[-1] and "Acme" not in model.prompts[-1]
        owned = str(derive_collection_uuid(owner, env.store.collection_name))
        for path in (f"/documents/{document}", f"/documents/{document}/chunks"):
            for params in ({}, {"collection_id": owned}):
                assert (await api.call(other, "GET", path, params=params)).status_code == 404
        named = await api.call(
            other, "GET", "/documents", params={"tenant_id": str(owner), "collection_id": owned}
        )
        assert named.status_code == 403
    finally:
        await api.close()


async def test_files_are_reprocessed_only_when_needed(env: _Env, scratch_url: str) -> None:
    api = _Api(env, scratch_url)
    try:
        tenant = await api.tenant()
        data = handbook_pdf()
        first = (await _upload(api, tenant, "h.pdf", data)).json()
        await _index(env, tenant)
        ids = await _scalar(
            env, "SELECT string_agg(id::text, ',' ORDER BY chunk_index) FROM chunks"
        )

        # Also right after the collection was created and bound to its embedding space.
        same = (await _upload(api, tenant, "h.pdf", data)).json()
        assert same["status"] == "skipped" and same["event_id"] is None
        assert await _scalar(env, "SELECT count(*) FROM document_versions") == 1

        # Other chunk settings change the result, so an unchanged file is processed again.
        smaller = _Api(env, scratch_url, structure_chunk_chars=300, structure_chunk_overlap=0)
        smaller.keys = api.keys
        try:
            again = (await _upload(smaller, tenant, "h.pdf", data)).json()
        finally:
            await smaller.close()
        assert again["status"] != "skipped"
        assert again["document_id"] == first["document_id"]
        forced = (await _upload(api, tenant, "h.pdf", data, force=True)).json()
        assert forced["document_generation"] == again["document_generation"] + 1

        # The same bytes in the same generation always give the same identifiers.
        assert ids.count(",") + 1 == first["chunk_count"]
        broken = await _upload(api, tenant, "h.pdf", b"%PDF-1.7 broken")
        assert broken.status_code == 422
        await _index(env, tenant)
        points = await env.points(tenant, UUID(first["collection_id"]))
        assert len(points) == first["chunk_count"], "a broken upload leaves the document as it was"
    finally:
        await api.close()


async def test_extracted_structure_survives_a_collection_migration(
    env: _Env, scratch_url: str
) -> None:
    api = _Api(env, scratch_url)
    try:
        tenant = await api.tenant()
        receipt = (await _upload(api, tenant, "h.docx", handbook_docx())).json()
        await _index(env, tenant)
        collection = UUID(receipt["collection_id"])
        path = f"/documents/{receipt['document_id']}/chunks"
        before = (await api.call(tenant, "GET", path)).json()
        await env.ingest.start_collection_migration(
            tenant_id=tenant,
            collection_id=collection,
            target_embedding_provider="deterministic",
            target_embedding_model=await _scalar(env, "SELECT model FROM embedding_spaces"),
            target_vector_dimension=DIM,
        )
        await _index(env, tenant)
        assert await env.ingest.finalize_collection_migration(
            tenant_id=tenant, collection_id=collection, expected_generation=1, target_generation=2
        )
        await _index(env, tenant)
        after = (await api.call(tenant, "GET", path)).json()
        assert [{**c, "id": None} for c in after] == [{**c, "id": None} for c in before]
        assert any(chunk["kind"] == "table" for chunk in after)
        unchanged = (await _upload(api, tenant, "h.docx", handbook_docx())).json()
        assert unchanged["status"] == "skipped", "the migrated version still knows its file"
    finally:
        await api.close()


# --- usage ----------------------------------------------------------------------------------


async def test_requests_tokens_and_indexing_are_counted_per_tenant(
    env: _Env, scratch_url: str
) -> None:
    api = _Api(
        env,
        scratch_url,
        rag_prompt_version="2",
        llm_prices={"groq/fake": LLMPrice(input=1.0, output=2.0)},
    )
    recorder = start_usage_recorder(Request({"type": "http", "app": api.app}))
    assert recorder is not None
    store = PostgresUsageStore(env.session_factory)
    worker_metrics = PipelineMetrics()
    worker_usage = UsageRecorder(store, worker_metrics)
    try:
        a, b = await api.tenant(), await api.tenant()
        _with_model(api, "AES-256")
        trace = str(uuid4())
        uploaded = await api.http.post(
            "/api/v1/ingest/files",
            params={"source_path": "h.pdf"},
            content=handbook_pdf(),
            headers={"X-API-Key": api.keys[a], "X-Request-ID": trace},
        )
        assert uploaded.json()["correlation_id"] == trace == uploaded.headers["x-request-id"]
        await _index(env, a, worker_metrics)
        await api.ingest(b, "b.md", content="Lunch is served at noon.")
        await _index(env, b, worker_metrics)
        for tenant, times in ((a, 3), (b, 1)):
            for _ in range(times):
                body = {"question": "Is data encrypted with AES-256?"}
                assert (await api.call(tenant, "POST", "/query", json=body)).status_code == 200
        await recorder.flush()
        await worker_usage.flush()

        async def usage(tenant: UUID, **params: Any) -> dict[str, Any]:
            response = await api.call(tenant, "GET", "/usage", params=params)
            assert response.status_code == 200, response.text
            assert response.json()["tenant_id"] == str(tenant)
            return {row["operation"]: row for row in response.json()["rows"]}

        of_a, of_b = await usage(a), await usage(b)
        assert (of_a["query"]["count"], of_b["query"]["count"]) == (3, 1)
        assert of_a["ingest"]["count"] == of_b["ingest"]["count"] == 1
        assert of_a["extraction"]["count"] == 1 and "extraction" not in of_b
        assert of_a["indexing"]["items"] == uploaded.json()["chunk_count"]
        assert of_a["embedding"]["items"] == uploaded.json()["chunk_count"]
        generation = of_a["generation"]
        assert (generation["input_tokens"], generation["output_tokens"]) == (3000, 300)
        assert generation["estimated_cost_usd"] == pytest.approx(3 * (1000 + 200) / 1e6)
        assert of_b["generation"]["input_tokens"] == 1000
        assert of_a["query"]["latency_ms"]["p95"] >= of_a["query"]["latency_ms"]["p50"] > 0

        answers = await api.call(
            b, "GET", "/usage", params={"operation": "answer", "group_by": "outcome"}
        )
        assert [(r["outcome"], r["count"]) for r in answers.json()["rows"]] == [("insufficient", 1)]
        keys = (await api.call(a, "GET", "/usage", params={"group_by": "key_id"})).json()["rows"]
        assert {row["key_id"] for row in keys} == {"", api.keys[a].split("_")[1]}

        state = (await api.call(a, "GET", "/usage/pipeline")).json()
        assert (state["documents"], state["documents_searchable"]) == (1, 1)
        assert state["chunks"] == state["chunks_indexed_24h"] == uploaded.json()["chunk_count"]
        assert state["last_indexed_at"] is not None and state["jobs_pending"] == 0
        assert (await api.call(b, "GET", "/usage/pipeline")).json()["chunks"] == 1

        # Nothing that identifies content or a secret is stored.
        stored = await _scalar(env, "SELECT string_agg(u::text, '|') FROM usage_rollups u")
        assert "AES" not in stored and "h.pdf" not in stored
        assert api.keys[a].split("_")[2] not in stored
    finally:
        await recorder.close()
        await api.close()


async def test_reading_usage_needs_its_scope(env: _Env, scratch_url: str) -> None:
    api = _Api(env, scratch_url)
    try:
        tenant = await api.tenant()
        for scopes, expected in (([ApiScope.QUERY], 403), ([ApiScope.USAGE_READ], 200)):
            created = await ApiCredentialService(env.uow).create(
                tenant_id=tenant, name="k", scopes=scopes, actor="test"
            )
            api.keys[tenant] = created.api_key.get_secret_value()
            for path in ("/usage", "/usage/pipeline"):
                assert (await api.call(tenant, "GET", path)).status_code == expected
        _with_model(api, "x")
        denied = await api.call(tenant, "POST", "/query", json={"question": "q"})
        assert denied.status_code == 403, "usage:read opens nothing else"
    finally:
        await api.close()


async def test_the_daily_budget_ends_answers_and_survives_a_restart(
    env: _Env, scratch_url: str
) -> None:
    prices = {"groq/fake": LLMPrice(input=0.0, output=1000.0)}  # a tenth of a cent per token
    options = {"llm_prices": prices, "llm_model": "fake", "llm_max_tokens": 100}
    body = {"question": "Is data encrypted?"}

    async def started(**limits: float) -> tuple[_Api, UsageRecorder]:
        api = _Api(env, scratch_url, **options, **limits)
        recorder = start_usage_recorder(Request({"type": "http", "app": api.app}))
        assert recorder is not None
        return api, recorder

    first, recorder = await started(llm_daily_budget_usd=0.45)
    try:
        a, b = await first.tenant(), await first.tenant()
        model = _with_model(first, "AES-256")
        for tenant in (a, b):
            await first.ingest(tenant, "a.md", content="Data is encrypted with AES-256.")
            await _index(env, tenant)
        for _ in range(20):
            answer = await first.call(a, "POST", "/query", json=body)
            if answer.status_code != 200:
                break
        assert answer.status_code == 503, answer.text
        assert 0 < int(answer.headers["Retry-After"]) <= 86400
        asked = len(model.prompts)
        assert asked > 0
        # For everybody, and without asking the model again.
        assert (await first.call(b, "POST", "/query", json=body)).status_code == 503
        assert len(model.prompts) == asked
        spent = PostgresUsageStore(env.session_factory)
        midnight = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        await recorder.flush()
        total = await spent.cost_since(midnight, None)
        assert 0 < total <= 450_000_000
        assert await spent.cost_since(midnight, a) == total
        assert await spent.cost_since(midnight, b) == 0
    finally:
        await recorder.close()
        await first.close()

    # Another process, or the same after a restart; now with a limit per tenant.
    second, recorder = await started(tenant_llm_daily_budget_usd=0.45)
    try:
        second.keys.update(first.keys)
        _with_model(second, "AES-256")
        assert (await second.call(a, "POST", "/query", json=body)).status_code == 429
        assert (await second.call(b, "POST", "/query", json=body)).status_code == 200
    finally:
        await recorder.close()
        await second.close()


def _counters(count: int, seconds: float = 0.1) -> UsageCounters:
    counters = UsageCounters()
    for _ in range(count):
        counters.observe(seconds, items=2, input_tokens=5, cost_nano_usd=7)
    return counters


async def test_concurrent_processes_add_up_exactly(env: _Env) -> None:
    store = PostgresUsageStore(env.session_factory)
    tenants = [uuid4() for _ in range(3)]
    batch = {
        UsageKey(tenant, HOUR, operation): _counters(1)
        for tenant in tenants
        for operation in ("query", "retrieval", "generation")
    }
    # Different orders would deadlock if the rows were not sorted.
    batches = [batch if n % 2 else dict(reversed(batch.items())) for n in range(40)]
    await asyncio.gather(*(store.add(b) for b in batches))
    for tenant in tenants:
        rows = await store.report(tenant, HOUR, HOUR + timedelta(hours=1))
        assert [row.counters.count for row in rows] == [40, 40, 40]
        assert rows[0].counters.latency_buckets == _counters(40).latency_buckets
        assert rows[0].counters.latency_seconds == pytest.approx(4.0)


async def test_retention_keeps_totals_and_bounds_the_table(env: _Env) -> None:
    store = PostgresUsageStore(env.session_factory)
    tenant = uuid4()
    start = HOUR.replace(hour=0)
    for hour in range(48):
        await store.add({UsageKey(tenant, start + timedelta(hours=hour), "query"): _counters(2)})
    end = start + timedelta(days=2)

    async def total() -> Any:
        ((row),) = await store.report(tenant, start, end, group_by=())
        return row.counters

    before = await total()
    cutoff = start + timedelta(days=1, hours=5)  # inside the second day
    results = await asyncio.gather(*(store.compact(cutoff, start) for _ in range(4)))
    assert sum(merged for merged, _ in results) == 24, "whole days only, and only once"
    assert await _scalar(env, "SELECT count(*) FROM usage_rollups") == 1 + 24
    assert await total() == before
    # A late count for a merged hour joins its day at the next run.
    await store.add({UsageKey(tenant, start, "query"): _counters(1)})
    assert (await store.compact(cutoff, start))[0] == 1
    assert (await total()).count == before.count + 1
    daily = await store.report(tenant, start, end, interval="day")
    assert [(row.bucket, row.counters.count) for row in daily] == [
        (start, 49),
        (start + timedelta(days=1), 48),
    ]
    assert await store.compact(cutoff, end) == (0, 1)
    assert (await total()).count == 48


async def test_operator_commands(
    env: _Env, scratch_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    store = PostgresUsageStore(env.session_factory)
    now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    small, large = uuid4(), uuid4()
    await store.add(
        {
            UsageKey(small, now, "query"): _counters(1),
            UsageKey(large, now, "query"): _counters(5),
            UsageKey(large, now, "retrieval"): _counters(5),
        }
    )
    settings = Settings(
        _env_file=None,
        database_url=scratch_url,
        qdrant_url=m19._qdrant_url(),
        qdrant_collection=env.store.collection_name,
    )
    parser = build_parser()
    await execute_usage_command(parser.parse_args(["usage", "tenants", "--json"]), settings)
    tenants = json.loads(capsys.readouterr().out)
    assert [(t["tenant_id"], t["requests"]) for t in tenants] == [(str(large), 5), (str(small), 1)]
    args = ["usage", "report", "--tenant-id", str(small)]
    assert await execute_usage_command(parser.parse_args(args), settings) == 0
    assert "query" in capsys.readouterr().out
    args = ["usage", "pipeline", "--tenant-id", str(small)]
    assert await execute_usage_command(parser.parse_args(args), settings) == 0
    capsys.readouterr()

    diagnose = parser.parse_args(["ops", "diagnose", "--json"])
    assert await execute_ops_command(diagnose, settings) == 0
    assert {f["check"] for f in json.loads(capsys.readouterr().out)} == {
        "postgres",
        "qdrant",
        "pipeline",
    }
    down = settings.model_copy(update={"qdrant_url": "http://127.0.0.1:1"})
    assert await execute_ops_command(diagnose, down) == 2
    found = {f["check"]: f["level"] for f in json.loads(capsys.readouterr().out)}
    assert found["qdrant"] == "error" and found["postgres"] == "ok"


async def test_migration_0009_and_back(env: _Env, scratch_url: str) -> None:
    api = _Api(env, scratch_url)
    engine = create_postgres_engine(database_url=scratch_url)
    try:
        tenant = await api.tenant()  # a key with every scope
        only = await ApiCredentialService(env.uow).create(
            tenant_id=tenant, name="reader", scopes=[ApiScope.USAGE_READ], actor="test"
        )
        store = PostgresUsageStore(env.session_factory)
        await store.add({UsageKey(tenant, HOUR, "query"): _counters(1)})

        await asyncio.to_thread(command.downgrade, _alembic(scratch_url), "20261223_0008")
        rows = "SELECT string_agg(name || ':' || status || ':' || scopes::text, ' ' ORDER BY name)"
        state = await _scalar(env, f"{rows} FROM api_credentials")
        assert state == (
            "k:active:{delete,ingest,jobs:read,jobs:replay,query} reader:revoked:{jobs:read}"
        )
        assert await _scalar(env, "SELECT to_regclass('usage_rollups') IS NULL")
        with pytest.raises(Exception, match="scopes_valid"):
            await _scalar(
                env, "UPDATE api_credentials SET scopes = ARRAY['usage:read'] RETURNING 1"
            )

        await asyncio.to_thread(command.upgrade, _alembic(scratch_url), "head")
        async with engine.connect() as conn:  # the ORM and the migration describe one schema
            await conn.execute(text("SELECT 1"))
        assert await _scalar(env, "SELECT count(*) FROM usage_rollups") == 0
        await store.add({UsageKey(tenant, HOUR, "query"): _counters(1)})
        assert (await api.call(tenant, "GET", "/usage")).status_code == 403, "taken away for good"
        api.keys[tenant] = only.api_key.get_secret_value()
        assert (await api.call(tenant, "GET", "/usage")).status_code == 403, "revoked"
    finally:
        await engine.dispose()
        await api.close()
