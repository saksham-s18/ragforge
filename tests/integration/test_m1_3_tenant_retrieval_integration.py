"""M1.3 secure multi-tenant retrieval against real PostgreSQL + Qdrant.

Two tenants index *identical* text (plus a tenant-unique marker) so that any isolation
failure would surface as the other tenant's marker, document id or source path in results.
Documents are indexed through the real outbox publisher and indexing worker (see the M1.2
hardening harness); retrieval runs through the production RetrievalService wired to the
real Qdrant adapter and the PostgreSQL chunk authority.
"""

from collections.abc import Sequence
from typing import Any
from uuid import UUID, uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from ragforge.adapters.fusion import ReciprocalRankFusion
from ragforge.adapters.postgres import PostgresTenantChunkAuthority
from ragforge.adapters.rerankers import DeterministicReranker
from ragforge.api.app import create_app
from ragforge.api.dependencies import (
    get_api_credential_service,
    get_rag_service,
    reset_dependencies,
)
from ragforge.core.config import Settings
from ragforge.domain.enums import ApiScope, SearchStrategy
from ragforge.domain.exceptions import TenantScopeError
from ragforge.domain.models import Chunk, ChunkMetadata, RetrievedChunk, TenantContext
from ragforge.services.api_credentials import ApiCredentialService
from ragforge.services.llm_router import LLMRouter
from ragforge.services.outbox_publisher import OutboxPublisher
from ragforge.services.rag import RAGGenerationService
from ragforge.services.retrieval import RetrievalService
from tests.integration import test_m1_2_hardening_integration as harness
from tests.integration.test_m1_2_hardening_integration import DIM, TOPIC, _Collector, _Env
from tests.unit.test_rag_service import MockLLMProvider

# Reuse the M1.2 hardening fixture: real PostgreSQL (migrated) + a unique Qdrant collection.
env = harness.env

pytestmark = pytest.mark.integration

STRATEGIES = (SearchStrategy.DENSE, SearchStrategy.SPARSE, SearchStrategy.HYBRID)
SHARED = "quantum ledger reconciliation protocol"
INTERNAL_KEYS = {"tenant_id", "collection_id", "collection_generation", "document_generation"}


def _retrieval(env: _Env) -> RetrievalService:
    return RetrievalService(
        embedding_provider=env.embedder,
        vector_store=env.store,
        fusion=ReciprocalRankFusion(),
        chunk_authority=PostgresTenantChunkAuthority(env.uow),
    )


async def _search(
    env: _Env, ctx: TenantContext, query: str, strategy: SearchStrategy, top_k: int = 20
) -> list[RetrievedChunk]:
    return await _retrieval(env).retrieve(query, top_k=top_k, search_strategy=strategy, tenant=ctx)


async def _seed_two_tenants(env: _Env) -> dict[str, Any]:
    ta, tb, ca, cb = uuid4(), uuid4(), uuid4(), uuid4()
    docs_a = [
        await env.ingest_doc(ta, ca, f"a/doc{i}.md", f"{SHARED} alphamarker item{i}")
        for i in range(3)
    ]
    docs_b = [
        await env.ingest_doc(tb, cb, f"b/doc{i}.md", f"{SHARED} betamarker item{i}")
        for i in range(3)
    ]
    await _index_all(env)
    return {
        "a": TenantContext(tenant_id=ta, collection_id=ca),
        "b": TenantContext(tenant_id=tb, collection_id=cb),
        "docs_a": {d.document_id for d in docs_a},
        "docs_b": {d.document_id for d in docs_b},
    }


async def _index_all(env: _Env) -> None:
    """Publish every pending outbox event and deliver all of them to a real worker."""
    collector = _Collector()
    outbox = OutboxPublisher(env.uow, collector, topic=TOPIC, worker_id=f"pub-{uuid4()}")
    while await outbox.publish_once():
        pass
    if collector.events:
        await env.deliver(collector.events)


def _assert_only(results: Sequence[RetrievedChunk], allowed_docs: set[UUID], marker: str) -> None:
    for r in results:
        assert r.chunk.document_id in allowed_docs
        assert marker in r.chunk.content
        extra = r.chunk.metadata.extra
        assert not INTERNAL_KEYS & set(extra), extra
        assert str(extra["file_path"]).startswith(marker[0] + "/")


# --------------------------------------------------------------------------------------
# Cross-tenant isolation: dense, sparse, hybrid, reranked, citations
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tenants_with_identical_text_never_see_each_other(env: _Env) -> None:
    seed = await _seed_two_tenants(env)
    for strategy in STRATEGIES:
        res_a = await _search(env, seed["a"], f"{SHARED} betamarker", strategy)
        res_b = await _search(env, seed["b"], f"{SHARED} alphamarker", strategy)
        assert {r.chunk.document_id for r in res_a} == seed["docs_a"], strategy
        assert {r.chunk.document_id for r in res_b} == seed["docs_b"], strategy
        _assert_only(res_a, seed["docs_a"], "alphamarker")
        _assert_only(res_b, seed["docs_b"], "betamarker")

    # Lexical: the other tenant's unique marker matches nothing for this tenant.
    assert await _search(env, seed["a"], "betamarker", SearchStrategy.SPARSE) == []
    assert await _search(env, seed["b"], "alphamarker", SearchStrategy.SPARSE) == []


@pytest.mark.asyncio
async def test_other_tenants_collection_id_is_not_found(env: _Env) -> None:
    seed = await _seed_two_tenants(env)
    hijack = TenantContext(tenant_id=seed["a"].tenant_id, collection_id=seed["b"].collection_id)
    for strategy in STRATEGIES:
        with pytest.raises(TenantScopeError) as exc_info:
            await _search(env, hijack, SHARED, strategy)
        assert str(seed["b"].tenant_id) not in str(exc_info.value)
    unknown = TenantContext(tenant_id=uuid4(), collection_id=seed["a"].collection_id)
    with pytest.raises(TenantScopeError):
        await _search(env, unknown, SHARED, SearchStrategy.DENSE)


@pytest.mark.asyncio
async def test_rag_with_reranking_cites_only_own_documents(env: _Env) -> None:
    seed = await _seed_two_tenants(env)
    for strategy in STRATEGIES:
        llm = MockLLMProvider(answer_text="ok")
        rag = RAGGenerationService(
            retrieval_service=_retrieval(env),
            llm_router=LLMRouter(primary_provider=llm),
            reranker=DeterministicReranker(),
        )
        response = await rag.generate_answer(
            question=f"{SHARED} betamarker",
            top_k=3,
            candidate_k=10,
            search_strategy=strategy,
            tenant=seed["a"],
        )
        assert response.sources, strategy
        assert {s.document_id for s in response.sources} <= seed["docs_a"]
        assert all(s.source_path.startswith("a/") for s in response.sources)
        assert llm.last_request is not None
        prompt = llm.last_request.model_dump_json()
        assert "betamarker" not in prompt.replace(f"{SHARED} betamarker", "")
        assert "b/doc" not in prompt


# --------------------------------------------------------------------------------------
# Generations: staged, superseded, deleted, migration epochs, legacy partition
# --------------------------------------------------------------------------------------


async def _version_chunks(env: _Env, tenant_id: UUID, version_id: UUID | None) -> list[Any]:
    assert version_id is not None
    async with env.uow() as uow:
        return list(await uow.chunks.list_by_version(tenant_id, version_id))


async def _force_points(env: _Env, records: Sequence[Any]) -> None:
    """Write vectors for ``records`` directly (a worker mid-flight / lagging cleanup)."""
    vectors = await env.embedder.embed_texts([r.content for r in records])
    await env.store.upsert_version_points(records, vectors)


@pytest.mark.asyncio
async def test_staged_and_superseded_generations_are_never_served(env: _Env) -> None:
    tid, cid = uuid4(), uuid4()
    ctx = TenantContext(tenant_id=tid, collection_id=cid)
    v1 = await env.ingest_doc(tid, cid, "a/doc.md", "original appletoken content")
    await _index_all(env)

    # v2 committed; its vectors exist in Qdrant but the version is not activated yet.
    v2 = await env.ingest_doc(tid, cid, "a/doc.md", "replacement bananatoken content")
    v2_chunks = await _version_chunks(env, tid, v2.version_id)
    await _force_points(env, v2_chunks)
    for strategy in STRATEGIES:
        res = await _search(env, ctx, "bananatoken appletoken content", strategy)
        assert res and all("appletoken" in r.chunk.content for r in res), strategy
        assert all(r.chunk.id not in {c.id for c in v2_chunks} for r in res)

    # Activate v2, then resurrect v1's vectors (lagging cleanup / zombie writer).
    v1_chunks = await _version_chunks(env, tid, v1.version_id)
    await _index_all(env)
    await _force_points(env, v1_chunks)
    for strategy in STRATEGIES:
        res = await _search(env, ctx, "bananatoken appletoken content", strategy)
        assert res and all("bananatoken" in r.chunk.content for r in res), strategy
    assert await _search(env, ctx, "appletoken", SearchStrategy.SPARSE) == []


@pytest.mark.asyncio
async def test_deleted_document_disappears_before_vector_cleanup(env: _Env) -> None:
    tid, cid = uuid4(), uuid4()
    ctx = TenantContext(tenant_id=tid, collection_id=cid)
    gone = await env.ingest_doc(tid, cid, "a/gone.md", "obsolete cherrytoken text")
    kept = await env.ingest_doc(tid, cid, "a/kept.md", "durable cherrytoken text")
    await _index_all(env)
    await env.ingest.delete_document(tenant_id=tid, collection_id=cid, document_id=gone.document_id)
    # Cleanup event NOT delivered: the deleted document's vectors are still in Qdrant.
    assert any(p["document_id"] == str(gone.document_id) for p in await env.points(tid, cid))
    for strategy in STRATEGIES:
        res = await _search(env, ctx, "obsolete cherrytoken text", strategy)
        assert {r.chunk.document_id for r in res} == {kept.document_id}, strategy


@pytest.mark.asyncio
async def test_inconsistent_authoritative_state_fails_closed(env: _Env) -> None:
    """Defense in depth: each serving predicate holds on its own, not only via invariants."""
    tid, cid = uuid4(), uuid4()
    ctx = TenantContext(tenant_id=tid, collection_id=cid)
    bad_status = await env.ingest_doc(tid, cid, "a/status.md", "figtoken status text")
    bad_epoch = await env.ingest_doc(tid, cid, "a/epoch.md", "figtoken epoch text")
    good = await env.ingest_doc(tid, cid, "a/good.md", "figtoken good text")
    await _index_all(env)
    async with env.uow() as uow:
        # Current version no longer ACTIVE (e.g. failed repair) although the document
        # still points at its generation.
        await uow.session.execute(
            text("UPDATE document_versions SET status = 'failed' WHERE id = :vid"),
            {"vid": bad_status.version_id},
        )
        # Chunks stamped with an epoch that is not the collection's active one.
        await uow.session.execute(
            text("UPDATE chunks SET collection_generation = 99 WHERE version_id = :vid"),
            {"vid": bad_epoch.version_id},
        )
        await uow.commit()
    for strategy in STRATEGIES:
        res = await _search(env, ctx, "figtoken status epoch good text", strategy)
        assert {r.chunk.document_id for r in res} == {good.document_id}, strategy


@pytest.mark.asyncio
async def test_migration_never_mixes_collection_epochs(env: _Env) -> None:
    tid, cid = uuid4(), uuid4()
    ctx = TenantContext(tenant_id=tid, collection_id=cid)
    v1 = await env.ingest_doc(tid, cid, "a/doc.md", "epoch damsontoken text")
    await _index_all(env)
    epoch1_ids = {c.id for c in await _version_chunks(env, tid, v1.version_id)}
    receipts = await env.ingest.start_collection_migration(
        tenant_id=tid,
        collection_id=cid,
        target_embedding_provider="deterministic",
        target_embedding_model=f"deterministic-{DIM}",
        target_vector_dimension=DIM,
    )
    await _index_all(env)  # target-epoch vectors written and versions activated
    epoch2_ids = {c.id for r in receipts for c in await _version_chunks(env, tid, r.version_id)}
    assert epoch1_ids and epoch2_ids and not epoch1_ids & epoch2_ids
    assert {p["collection_generation"] for p in await env.points(tid, cid)} == {1, 2}

    for strategy in STRATEGIES:  # before finalize: only the live epoch is served
        res = await _search(env, ctx, "epoch damsontoken text", strategy)
        assert res and {r.chunk.id for r in res} <= epoch1_ids, strategy

    assert await env.ingest.finalize_collection_migration(
        tenant_id=tid, collection_id=cid, expected_generation=1, target_generation=2
    )
    # Stale-epoch cleanup NOT delivered yet: epoch-1 vectors still exist in Qdrant.
    assert 1 in {p["collection_generation"] for p in await env.points(tid, cid)}
    for strategy in STRATEGIES:  # after finalize: only the new epoch, never both
        res = await _search(env, ctx, "epoch damsontoken text", strategy)
        assert res and {r.chunk.id for r in res} <= epoch2_ids, strategy


@pytest.mark.asyncio
async def test_legacy_and_tenant_partitions_do_not_leak(env: _Env) -> None:
    seed = await _seed_two_tenants(env)
    vec = await env.embedder.embed_query(f"{SHARED} legacymarker")
    legacy = Chunk(
        id=uuid4(),
        document_id=uuid4(),
        chunk_index=0,
        content=f"{SHARED} legacymarker",
        token_count=4,
        content_hash="legacy",
        metadata=ChunkMetadata(extra={"file_path": "legacy.md"}),
        dense_vector=vec,
    )
    await env.store.upsert([legacy])
    # Legacy (unscoped) search sees only the legacy point, never tenant data.
    legacy_hits = await env.store.search(vec, top_k=50)
    assert [h.chunk.id for h in legacy_hits] == [legacy.id]
    # Tenant search never sees the legacy point.
    for strategy in STRATEGIES:
        res = await _search(env, seed["a"], f"{SHARED} legacymarker", strategy)
        assert legacy.id not in {r.chunk.id for r in res}
        _assert_only(res, seed["docs_a"], "alphamarker")
    # A legacy reset does not wipe tenant vectors.
    await env.store.clear()
    assert await env.points(seed["b"].tenant_id, seed["b"].collection_id)


# --------------------------------------------------------------------------------------
# HTTP: /query end to end with tenant API keys
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_query_endpoint_scopes_by_api_key(env: _Env) -> None:
    seed = await _seed_two_tenants(env)
    ta, tb = seed["a"].tenant_id, seed["b"].tenant_id
    # M1.4: production uses managed (database-backed) credentials.
    credentials = ApiCredentialService(env.uow)
    key_a = (
        await credentials.create(tenant_id=ta, name="a", scopes=[ApiScope.QUERY], actor="test")
    ).api_key.get_secret_value()
    settings = Settings(
        env="production",
        database_url=harness._pg_url(),
        embedding_provider="deterministic",
    )
    rag = RAGGenerationService(
        retrieval_service=_retrieval(env),
        llm_router=LLMRouter(primary_provider=MockLLMProvider(answer_text="ok")),
        reranker=DeterministicReranker(),
    )
    reset_dependencies()
    app = create_app(settings)
    app.dependency_overrides[get_rag_service] = lambda: rag
    app.dependency_overrides[get_api_credential_service] = lambda: credentials
    body = {"question": f"{SHARED} betamarker", "top_k": 5, "search_strategy": "dense"}
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.post("/api/v1/query", json=body)).status_code == 401
        own = await client.post(
            "/api/v1/query",
            json={**body, "collection_id": str(seed["a"].collection_id)},
            headers={"X-API-Key": key_a},
        )
        assert own.status_code == 200, own.text
        cited = {UUID(s["document_id"]) for s in own.json()["sources"]}
        assert cited and cited <= seed["docs_a"]
        assert "betamarker item" not in own.text

        # Body-supplied tenant identity is ignored; B's collection is simply not found.
        hijack = await client.post(
            "/api/v1/query",
            json={
                **body,
                "tenant_id": str(tb),
                "collection_id": str(seed["b"].collection_id),
            },
            headers={"X-API-Key": key_a},
        )
        assert hijack.status_code == 404
        assert hijack.json() == {"detail": "Collection not found."}
        assert str(seed["b"].collection_id) not in hijack.text
    reset_dependencies()
