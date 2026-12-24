"""M1.3 secure multi-tenant retrieval: offline unit tests.

Covers the enforcement points that do not need live infrastructure:

* Qdrant partition filter (local ``:memory:`` client): legacy vs tenant partitions,
  collection-generation fencing, reserved filter keys.
* In-memory vector store fails closed for any tenant scope.
* RetrievalService tenant path: fail closed without an authority, authority applied to
  dense results, fusion cannot reintroduce unauthorized chunks.
* RAG service: reranker output restricted to retrieved candidates.
* API: tenant identity only from ``X-API-Key``; 401/403/503 fail-closed paths; generic
  not-found for foreign collections; legacy dev mode unchanged.
"""

from collections.abc import Sequence
from typing import Any
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from qdrant_client import AsyncQdrantClient

from ragforge.adapters.embeddings import DeterministicEmbeddingProvider
from ragforge.adapters.fusion import ReciprocalRankFusion
from ragforge.adapters.vector_stores import InMemoryVectorStore, QdrantVectorStore
from ragforge.api.app import create_app
from ragforge.api.dependencies import get_distributed_ingestion_service, reset_dependencies
from ragforge.api.routes.query import get_rag_service
from ragforge.core.config import Settings
from ragforge.domain.enums import SearchStrategy
from ragforge.domain.exceptions import ConfigurationError, TenantScopeError, VectorStoreError
from ragforge.domain.models import (
    Chunk,
    ChunkMetadata,
    RAGResponse,
    RetrievedChunk,
    StoredChunkRecord,
    TenantContext,
    TenantScope,
)
from ragforge.ports.reranker import BaseReranker
from ragforge.ports.retrieval_authority import BaseTenantChunkAuthority
from ragforge.services.distributed_ingestion import derive_collection_uuid
from ragforge.services.llm_router import LLMRouter
from ragforge.services.rag import RAGGenerationService
from ragforge.services.retrieval import (
    TENANT_DENSE_MAX_CANDIDATES,
    TENANT_DENSE_OVERFETCH,
    RetrievalService,
)
from tests.unit.test_m1_2_hardening import _Service
from tests.unit.test_rag_service import MockLLMProvider, make_retrieved_chunk

DIM = 8
TENANT_A = uuid4()
TENANT_B = uuid4()


def _stored(tenant: UUID, collection: UUID, content: str, *, cg: int = 1) -> StoredChunkRecord:
    return StoredChunkRecord(
        id=uuid4(),
        tenant_id=tenant,
        collection_id=collection,
        document_id=uuid4(),
        version_id=uuid4(),
        collection_generation=cg,
        generation=1,
        chunk_index=0,
        content=content,
        content_hash=content,
        metadata=ChunkMetadata(section_header="s"),
    )


def _retrieved(chunk_id: UUID | None = None, score: float = 0.9, rank: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            id=chunk_id or uuid4(),
            document_id=uuid4(),
            chunk_index=0,
            content="text",
            token_count=1,
            content_hash="h",
            metadata=ChunkMetadata(),
        ),
        score=score,
        rank=rank,
    )


# --------------------------------------------------------------------------------------
# Qdrant partition enforcement (local client)
# --------------------------------------------------------------------------------------


class TestQdrantPartitionFilter:
    @pytest.fixture
    async def store(self) -> Any:
        client = AsyncQdrantClient(":memory:")
        store = QdrantVectorStore(client=client, collection_name="m13", dimension=DIM)
        await store.init_collection()
        yield store
        await store.close()

    async def _seed(self, store: QdrantVectorStore) -> dict[str, Any]:
        embedder = DeterministicEmbeddingProvider(dimension=DIM)
        col_a, col_b = uuid4(), uuid4()
        a1 = _stored(TENANT_A, col_a, "shared phrase alpha")
        a_old = _stored(TENANT_A, col_a, "shared phrase alpha", cg=2)
        b1 = _stored(TENANT_B, col_b, "shared phrase alpha")
        vec = (await embedder.embed_texts(["shared phrase alpha"]))[0]
        for rec in (a1, a_old, b1):
            await store.upsert_version_points([rec], [vec])
        legacy = Chunk(
            id=uuid4(),
            document_id=uuid4(),
            chunk_index=0,
            content="shared phrase alpha",
            token_count=1,
            content_hash="h",
            metadata=ChunkMetadata(),
            dense_vector=vec,
        )
        await store.upsert([legacy])
        return {"vec": vec, "col_a": col_a, "col_b": col_b, "a1": a1, "b1": b1, "legacy": legacy}

    async def test_unscoped_search_sees_only_legacy_partition(self, store: Any) -> None:
        seed = await self._seed(store)
        hits = await store.search(seed["vec"], top_k=50)
        assert [h.chunk.id for h in hits] == [seed["legacy"].id]

    async def test_scoped_search_is_confined_to_tenant_collection_and_epoch(
        self, store: Any
    ) -> None:
        seed = await self._seed(store)
        scope_a = TenantScope(
            tenant_id=TENANT_A,
            collection_id=seed["col_a"],
            collection_generation=1,
            vector_dimension=DIM,
        )
        hits = await store.search(seed["vec"], top_k=50, scope=scope_a)
        assert [h.chunk.id for h in hits] == [seed["a1"].id]
        # Another tenant's identifiers with A's collection id → nothing.
        cross = scope_a.model_copy(update={"tenant_id": TENANT_B})
        assert await store.search(seed["vec"], top_k=50, scope=cross) == []

    async def test_partition_keys_cannot_be_overridden_by_filters(self, store: Any) -> None:
        seed = await self._seed(store)
        for key in ("tenant_id", "collection_id", "collection_generation", "version_id"):
            with pytest.raises(VectorStoreError):
                await store.search(seed["vec"], top_k=5, filters={key: str(TENANT_B)})

    async def test_legacy_maintenance_never_touches_tenant_points(self, store: Any) -> None:
        seed = await self._seed(store)
        a_point = seed["a1"].id
        # Legacy get/delete by tenant chunk id are no-ops on tenant data.
        assert await store.get(a_point) is None
        await store.clear()
        scope_b = TenantScope(
            tenant_id=TENANT_B,
            collection_id=seed["col_b"],
            collection_generation=1,
            vector_dimension=DIM,
        )
        hits = await store.search(seed["vec"], top_k=5, scope=scope_b)
        assert [h.chunk.id for h in hits] == [seed["b1"].id]
        assert await store.search(seed["vec"], top_k=5) == []


async def test_in_memory_store_fails_closed_for_tenant_scope() -> None:
    store = InMemoryVectorStore(dimension=DIM)
    chunk = Chunk(
        id=uuid4(),
        document_id=uuid4(),
        chunk_index=0,
        content="x",
        token_count=1,
        content_hash="h",
        metadata=ChunkMetadata(),
        dense_vector=[1.0] * DIM,
    )
    await store.upsert([chunk])
    scope = TenantScope(
        tenant_id=TENANT_A, collection_id=uuid4(), collection_generation=1, vector_dimension=DIM
    )
    assert await store.search([1.0] * DIM, top_k=5, scope=scope) == []
    assert len(await store.search([1.0] * DIM, top_k=5)) == 1


# --------------------------------------------------------------------------------------
# RetrievalService tenant path
# --------------------------------------------------------------------------------------


class _FakeAuthority(BaseTenantChunkAuthority):
    def __init__(self, allowed: set[UUID], lexical: list[RetrievedChunk] | None = None) -> None:
        self.allowed = allowed
        self.lexical = lexical or []
        self.scope = TenantScope(
            tenant_id=TENANT_A,
            collection_id=uuid4(),
            collection_generation=3,
            vector_dimension=DIM,
        )
        self.resolved: list[TenantContext] = []

    async def resolve_scope(self, context: TenantContext) -> TenantScope:
        self.resolved.append(context)
        if context.tenant_id != TENANT_A:
            raise TenantScopeError("Collection not found for the authenticated tenant.")
        return self.scope

    async def authorize_candidates(
        self, scope: TenantScope, candidates: Sequence[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        return [c for c in candidates if c.chunk.id in self.allowed]

    async def lexical_search(
        self, scope: TenantScope, query: str, top_k: int
    ) -> list[RetrievedChunk]:
        return list(self.lexical[:top_k])


class _RecordingStore(InMemoryVectorStore):
    def __init__(self, results: list[RetrievedChunk]) -> None:
        super().__init__(dimension=DIM)
        self.results = results
        self.calls: list[dict[str, Any]] = []

    async def search(  # type: ignore[override]
        self,
        query_vector: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
        *,
        scope: TenantScope | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append({"top_k": top_k, "filters": filters, "scope": scope})
        return list(self.results)


def _service(
    store: InMemoryVectorStore, authority: BaseTenantChunkAuthority | None
) -> RetrievalService:
    return RetrievalService(
        embedding_provider=DeterministicEmbeddingProvider(dimension=DIM),
        vector_store=store,
        fusion=ReciprocalRankFusion(),
        chunk_authority=authority,
    )


CTX = TenantContext(tenant_id=TENANT_A, collection_id=uuid4())


class TestTenantRetrievalService:
    async def test_tenant_request_without_authority_fails_closed(self) -> None:
        store = _RecordingStore([_retrieved()])
        with pytest.raises(ConfigurationError):
            await _service(store, None).retrieve("q", tenant=CTX)
        assert store.calls == []  # never searched, filtered or not

    async def test_metadata_filters_rejected_in_tenant_mode(self) -> None:
        store = _RecordingStore([])
        with pytest.raises(ValueError):
            await _service(store, _FakeAuthority(set())).retrieve(
                "q", filters={"tenant_id": str(TENANT_B)}, tenant=CTX
            )
        assert store.calls == []

    async def test_dense_uses_resolved_scope_and_drops_unauthorized(self) -> None:
        ok, staged = _retrieved(score=0.5), _retrieved(score=0.99)
        store = _RecordingStore([staged, ok])
        authority = _FakeAuthority({ok.chunk.id})
        results = await _service(store, authority).retrieve(
            "q", top_k=5, search_strategy=SearchStrategy.DENSE, tenant=CTX
        )
        assert [r.chunk.id for r in results] == [ok.chunk.id]
        assert results[0].rank == 1
        call = store.calls[0]
        assert call["scope"] == authority.scope
        assert call["filters"] is None
        assert call["top_k"] == min(5 * TENANT_DENSE_OVERFETCH, TENANT_DENSE_MAX_CANDIDATES)
        # Resolved before execution and again to validate the serving epoch (M1.5).
        assert authority.resolved == [CTX, CTX]

    async def test_scope_resolution_error_propagates_without_search(self) -> None:
        store = _RecordingStore([_retrieved()])
        foreign = TenantContext(tenant_id=TENANT_B, collection_id=uuid4())
        with pytest.raises(TenantScopeError):
            await _service(store, _FakeAuthority(set())).retrieve("q", tenant=foreign)
        assert store.calls == []

    async def test_dimension_mismatch_fails_closed(self) -> None:
        store = _RecordingStore([])
        authority = _FakeAuthority(set())
        authority.scope = authority.scope.model_copy(update={"vector_dimension": DIM * 2})
        with pytest.raises(ConfigurationError):
            await _service(store, authority).retrieve("q", tenant=CTX)
        assert store.calls == []

    async def test_hybrid_fusion_cannot_introduce_unauthorized_chunks(self) -> None:
        dense_ok, lex_ok, foreign = _retrieved(), _retrieved(), _retrieved()
        store = _RecordingStore([dense_ok])
        authority = _FakeAuthority({dense_ok.chunk.id}, lexical=[lex_ok])

        class _LeakyFusion(ReciprocalRankFusion):
            def fuse(self, **kwargs: Any) -> list[RetrievedChunk]:  # type: ignore[override]
                return [foreign, *super().fuse(**kwargs)]

        service = RetrievalService(
            embedding_provider=DeterministicEmbeddingProvider(dimension=DIM),
            vector_store=store,
            fusion=_LeakyFusion(),
            chunk_authority=authority,
        )
        results = await service.retrieve(
            "q", top_k=5, search_strategy=SearchStrategy.HYBRID, tenant=CTX
        )
        ids = {r.chunk.id for r in results}
        assert foreign.chunk.id not in ids
        assert ids == {dense_ok.chunk.id, lex_ok.chunk.id}

    async def test_sparse_tenant_path_never_uses_legacy_lexical_index(self) -> None:
        lex_ok = _retrieved()
        legacy_lexical = AsyncMock()
        service = RetrievalService(
            embedding_provider=DeterministicEmbeddingProvider(dimension=DIM),
            vector_store=_RecordingStore([]),
            lexical_index=legacy_lexical,
            chunk_authority=_FakeAuthority(set(), lexical=[lex_ok]),
        )
        results = await service.retrieve("q", search_strategy=SearchStrategy.SPARSE, tenant=CTX)
        assert [r.chunk.id for r in results] == [lex_ok.chunk.id]
        assert legacy_lexical.method_calls == []

    async def test_legacy_path_never_passes_a_scope(self) -> None:
        store = _RecordingStore([_retrieved()])
        results = await _service(store, _FakeAuthority(set())).retrieve("q")
        assert len(results) == 1
        assert store.calls[0]["scope"] is None


# --------------------------------------------------------------------------------------
# RAG service: reranking cannot introduce chunks
# --------------------------------------------------------------------------------------


async def test_rag_reranker_cannot_inject_chunks_into_context_or_citations() -> None:
    allowed = make_retrieved_chunk(
        doc_id=uuid4(), chunk_id=uuid4(), content="allowed", score=0.8, source_path="a.md"
    )
    injected = make_retrieved_chunk(
        doc_id=uuid4(), chunk_id=uuid4(), content="other tenant", score=0.99, source_path="b.md"
    )

    class _InjectingReranker(BaseReranker):
        async def rerank(
            self, query: str, chunks: Sequence[RetrievedChunk], top_k: int | None = None
        ) -> list[RetrievedChunk]:
            return [injected, *chunks]

    retrieval = AsyncMock(spec=RetrievalService)
    retrieval.retrieve.return_value = [allowed]
    llm = MockLLMProvider(answer_text="answer", provider="groq")
    rag = RAGGenerationService(
        retrieval_service=retrieval,
        llm_router=LLMRouter(primary_provider=llm),
        reranker=_InjectingReranker(),
    )
    result = await rag.generate_answer(question="q", top_k=2, tenant=CTX)
    assert [s.chunk_id for s in result.sources] == [allowed.chunk.id]
    assert retrieval.retrieve.await_args.kwargs["tenant"] == CTX
    assert llm.last_request is not None
    assert "other tenant" not in llm.last_request.model_dump_json()
    assert "allowed" in llm.last_request.model_dump_json()


# --------------------------------------------------------------------------------------
# API: tenant identity from API key only
# --------------------------------------------------------------------------------------


def _keyed(**overrides: Any) -> Settings:
    return Settings(
        tenant_api_keys={str(TENANT_A): "key-a", str(TENANT_B): "key-b"},
        embedding_provider="deterministic",
        **overrides,
    )


def _query_client(settings: Settings) -> tuple[TestClient, AsyncMock]:
    reset_dependencies()
    rag = AsyncMock(spec=RAGGenerationService)
    rag.generate_answer.return_value = RAGResponse(
        question="q", answer="a", sources=[], provider="groq", model="m"
    )
    app = create_app(settings)
    app.dependency_overrides[get_rag_service] = lambda: rag
    return TestClient(app), rag


class TestQueryAuthentication:
    def test_missing_and_invalid_keys_rejected_before_retrieval(self) -> None:
        client, rag = _query_client(_keyed())
        with client:
            assert client.post("/api/v1/query", json={"question": "q"}).status_code == 401
            bad = client.post("/api/v1/query", json={"question": "q"}, headers={"X-API-Key": "x"})
            assert bad.status_code == 403
        rag.generate_answer.assert_not_awaited()

    def test_production_without_keys_fails_closed(self) -> None:
        client, rag = _query_client(Settings(env="production", embedding_provider="deterministic"))
        # M1.4: startup refuses without a credential source; per request still 503.
        with pytest.raises(ConfigurationError), client:
            pass
        assert client.post("/api/v1/query", json={"question": "q"}).status_code == 503
        rag.generate_answer.assert_not_awaited()

    def test_tenant_comes_from_key_never_from_body(self) -> None:
        client, rag = _query_client(_keyed())
        with client:
            res = client.post(
                "/api/v1/query",
                json={"question": "q", "tenant_id": str(TENANT_B), "tenant_slug": "b"},
                headers={"X-API-Key": "key-a"},
            )
        assert res.status_code == 200, res.text
        tenant = rag.generate_answer.await_args.kwargs["tenant"]
        assert tenant.tenant_id == TENANT_A
        settings = _keyed()
        assert tenant.collection_id == derive_collection_uuid(TENANT_A, settings.qdrant_collection)

    def test_collection_name_resolves_inside_authenticated_tenant(self) -> None:
        client, rag = _query_client(_keyed())
        with client:
            res = client.post(
                "/api/v1/query",
                json={"question": "q", "collection_name": "kb"},
                headers={"X-API-Key": "key-b"},
            )
        assert res.status_code == 200
        tenant = rag.generate_answer.await_args.kwargs["tenant"]
        assert tenant == TenantContext(
            tenant_id=TENANT_B, collection_id=derive_collection_uuid(TENANT_B, "kb")
        )

    def test_foreign_collection_is_a_generic_not_found(self) -> None:
        client, rag = _query_client(_keyed())
        secret_collection = uuid4()
        rag.generate_answer.side_effect = TenantScopeError(
            f"Collection {secret_collection} belongs to {TENANT_B}"
        )
        with client:
            res = client.post(
                "/api/v1/query",
                json={"question": "q", "collection_id": str(secret_collection)},
                headers={"X-API-Key": "key-a"},
            )
        assert res.status_code == 404
        assert res.json()["detail"] == "Collection not found."
        assert str(secret_collection) not in res.text and str(TENANT_B) not in res.text

    def test_dev_mode_without_keys_keeps_legacy_call_and_rejects_collection_scope(self) -> None:
        client, rag = _query_client(Settings(env="test", embedding_provider="deterministic"))
        with client:
            assert client.post("/api/v1/query", json={"question": "q"}).status_code == 200
            scoped = client.post(
                "/api/v1/query", json={"question": "q", "collection_id": str(uuid4())}
            )
            assert scoped.status_code == 400
        rag.generate_answer.assert_awaited_once_with(
            question="q",
            top_k=None,
            candidate_k=None,
            score_threshold=None,
            search_strategy=None,
        )

    def test_duplicate_tenant_keys_are_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Settings(tenant_api_keys={str(TENANT_A): "same", str(TENANT_B): "same"})


class TestIngestionTenantDefaults:
    def _client(self) -> tuple[TestClient, _Service]:
        reset_dependencies()
        svc = _Service()
        app = create_app(_keyed())
        app.dependency_overrides[get_distributed_ingestion_service] = lambda: svc
        return TestClient(app), svc

    def test_tenant_defaults_to_api_key_identity(self) -> None:
        client, svc = self._client()
        with client:
            hdr = {"X-API-Key": "key-b"}
            assert (
                client.post(
                    "/api/v1/ingest", json={"source_path": "a.md", "content": "x"}, headers=hdr
                ).status_code
                == 202
            )
            assert client.get(f"/api/v1/jobs/{uuid4()}", headers=hdr).status_code == 200
            assert client.post(f"/api/v1/outbox/{uuid4()}/replay", headers=hdr).status_code == 200
            assert (
                client.delete(
                    f"/api/v1/ingest/documents/{uuid4()}",
                    params={"collection_id": str(uuid4())},
                    headers=hdr,
                ).status_code
                == 202
            )
        assert {t for _, t in svc.calls} == {TENANT_B}

    def test_body_tenant_slug_cannot_redirect_ingestion(self) -> None:
        client, svc = self._client()
        with client:
            res = client.post(
                "/api/v1/ingest",
                json={"tenant_slug": "victim", "source_path": "a.md", "content": "x"},
                headers={"X-API-Key": "key-a"},
            )
        assert res.status_code == 403
        assert svc.calls == []

    def test_dev_mode_requires_explicit_tenant_for_tenant_endpoints(self) -> None:
        reset_dependencies()
        svc = _Service()
        app = create_app(Settings(env="test", embedding_provider="deterministic"))
        app.dependency_overrides[get_distributed_ingestion_service] = lambda: svc
        with TestClient(app) as client:
            assert client.get(f"/api/v1/jobs/{uuid4()}").status_code == 400
        assert svc.calls == []
