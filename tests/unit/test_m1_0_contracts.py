import asyncio
import inspect
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from pydantic import ValidationError
from qdrant_client import AsyncQdrantClient

from ragforge import domain as domain_pkg
from ragforge import ports as ports_pkg
from ragforge.adapters.lexical.bm25 import BM25LexicalIndex
from ragforge.adapters.state.in_memory import InMemoryIndexStateStore
from ragforge.adapters.state.json_file import JsonFileIndexStateStore
from ragforge.adapters.vector_stores.in_memory import InMemoryVectorStore
from ragforge.adapters.vector_stores.qdrant import QdrantVectorStore
from ragforge.api.app import create_app
from ragforge.api.dependencies import get_lexical_index, get_state_store, get_vector_store
from ragforge.cli import (
    _close_resources,
    build_parser,
    execute_indexing,
    execute_retrieval_evaluation,
)
from ragforge.core.config import Settings, get_settings
from ragforge.domain import (
    Chunk,
    ChunkMetadata,
    DocumentIndexRecord,
    DocumentLifecycleStatus,
    DocumentVersionRecord,
    DocumentVersionStatus,
    EventEnvelope,
    IndexingJobRecord,
    IndexingJobStatus,
    IndexingJobType,
    MimeType,
    OutboxEventRecord,
    OutboxEventStatus,
    OutboxEventType,
    StoredChunkRecord,
    StoredDocumentRecord,
)
from ragforge.ports import (
    BaseChunker,
    BaseChunkRepository,
    BaseDocumentRepository,
    BaseDocumentVersionRepository,
    BaseEmbeddingProvider,
    BaseIndexingJobRepository,
    BaseIndexStateStore,
    BaseLexicalIndex,
    BaseOutboxRepository,
    BaseScoreFusion,
    BaseUnitOfWork,
    BaseVectorStore,
)


class _InMemoryFakeUnitOfWork(BaseUnitOfWork):
    """Minimal concrete BaseUnitOfWork implementation to verify async context semantics."""

    def __init__(self) -> None:
        self.committed = False
        self.rolled_back = False
        self._documents = AsyncMock(spec=BaseDocumentRepository)
        self._versions = AsyncMock(spec=BaseDocumentVersionRepository)
        self._chunks = AsyncMock(spec=BaseChunkRepository)
        self._jobs = AsyncMock(spec=BaseIndexingJobRepository)
        self._outbox = AsyncMock(spec=BaseOutboxRepository)

    @property
    def documents(self) -> BaseDocumentRepository:
        return self._documents

    @property
    def versions(self) -> BaseDocumentVersionRepository:
        return self._versions

    @property
    def chunks(self) -> BaseChunkRepository:
        return self._chunks

    @property
    def jobs(self) -> BaseIndexingJobRepository:
        return self._jobs

    @property
    def outbox(self) -> BaseOutboxRepository:
        return self._outbox

    async def __aenter__(self) -> "_InMemoryFakeUnitOfWork":
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if not self.committed:
            await self.rollback()

    async def commit(self) -> None:
        self.committed = True

    async def rollback(self) -> None:
        self.rolled_back = True


class TestM10DomainContracts:
    """Verify M1.0 authoritative storage models, enums, and event envelopes."""

    def test_m10_models_and_enums_exported_from_domain(self) -> None:
        expected = [
            "DocumentLifecycleStatus",
            "DocumentVersionRecord",
            "DocumentVersionStatus",
            "EventEnvelope",
            "IndexingJobRecord",
            "IndexingJobStatus",
            "IndexingJobType",
            "OutboxEventRecord",
            "OutboxEventStatus",
            "OutboxEventType",
            "StoredChunkRecord",
            "StoredDocumentRecord",
        ]
        for symbol in expected:
            assert symbol in domain_pkg.__all__
            assert hasattr(domain_pkg, symbol)

    def test_authoritative_record_validation_and_roundtrip(self) -> None:
        tenant_id = uuid4()
        collection_id = uuid4()
        doc_id = uuid4()
        version_id = uuid4()

        doc = StoredDocumentRecord(
            id=doc_id,
            tenant_id=tenant_id,
            collection_id=collection_id,
            canonical_source_path="docs/architecture.md",
            title="architecture.md",
            mime_type=MimeType.MARKDOWN,
            active_generation=2,
            current_version_id=version_id,
        )
        version = DocumentVersionRecord(
            id=version_id,
            tenant_id=tenant_id,
            collection_id=collection_id,
            document_id=doc_id,
            generation=2,
            content_hash="sha256:abc",
            indexing_fingerprint="fp:xyz",
            chunk_count=1,
            status=DocumentVersionStatus.ACTIVE,
        )
        chunk = StoredChunkRecord(
            tenant_id=tenant_id,
            collection_id=collection_id,
            document_id=doc_id,
            version_id=version_id,
            generation=2,
            chunk_index=0,
            content="PostgreSQL is the authoritative source of truth.",
            content_hash="sha256:chunk0",
            token_count=8,
            metadata=ChunkMetadata(section_header="Architecture"),
        )
        job = IndexingJobRecord(
            tenant_id=tenant_id,
            collection_id=collection_id,
            job_type=IndexingJobType.INDEX_PATH,
            status=IndexingJobStatus.RUNNING,
            target_path="/docs",
        )

        assert doc.status == DocumentLifecycleStatus.ACTIVE
        assert (
            StoredDocumentRecord.model_validate_json(doc.model_dump_json()).canonical_source_path
            == "docs/architecture.md"
        )
        assert DocumentVersionRecord.model_validate_json(version.model_dump_json()).generation == 2
        assert (
            StoredChunkRecord.model_validate_json(chunk.model_dump_json()).metadata.section_header
            == "Architecture"
        )
        assert (
            IndexingJobRecord.model_validate_json(job.model_dump_json()).job_type
            == IndexingJobType.INDEX_PATH
        )

        with pytest.raises(ValidationError):
            StoredDocumentRecord(
                tenant_id=tenant_id,
                collection_id=collection_id,
                canonical_source_path="   ",
                title="valid",
                mime_type=MimeType.TXT,
            )

        with pytest.raises(ValidationError):
            DocumentVersionRecord(
                tenant_id=tenant_id,
                collection_id=collection_id,
                document_id=doc_id,
                generation=0,
                content_hash="abc",
                indexing_fingerprint="fp",
            )

    def test_event_envelope_validation_partition_key_and_outbox_roundtrip(self) -> None:
        tenant_id = uuid4()
        collection_id = uuid4()
        aggregate_id = uuid4()
        correlation_id = uuid4()

        raw_payload: dict[str, object] = {
            "version_id": str(uuid4()),
            "nested": {"step": 1},
            "tags": ["a"],
        }
        envelope = EventEnvelope(
            schema_version=2,
            event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
            aggregate_type="document",
            aggregate_id=aggregate_id,
            tenant_id=tenant_id,
            collection_id=collection_id,
            generation=3,
            idempotency_key=f"doc:{aggregate_id}:gen:3",
            correlation_id=correlation_id,
            payload=raw_payload,
        )
        assert envelope.partition_key == f"{tenant_id}:{collection_id}:{aggregate_id}"

        # Mutating caller dict must not affect the envelope, and envelope/payload are frozen
        raw_payload["nested"] = {"step": 999}
        assert envelope.payload["nested"]["step"] == 1
        with pytest.raises(ValidationError):
            envelope.event_type = "mutated"  # type: ignore[misc]
        with pytest.raises(TypeError):
            envelope.payload["nested"]["step"] = 2  # type: ignore[index]

        outbox = OutboxEventRecord(
            sequence_id=42,
            envelope=envelope,
        )
        assert outbox.status == OutboxEventStatus.PENDING
        restored = OutboxEventRecord.model_validate_json(outbox.model_dump_json())
        assert restored == outbox

        for bad_kwargs in [
            {"schema_version": 0},
            {"event_type": "   "},
            {"aggregate_type": ""},
            {"idempotency_key": "\t\n"},
            {"occurred_at": datetime(2026, 1, 1, 12, 0, 0)},
            {"payload": {"bad_float": float("nan")}},
            {"payload": {"bad_obj": object()}},
        ]:
            params = {
                "event_type": "upsert_version_chunks",
                "aggregate_type": "document",
                "aggregate_id": aggregate_id,
                "tenant_id": tenant_id,
                "collection_id": collection_id,
                "idempotency_key": "valid-key",
                **bad_kwargs,
            }
            with pytest.raises(ValidationError):
                EventEnvelope(**params)  # type: ignore[arg-type]

        staged_doc = StoredDocumentRecord(
            tenant_id=tenant_id,
            collection_id=collection_id,
            canonical_source_path="docs/new.md",
            title="new.md",
            mime_type=MimeType.MARKDOWN,
        )
        assert staged_doc.active_generation == 0


class TestM10PortBoundariesAndAsyncContracts:
    """Verify hexagonal boundaries, abstract enforcement, and sync vs async contracts."""

    def test_ports_exported_and_abstract_classes_enforced(self) -> None:
        port_classes = [
            BaseDocumentRepository,
            BaseDocumentVersionRepository,
            BaseChunkRepository,
            BaseIndexingJobRepository,
            BaseOutboxRepository,
            BaseUnitOfWork,
        ]
        for port_cls in port_classes:
            assert port_cls.__name__ in ports_pkg.__all__
            with pytest.raises(TypeError, match="Can't instantiate abstract class"):
                port_cls()  # type: ignore[abstract]

    def test_async_io_vs_sync_cpu_method_contracts(self) -> None:
        # Storage I/O contracts must be coroutine functions
        assert inspect.iscoroutinefunction(BaseVectorStore.count)
        assert inspect.iscoroutinefunction(BaseVectorStore.close)
        assert inspect.iscoroutinefunction(BaseLexicalIndex.count)
        assert inspect.iscoroutinefunction(BaseLexicalIndex.close)
        assert inspect.iscoroutinefunction(BaseIndexStateStore.count)
        assert inspect.iscoroutinefunction(BaseIndexStateStore.close)

        for repo_method in [
            BaseDocumentRepository.get_by_id,
            BaseDocumentRepository.get_by_source,
            BaseDocumentRepository.list_active,
            BaseDocumentRepository.upsert,
            BaseDocumentRepository.mark_status,
            BaseDocumentRepository.soft_delete,
            BaseDocumentVersionRepository.create,
            BaseChunkRepository.upsert_version_chunks,
            BaseIndexingJobRepository.claim_next,
            BaseOutboxRepository.claim_pending,
            BaseUnitOfWork.__aenter__,
            BaseUnitOfWork.__aexit__,
            BaseUnitOfWork.commit,
            BaseUnitOfWork.rollback,
        ]:
            assert inspect.iscoroutinefunction(repo_method), f"{repo_method} must be async"

        # Lease-fencing worker_id parameters must exist on job & outbox transition contracts
        for method in [
            BaseIndexingJobRepository.mark_completed,
            BaseIndexingJobRepository.mark_failed,
            BaseOutboxRepository.mark_completed,
            BaseOutboxRepository.schedule_retry,
            BaseOutboxRepository.mark_dead_letter,
        ]:
            assert "worker_id" in inspect.signature(method).parameters
        assert "expected_status" in inspect.signature(BaseDocumentRepository.mark_status).parameters

        # CPU-only contracts must remain synchronous
        assert not inspect.iscoroutinefunction(BaseChunker.chunk)
        assert not inspect.iscoroutinefunction(BaseScoreFusion.fuse)
        assert not inspect.iscoroutinefunction(BaseEmbeddingProvider.dimension.fget)

    def test_domain_and_ports_have_no_infrastructure_imports(self) -> None:
        forbidden = ("sqlalchemy", "asyncpg", "alembic", "kafka", "redis", "neo4j")
        src_root = Path(__file__).resolve().parents[2] / "src" / "ragforge"
        for subdir in ("domain", "ports"):
            for py_file in (src_root / subdir).glob("*.py"):
                content = py_file.read_text(encoding="utf-8")
                for mod in forbidden:
                    assert mod not in content, f"Forbidden import hint '{mod}' in {py_file}"

    @pytest.mark.asyncio
    async def test_unit_of_work_commit_and_rollback_semantics(self) -> None:
        uow_ok = _InMemoryFakeUnitOfWork()
        async with uow_ok as tx:
            await tx.commit()
        assert uow_ok.committed is True
        assert uow_ok.rolled_back is False

        uow_err = _InMemoryFakeUnitOfWork()
        with pytest.raises(RuntimeError, match="tx failure"):
            async with uow_err:
                raise RuntimeError("tx failure")
        assert uow_err.committed is False
        assert uow_err.rolled_back is True

        uow_uncommitted = _InMemoryFakeUnitOfWork()
        async with uow_uncommitted:
            pass
        assert uow_uncommitted.committed is False
        assert uow_uncommitted.rolled_back is True


class TestM10LifecycleAndCleanup:
    """Verify async count(), close(), FastAPI lifespan, and CLI shutdown cleanup."""

    @pytest.mark.asyncio
    async def test_all_local_stores_implement_async_count_and_idempotent_close(
        self, tmp_path: Path
    ) -> None:
        doc_id = uuid4()
        chunk = Chunk(
            document_id=doc_id,
            chunk_index=0,
            content="async lifecycle check",
            token_count=3,
            content_hash="h1",
            dense_vector=[1.0, 0.0],
        )

        vec = InMemoryVectorStore(dimension=2)
        await vec.upsert([chunk])
        assert await vec.count() == 1
        assert len(vec) == 1
        await vec.close()
        await vec.close()
        assert await vec.count() == 0

        lex = BM25LexicalIndex(index_file=tmp_path / "lexical.json")
        await lex.index_chunks([chunk])
        assert await lex.count() == 1
        assert len(lex) == 1
        await lex.close()
        await lex.close()
        assert await lex.count() == 1

        mem_state = InMemoryIndexStateStore()
        rec = DocumentIndexRecord(
            file_path="doc.txt",
            document_id=doc_id,
            content_hash="h1",
            indexed_at=datetime.now(UTC),
        )
        await mem_state.set(rec)
        assert await mem_state.count() == 1
        await mem_state.close()
        await mem_state.close()
        assert await mem_state.count() == 0

        json_state = JsonFileIndexStateStore(file_path=tmp_path / "state.json")
        await json_state.set(rec)
        assert await json_state.count() == 1
        await json_state.close()
        await json_state.close()
        assert await json_state.count() == 1

    def test_fastapi_lifespan_closes_registered_lexical_and_state_stores(
        self, tmp_path: Path
    ) -> None:
        settings = Settings(
            embedding_provider="deterministic",
            qdrant_vector_dimension=16,
            hybrid_enabled=True,
            default_search_strategy="hybrid",
            lexical_index_file=str(tmp_path / "api_lexical.json"),
            index_state_file=str(tmp_path / "api_state.json"),
        )
        app: FastAPI = create_app(settings=settings)
        lexical_ref: list[BaseLexicalIndex] = []
        state_ref: list[BaseIndexStateStore] = []

        @app.get("/_test_wire")
        def _wire(request: Request) -> dict[str, bool]:
            with patch("ragforge.api.dependencies.QdrantVectorStore") as mock_qdrant_cls:
                mock_vs = AsyncMock(spec=BaseVectorStore)
                mock_qdrant_cls.return_value = mock_vs
                get_vector_store(settings=settings, request=request)
            lex = get_lexical_index(settings=settings, request=request)
            state = get_state_store(settings=settings, request=request)
            assert lex is not None
            # Even if lexical close fails, state_store.close must still be awaited
            lex.close = AsyncMock(side_effect=RuntimeError("close boom"))  # type: ignore[method-assign]
            state.close = AsyncMock()  # type: ignore[method-assign]
            lexical_ref.append(lex)
            state_ref.append(state)
            return {"wired": True}

        with TestClient(app) as client:
            resp = client.get("/_test_wire")
            assert resp.status_code == 200
            assert len(app.state._closables) >= 3

        assert len(lexical_ref) == 1
        assert len(state_ref) == 1
        lexical_ref[0].close.assert_awaited_once()  # type: ignore[attr-defined]
        state_ref[0].close.assert_awaited_once()  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    async def test_cli_execute_indexing_closes_stores_on_failure_and_cancellation(
        self, tmp_path: Path
    ) -> None:
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "note.txt").write_text("hello", encoding="utf-8")

        parser = build_parser()
        args = parser.parse_args(
            [
                "index",
                str(docs_dir),
                "--in-memory",
                "--hybrid",
                "--state-file",
                str(tmp_path / "state.json"),
                "--lexical-index-file",
                str(tmp_path / "lexical.json"),
            ]
        )
        get_settings.cache_clear()
        settings = Settings(embedding_provider="deterministic", qdrant_vector_dimension=16)

        with (
            patch("ragforge.cli.InMemoryVectorStore") as mock_vs_cls,
            patch("ragforge.cli.JsonFileIndexStateStore") as mock_state_cls,
            patch("ragforge.cli.BM25LexicalIndex") as mock_lex_cls,
            patch("ragforge.cli.IndexingService") as mock_svc_cls,
        ):
            mock_vs = AsyncMock(spec=BaseVectorStore)
            mock_state = AsyncMock(spec=BaseIndexStateStore)
            mock_lex = AsyncMock(spec=BaseLexicalIndex)
            mock_vs_cls.return_value = mock_vs
            mock_state_cls.return_value = mock_state
            mock_lex_cls.return_value = mock_lex
            mock_svc_cls.return_value.index_path = AsyncMock(side_effect=asyncio.CancelledError())

            with pytest.raises(asyncio.CancelledError):
                await execute_indexing(args, settings)

            mock_lex.close.assert_awaited_once()
            mock_state.close.assert_awaited_once()
            mock_vs.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_cli_execute_evaluation_closes_stores_on_error(self, tmp_path: Path) -> None:
        dataset_file = tmp_path / "eval.json"
        dataset_file.write_text(
            '{"cases": [{"question": "q", "expected_sources": ["a.txt"]}]}',
            encoding="utf-8",
        )
        parser = build_parser()
        args = parser.parse_args(
            [
                "evaluate",
                "retrieval",
                str(dataset_file),
                "--in-memory",
                "--hybrid",
            ]
        )
        settings = Settings(embedding_provider="deterministic", qdrant_vector_dimension=16)

        with (
            patch("ragforge.cli.InMemoryVectorStore") as mock_vs_cls,
            patch("ragforge.cli.BM25LexicalIndex") as mock_lex_cls,
            patch("ragforge.cli.EvaluationRunner") as mock_runner_cls,
        ):
            mock_vs = AsyncMock(spec=BaseVectorStore)
            mock_lex = AsyncMock(spec=BaseLexicalIndex)
            mock_vs_cls.return_value = mock_vs
            mock_lex_cls.return_value = mock_lex
            mock_runner_cls.return_value.evaluate_dataset = AsyncMock(
                side_effect=RuntimeError("eval boom")
            )

            with pytest.raises(RuntimeError, match="eval boom"):
                await execute_retrieval_evaluation(args, settings)

            mock_lex.close.assert_awaited_once()
            mock_vs.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_cli_execute_indexing_closes_qdrant_client_when_init_collection_fails(
        self, tmp_path: Path
    ) -> None:
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "note.txt").write_text("hello", encoding="utf-8")

        parser = build_parser()
        args = parser.parse_args(["index", str(docs_dir)])
        settings = Settings(embedding_provider="deterministic", qdrant_vector_dimension=16)

        with (
            patch("ragforge.cli.AsyncQdrantClient") as mock_client_cls,
            patch("ragforge.cli.QdrantVectorStore") as mock_store_cls,
        ):
            mock_client = AsyncMock()
            mock_client_cls.return_value = mock_client
            mock_store_cls.return_value.init_collection = AsyncMock(
                side_effect=ConnectionError("qdrant unreachable")
            )

            with pytest.raises(ConnectionError, match="qdrant unreachable"):
                await execute_indexing(args, settings)

            mock_client.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_qdrant_in_memory_adapter_async_count_and_close_semantics(self) -> None:
        client = AsyncQdrantClient(":memory:")
        store = QdrantVectorStore(client=client, collection_name="m10_test", dimension=2)
        await store.init_collection()
        assert await store.count() == 0

        chunk = Chunk(
            document_id=uuid4(),
            chunk_index=0,
            content="qdrant async parity",
            token_count=3,
            content_hash="qh1",
            dense_vector=[1.0, 0.0],
        )
        await store.upsert([chunk])
        assert await store.count() == 1

        # External client stays open on store.close(); _close_resources closes both once
        await store.close()
        await _close_resources(store, store, client, client)

    @pytest.mark.asyncio
    async def test_close_resources_deduplicates_and_isolates_failures(self) -> None:
        failing = AsyncMock(spec=BaseLexicalIndex)
        failing.close = AsyncMock(side_effect=RuntimeError("boom"))
        healthy = AsyncMock(spec=BaseIndexStateStore)

        await _close_resources(failing, failing, healthy, healthy)
        failing.close.assert_awaited_once()
        healthy.close.assert_awaited_once()
