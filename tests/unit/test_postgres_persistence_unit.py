from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

from ragforge.adapters.postgres import (
    PostgresConcurrencyError,
    PostgresConnectionError,
    PostgresIntegrityError,
    PostgresPersistenceError,
    PostgresUnitOfWork,
    create_postgres_engine,
    normalize_postgres_url,
    translate_postgres_error,
)
from ragforge.adapters.postgres.mapping import (
    chunk_from_orm,
    document_from_orm,
    ensure_utc,
    envelope_payload_to_dict,
    job_from_orm,
    outbox_from_orm,
    version_from_orm,
)
from ragforge.adapters.postgres.models import (
    Base,
    ChunkORM,
    DocumentORM,
    DocumentVersionORM,
    IndexingJobORM,
    OutboxEventORM,
)
from ragforge.core.config import Settings
from ragforge.domain.enums import (
    DocumentLifecycleStatus,
    DocumentVersionStatus,
    IndexingJobStatus,
    IndexingJobType,
    MimeType,
    OutboxEventStatus,
    OutboxEventType,
)
from ragforge.domain.exceptions import ConfigurationError
from ragforge.domain.models import EventEnvelope, StoredDocumentRecord


class TestPostgresConfigurationAndEngine:
    """Verify PostgreSQL URL normalization, secret handling, and lazy engine creation."""

    def test_normalize_postgres_url_variants(self) -> None:
        assert (
            normalize_postgres_url("postgresql+asyncpg://user:pass@localhost:5432/ragforge")
            == "postgresql+asyncpg://user:pass@localhost:5432/ragforge"
        )
        assert (
            normalize_postgres_url("postgresql://user:pass@localhost:5432/ragforge")
            == "postgresql+asyncpg://user:pass@localhost:5432/ragforge"
        )
        assert (
            normalize_postgres_url("postgres://user:pass@localhost:5432/ragforge")
            == "postgresql+asyncpg://user:pass@localhost:5432/ragforge"
        )

        for bad_url in ["   ", "sqlite:///test.db", "sqlite+aiosqlite:///:memory:", "mysql://x/y"]:
            with pytest.raises(ConfigurationError):
                normalize_postgres_url(bad_url)

    def test_create_postgres_engine_unwraps_secret_without_connecting(self) -> None:
        secret_dsn = "postgresql+asyncpg://appuser:supersecret@db.internal:5432/ragforge"
        settings = Settings(
            database_url=secret_dsn,
            database_pool_size=7,
            database_max_overflow=11,
            database_pool_timeout=15.0,
            database_pool_recycle=900,
        )
        with patch("ragforge.adapters.postgres.engine.create_async_engine") as mock_create:
            mock_engine = MagicMock()
            mock_create.return_value = mock_engine
            engine = create_postgres_engine(settings)

        assert engine is mock_engine
        args, kwargs = mock_create.call_args
        assert args[0] == secret_dsn
        assert kwargs["pool_size"] == 7
        assert kwargs["max_overflow"] == 11
        assert kwargs["pool_timeout"] == 15.0
        assert kwargs["pool_recycle"] == 900
        assert kwargs["pool_pre_ping"] is True
        assert "supersecret" not in repr(settings)

        with pytest.raises(ConfigurationError, match="RAGFORGE_DATABASE_URL"):
            create_postgres_engine(Settings(database_url=None))


class TestPostgresMetadataAndMapping:
    """Verify M1.1 declarative metadata, Alembic scripts, and ORM/domain mappers."""

    def test_orm_metadata_matches_m1_1_architecture(self) -> None:
        tables = Base.metadata.tables
        assert set(tables.keys()) == {
            "tenants",
            "collections",
            "documents",
            "document_versions",
            "chunks",
            "indexing_jobs",
            "outbox_events",
            "api_credentials",
            "api_credential_events",
            "usage_rollups",
            "embedding_spaces",
            "collection_generation_spaces",
            "embedding_migrations",
        }
        assert "schema_migrations" not in tables

        chunk_cols = set(tables["chunks"].columns.keys())
        assert "search_tsv" in chunk_cols
        assert "dense_vector" not in chunk_cols
        assert "vector" not in chunk_cols

        chunk_indexes = {idx.name for idx in tables["chunks"].indexes}
        assert "idx_chunks_tenant_doc_gen" in chunk_indexes

        outbox_fks = {fk.name: fk for fk in tables["outbox_events"].foreign_key_constraints}
        assert outbox_fks["fk_outbox_events_tenant_collection"].ondelete == "RESTRICT"

        doc_checks = {ck.name for ck in tables["documents"].constraints}
        assert "ck_documents_deleted_status_consistency" in doc_checks

        job_indexes = {idx.name: idx for idx in tables["indexing_jobs"].indexes}
        assert "idx_indexing_jobs_one_running_per_collection" in job_indexes
        assert job_indexes["idx_indexing_jobs_one_running_per_collection"].unique is True

    def test_stored_document_record_deleted_status_consistency(self) -> None:
        tid = uuid4()
        cid = uuid4()
        with pytest.raises(ValidationError, match="deleted_at must be set"):
            StoredDocumentRecord(
                tenant_id=tid,
                collection_id=cid,
                canonical_source_path="docs/a.md",
                title="a.md",
                mime_type=MimeType.MARKDOWN,
                status=DocumentLifecycleStatus.DELETED,
                deleted_at=None,
            )
        with pytest.raises(ValidationError, match="status must be 'deleted'"):
            StoredDocumentRecord(
                tenant_id=tid,
                collection_id=cid,
                canonical_source_path="docs/a.md",
                title="a.md",
                mime_type=MimeType.MARKDOWN,
                status=DocumentLifecycleStatus.ACTIVE,
                deleted_at=datetime.now(UTC),
            )

    def test_alembic_script_directory_loads_single_head(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        alembic_ini = repo_root / "alembic.ini"
        assert alembic_ini.is_file()

        cfg = Config(str(alembic_ini))
        script_dir = ScriptDirectory.from_config(cfg)
        heads = script_dir.get_heads()
        assert heads == ["20261225_0009"]
        assert script_dir.get_revision("20261225_0009").down_revision == "20261223_0008"
        assert script_dir.get_revision("20261223_0008").down_revision == "20261222_0007"
        assert script_dir.get_revision("20261222_0007").down_revision == "20261221_0006"
        assert script_dir.get_revision("20261221_0006").down_revision == "20261221_0005"
        assert script_dir.get_revision("20261221_0005").down_revision == "20261220_0004"
        assert script_dir.get_revision("20261220_0004").down_revision == "20261214_0003"
        assert script_dir.get_revision("20261214_0003").down_revision == "20261211_0002"

    def test_orm_domain_mapping_preserves_utc_and_frozen_payloads(self) -> None:
        tenant_id = uuid4()
        collection_id = uuid4()
        doc_id = uuid4()
        ver_id = uuid4()
        naive_ts = datetime(2026, 12, 11, 10, 0, 0)
        assert ensure_utc(naive_ts).tzinfo == UTC

        doc_orm = DocumentORM(
            id=doc_id,
            tenant_id=tenant_id,
            collection_id=collection_id,
            canonical_source_path="docs/a.md",
            title="a.md",
            mime_type=MimeType.MARKDOWN.value,
            status=DocumentLifecycleStatus.ACTIVE.value,
            current_version_id=ver_id,
            active_generation=1,
            metadata_json={"source": "local"},
            deleted_at=None,
            created_at=naive_ts,
            updated_at=naive_ts,
        )
        doc_domain = document_from_orm(doc_orm)
        assert doc_domain.created_at.tzinfo == UTC
        assert doc_domain.metadata == {"source": "local"}

        ver_orm = DocumentVersionORM(
            id=ver_id,
            tenant_id=tenant_id,
            collection_id=collection_id,
            document_id=doc_id,
            collection_generation=1,
            generation=1,
            content_hash="sha256:abc",
            indexing_fingerprint="fp:1",
            identity_version=2,
            chunk_count=1,
            status=DocumentVersionStatus.ACTIVE.value,
            source_size_bytes=42,
            metadata_json={"chunk_size": 512},
            created_at=naive_ts,
            activated_at=naive_ts,
        )
        ver_domain = version_from_orm(ver_orm)
        assert ver_domain.activated_at is not None and ver_domain.activated_at.tzinfo == UTC

        chunk_orm = ChunkORM(
            id=uuid4(),
            tenant_id=tenant_id,
            collection_id=collection_id,
            document_id=doc_id,
            version_id=ver_id,
            collection_generation=1,
            generation=1,
            chunk_index=0,
            content="chunk body",
            content_hash="ch:1",
            token_count=2,
            page_number=1,
            section_header="Intro",
            start_char_idx=0,
            end_char_idx=10,
            extra={"k": "v"},
            created_at=naive_ts,
        )
        chunk_domain = chunk_from_orm(chunk_orm)
        assert chunk_domain.metadata.section_header == "Intro"
        assert chunk_domain.metadata.extra == {"k": "v"}

        job_orm = IndexingJobORM(
            id=uuid4(),
            tenant_id=tenant_id,
            collection_id=collection_id,
            job_type=IndexingJobType.INDEX_PATH.value,
            status=IndexingJobStatus.PENDING.value,
            target_path="/docs",
            idempotency_key="job:1",
            options={"force": True},
            stats={},
            error_message=None,
            attempts=0,
            max_attempts=3,
            next_attempt_at=naive_ts,
            locked_by=None,
            locked_until=None,
            correlation_id=None,
            created_at=naive_ts,
            started_at=None,
            completed_at=None,
        )
        job_domain = job_from_orm(job_orm)
        assert job_domain.idempotency_key == "job:1"
        assert job_domain.next_attempt_at.tzinfo == UTC

        env = EventEnvelope(
            event_type=OutboxEventType.UPSERT_VERSION_CHUNKS,
            aggregate_type="document",
            aggregate_id=doc_id,
            tenant_id=tenant_id,
            collection_id=collection_id,
            generation=1,
            idempotency_key="env:1",
            payload={"nested": {"flag": True}, "ids": [1, 2]},
        )
        assert envelope_payload_to_dict(env) == {"nested": {"flag": True}, "ids": [1, 2]}

        outbox_orm = OutboxEventORM(
            sequence_id=7,
            event_id=env.event_id,
            schema_version=env.schema_version,
            tenant_id=tenant_id,
            collection_id=collection_id,
            collection_generation=1,
            aggregate_type="document",
            aggregate_id=doc_id,
            generation=1,
            event_type=OutboxEventType.UPSERT_VERSION_CHUNKS.value,
            idempotency_key="env:1",
            correlation_id=None,
            causation_id=None,
            occurred_at=naive_ts,
            payload={"nested": {"flag": True}, "ids": [1, 2]},
            status=OutboxEventStatus.PENDING.value,
            attempts=0,
            max_attempts=5,
            next_attempt_at=naive_ts,
            locked_by=None,
            locked_until=None,
            last_error=None,
            created_at=naive_ts,
            processed_at=None,
        )
        outbox_domain = outbox_from_orm(outbox_orm)
        assert outbox_domain.sequence_id == 7
        assert outbox_domain.envelope.payload["nested"]["flag"] is True


class TestPostgresExceptionsAndUnitOfWork:
    """Verify SQLAlchemy exception mapping and Unit of Work session ownership semantics."""

    def test_translate_postgres_error_maps_sqlstates_without_secret_leakage(self) -> None:
        class _FakeOrig(Exception):
            def __init__(self, sqlstate: str) -> None:
                self.sqlstate = sqlstate

        unique_err = IntegrityError("INSERT ... secret_param", {}, _FakeOrig("23505"))
        mapped_unique = translate_postgres_error(unique_err, operation="doc.upsert")
        assert isinstance(mapped_unique, PostgresIntegrityError)
        assert "secret_param" not in str(mapped_unique)

        deadlock_err = OperationalError("UPDATE ...", {}, _FakeOrig("40P01"))
        assert isinstance(
            translate_postgres_error(deadlock_err, operation="job.claim"),
            PostgresConcurrencyError,
        )

        conn_err = OperationalError("connect", {}, _FakeOrig("08006"))
        assert isinstance(
            translate_postgres_error(conn_err, operation="health"),
            PostgresConnectionError,
        )

        generic_err = RuntimeError("internal detail")
        assert isinstance(
            translate_postgres_error(generic_err, operation="op"),
            PostgresPersistenceError,
        )

    @pytest.mark.asyncio
    async def test_unit_of_work_shared_session_rollback_and_close(self) -> None:
        mock_session = AsyncMock(spec=AsyncSession)
        factory = MagicMock(return_value=mock_session)
        uow = PostgresUnitOfWork(factory)

        # Unentered access rejected
        with pytest.raises(RuntimeError, match="not entered"):
            _ = uow.documents

        # Uncommitted normal exit triggers rollback and close
        async with uow as tx:
            assert tx.documents._session is mock_session  # type: ignore[attr-defined]
            assert tx.versions._session is mock_session  # type: ignore[attr-defined]
            assert tx.chunks._session is mock_session  # type: ignore[attr-defined]
            assert tx.jobs._session is mock_session  # type: ignore[attr-defined]
            assert tx.outbox._session is mock_session  # type: ignore[attr-defined]

        mock_session.commit.assert_not_awaited()
        mock_session.rollback.assert_awaited_once()
        mock_session.close.assert_awaited_once()

        # Explicit commit skips rollback and closes session once
        mock_session_ok = AsyncMock(spec=AsyncSession)
        uow_ok = PostgresUnitOfWork(MagicMock(return_value=mock_session_ok))
        async with uow_ok as tx:
            await tx.commit()

        mock_session_ok.commit.assert_awaited_once()
        mock_session_ok.rollback.assert_not_awaited()
        mock_session_ok.close.assert_awaited_once()

        # Exception during body triggers rollback and closes session
        mock_session_err = AsyncMock(spec=AsyncSession)
        uow_err = PostgresUnitOfWork(MagicMock(return_value=mock_session_err))
        with pytest.raises(ValueError, match="boom"):
            async with uow_err:
                raise ValueError("boom")

        mock_session_err.commit.assert_not_awaited()
        mock_session_err.rollback.assert_awaited_once()
        mock_session_err.close.assert_awaited_once()

        # Re-entrant context entry on the same UoW instance must fail cleanly
        mock_session_re = AsyncMock(spec=AsyncSession)
        uow_re = PostgresUnitOfWork(MagicMock(return_value=mock_session_re))
        async with uow_re:
            with pytest.raises(RuntimeError, match="re-entrant"):
                async with uow_re:
                    pass
