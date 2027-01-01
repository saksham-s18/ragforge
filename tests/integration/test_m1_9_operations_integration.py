"""M1.9 live tests on a scratch database: isolation, quotas, retention, recovery, 0008.

Everything runs in databases and Qdrant collections created here and dropped afterwards.
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from alembic import command
from alembic.config import Config
from qdrant_client import AsyncQdrantClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from ragforge.adapters.embedding_space_registry import QdrantEmbeddingSpaceRegistry
from ragforge.adapters.embeddings import DeterministicEmbeddingProvider
from ragforge.adapters.postgres import (
    PostgresOperations,
    PostgresUnitOfWork,
    create_postgres_engine,
    create_session_factory,
    ensure_tenant,
)
from ragforge.adapters.postgres.schema import SchemaBehindError, require_current_schema
from ragforge.adapters.vector_stores import QdrantVectorStore
from ragforge.api.app import create_app
from ragforge.core.config import Settings
from ragforge.domain.enums import ApiScope
from ragforge.domain.exceptions import VectorStoreConnectionError
from ragforge.services.api_credentials import ApiCredentialService
from ragforge.services.distributed_ingestion import derive_collection_uuid
from ragforge.services.reconciliation import QdrantReconciliationService
from tests.integration import test_m1_5_embedding_migration_integration as m15
from tests.integration.test_m1_2_hardening_integration import DIM, _Env, _pg_url, _qdrant_url

pytestmark = pytest.mark.integration


def _alembic(url: str) -> Config:
    cfg = Config(str(m15.REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", url)
    return cfg


@pytest.fixture
async def scratch_url() -> AsyncIterator[str]:
    """An empty database of its own: retention and quotas act on everything they find."""
    base, name = _pg_url(), f"ragforge_m19_{uuid4().hex[:10]}"
    admin = create_async_engine(m15._with_database(base, "postgres"), isolation_level="AUTOCOMMIT")
    try:
        async with admin.connect() as conn:
            await conn.execute(text(f'CREATE DATABASE "{name}"'))
    except Exception as exc:
        await admin.dispose()
        pytest.skip(f"PostgreSQL unavailable: {exc}")
    try:
        yield m15._with_database(base, name)
    finally:
        async with admin.connect() as conn:
            await conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        await admin.dispose()


@pytest.fixture
async def env(scratch_url: str) -> AsyncIterator[_Env]:
    await asyncio.to_thread(command.upgrade, _alembic(scratch_url), "head")
    engine = create_postgres_engine(database_url=scratch_url)
    client = AsyncQdrantClient(url=_qdrant_url(), check_compatibility=False, timeout=10)
    run_id = uuid4().hex[:8]
    store = QdrantVectorStore(client=client, collection_name=f"it_m19_{run_id}", dimension=DIM)
    try:
        await store.init_collection()
        yield _Env(create_session_factory(engine), store, run_id)
    finally:
        await client.delete_collection(store.collection_name)
        await client.close()
        await engine.dispose()


async def _scalar(env: _Env, sql: str, **params: Any) -> Any:
    async with env.session_factory() as session:
        value = (await session.execute(text(sql), params)).scalar()
        await session.commit()
        return value


class _Api:
    """The real application (HTTP, auth, quotas, PostgreSQL) for two tenants."""

    def __init__(self, env: _Env, url: str, **settings: Any) -> None:
        self.env = env
        base: dict[str, Any] = {
            "env": "test",
            "api_auth_required": True,
            "database_url": url,
            "qdrant_url": _qdrant_url(),
            "qdrant_collection": env.store.collection_name,
            "embedding_provider": "deterministic",
            "qdrant_vector_dimension": DIM,
            "tenant_usage_cache_seconds": 0,
        }
        self.app = create_app(Settings(_env_file=None, **{**base, **settings}))
        self.http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app, raise_app_exceptions=False),
            base_url="http://t",
        )
        self.keys: dict[UUID, str] = {}

    async def tenant(self) -> UUID:
        tid = uuid4()
        async with self.env.uow() as uow:
            await ensure_tenant(uow.session, tenant_id=tid, slug=f"t-{tid.hex[:12]}", name="t")
            await uow.commit()
        created = await ApiCredentialService(self.env.uow).create(
            tenant_id=tid, name="k", scopes=list(ApiScope), actor="test"
        )
        self.keys[tid] = created.api_key.get_secret_value()
        return tid

    async def call(self, tenant: UUID, method: str, path: str, **kw: Any) -> httpx.Response:
        return await self.http.request(
            method, f"/api/v1{path}", headers={"X-API-Key": self.keys[tenant]}, **kw
        )

    async def ingest(self, tenant: UUID, path: str = "a.md", **body: Any) -> httpx.Response:
        payload = {"source_path": path, "content": f"text of {path}", **body}
        return await self.call(tenant, "POST", "/ingest", json=payload)

    async def close(self) -> None:
        await self.http.aclose()
        for resource in getattr(self.app.state, "_closables", []):
            await resource.close()


async def test_a_tenant_cannot_occupy_or_touch_another_tenants_resources(
    env: _Env, scratch_url: str
) -> None:
    api = _Api(env, scratch_url)
    try:
        attacker, victim = await api.tenant(), await api.tenant()
        target = derive_collection_uuid(victim, env.store.collection_name)

        # Squatting the victim's derivable default collection id, before the victim uses it.
        assert (await api.ingest(attacker, collection_id=str(target))).status_code == 404
        assert await _scalar(env, "SELECT count(*) FROM collections") == 0
        created = await api.ingest(victim)
        assert created.status_code == 202, created.text
        doc = created.json()

        # Every tenant endpoint, using the victim's real identifiers.
        attempts = [
            await api.ingest(attacker, collection_id=str(target)),
            await api.ingest(attacker, collection_id=str(target), tenant_id=str(victim)),
            await api.call(
                attacker,
                "DELETE",
                f"/ingest/documents/{doc['document_id']}",
                params={"collection_id": str(target)},
            ),
            await api.call(attacker, "GET", f"/jobs/{doc['job_id']}"),
            await api.call(
                attacker, "GET", f"/jobs/{doc['job_id']}", params={"tenant_id": str(victim)}
            ),
            await api.call(attacker, "POST", f"/outbox/{doc['event_id']}/replay"),
        ]
        assert [r.status_code for r in attempts] == [404, 403, 404, 404, 403, 404]
        for response in attempts:
            assert "text of" not in response.text
        assert (
            await _scalar(env, "SELECT count(*) FROM documents WHERE deleted_at IS NOT NULL") == 0
        )
        assert (
            await _scalar(env, "SELECT count(*) FROM documents WHERE tenant_id = :t", t=attacker)
            == 0
        )
        assert (await api.call(victim, "GET", f"/jobs/{doc['job_id']}")).status_code == 200
    finally:
        await api.close()


async def test_quotas_hold_against_the_real_database(env: _Env, scratch_url: str) -> None:
    api = _Api(env, scratch_url, tenant_max_documents=2, tenant_max_collections=2)
    try:
        tenant, other = await api.tenant(), await api.tenant()
        codes = [(await api.ingest(tenant, f"{i}.md")).status_code for i in range(3)]
        assert codes == [202, 202, 403]
        assert (await api.ingest(tenant, "0.md", content="changed")).status_code == 202
        assert (await api.ingest(other)).status_code == 202
        # Deleting frees quota; a new collection counts until its own quota.
        listed = await api.ingest(tenant, "0.md", content="changed")
        deleted = await api.call(
            tenant,
            "DELETE",
            f"/ingest/documents/{listed.json()['document_id']}",
            params={"collection_id": listed.json()["collection_id"]},
        )
        assert deleted.status_code == 202
        assert (await api.ingest(tenant, "n.md", collection_name="second")).status_code == 202
        third = await api.ingest(tenant, "n.md", collection_name="third")
        assert third.status_code == 403
    finally:
        await api.close()


async def test_backlog_quota_and_gauges(env: _Env, scratch_url: str) -> None:
    api = _Api(env, scratch_url, tenant_max_pending_events=2, metrics_backlog_cache_seconds=0)
    try:
        tenant = await api.tenant()
        codes = [(await api.ingest(tenant, f"{i}.md")).status_code for i in range(3)]
        assert codes == [202, 202, 429]
        backlog = (await api.http.get("/metrics")).json()["backlog"]
        assert backlog["outbox_pending"] == 2 and backlog["jobs_unfinished"] == 2
        assert backlog["jobs_oldest_unfinished_seconds"] > 0
        await env.publish_and_deliver(tenant)
        assert (await api.ingest(tenant, "2.md")).status_code == 202
        backlog = (await api.http.get("/metrics")).json()["backlog"]
        assert backlog["outbox_pending"] == 1 and backlog["jobs_unfinished"] == 1
    finally:
        await api.close()


async def test_retention_removes_only_unreadable_history(env: _Env) -> None:
    ops = PostgresOperations(env.session_factory)
    tenant = uuid4()
    col = derive_collection_uuid(tenant, "c")
    kept = await env.ingest_doc(tenant, col, "keep.md", "first text")
    gone = await env.ingest_doc(tenant, col, "gone.md", "secret text")
    await env.publish_and_deliver(tenant)
    await env.ingest_doc(tenant, col, "keep.md", "second text")
    await env.publish_and_deliver(tenant)
    await env.ingest.delete_document(
        tenant_id=tenant, collection_id=col, document_id=gone.document_id
    )
    await env.publish_and_deliver(tenant)
    pending = await env.ingest_doc(tenant, col, "keep.md", "third text, not indexed yet")

    recent = datetime.now(UTC) - timedelta(days=1)
    assert set((await ops.apply_retention(recent, dry_run=False)).to_dict().values()) == {0}

    future = datetime.now(UTC) + timedelta(minutes=1)
    planned = await ops.apply_retention(future)
    assert planned.superseded_chunks == 1 and planned.deleted_document_chunks == 1
    assert planned.outbox_events == 4 and planned.jobs == 4
    assert await _scalar(env, "SELECT count(*) FROM chunks") == 4, "a dry run deletes nothing"
    done = await ops.apply_retention(future, dry_run=False, batch_size=1)
    assert done == planned
    assert await _scalar(env, "SELECT count(*) FROM chunks WHERE content LIKE 'secret%'") == 0
    assert await _scalar(env, "SELECT count(*) FROM outbox_events WHERE status = 'pending'") == 1
    assert await _scalar(env, "SELECT count(*) FROM indexing_jobs") == 1

    # The pipeline continues: the queued version activates, generations keep increasing,
    # and re-ingesting the deleted document starts a new generation.
    await env.publish_and_deliver(tenant)
    again = await env.ingest_doc(tenant, col, "gone.md", "back again")
    assert again.document_generation > gone.document_generation
    assert pending.document_generation > kept.document_generation
    await env.publish_and_deliver(tenant)
    contents = {p["document_id"] for p in await env.points(tenant, col)}
    assert contents == {str(kept.document_id), str(gone.document_id)}


async def test_retention_skips_collections_with_an_open_migration(env: _Env) -> None:
    ops = PostgresOperations(env.session_factory)
    tenant = uuid4()
    col = derive_collection_uuid(tenant, "c")
    for body in ("one", "two"):
        await env.ingest_doc(tenant, col, "a.md", body)
        await env.publish_and_deliver(tenant)
    future = datetime.now(UTC) + timedelta(minutes=1)
    assert (await ops.apply_retention(future)).superseded_chunks == 1
    async with env.session_factory() as session:
        spaces = [uuid4(), uuid4()]
        for n, space in enumerate(spaces):
            await session.execute(
                text(
                    "INSERT INTO embedding_spaces (id, name, provider, model, dimension, "
                    "distance, fingerprint, qdrant_collection) VALUES "
                    "(:i, :n, 'deterministic', :n, 64, 'cosine', :f, :n)"
                ),
                {"i": space, "n": f"sp{n}", "f": str(n) * 64},
            )
        await session.execute(
            text(
                "INSERT INTO embedding_migrations (id, tenant_id, collection_id, "
                "source_generation, target_generation, source_space_id, target_space_id, "
                "status, requested_by) VALUES (:i, :t, :c, 1, 2, :a, :b, 'running', 'test')"
            ),
            {"i": uuid4(), "t": tenant, "c": col, "a": spaces[0], "b": spaces[1]},
        )
        await session.commit()
    assert set((await ops.apply_retention(future)).to_dict().values()) == {0}


async def test_qdrant_is_rebuilt_from_postgresql_after_total_loss(env: _Env) -> None:
    ops = PostgresOperations(env.session_factory)
    expected: dict[UUID, set[str]] = {}
    for _ in range(2):
        tenant = uuid4()
        col = derive_collection_uuid(tenant, "c")
        docs = [await env.ingest_doc(tenant, col, f"{i}.md", f"text {i}") for i in range(7)]
        await env.publish_and_deliver(tenant)
        await env.ingest.delete_document(
            tenant_id=tenant, collection_id=col, document_id=docs[0].document_id
        )
        await env.publish_and_deliver(tenant)
        expected[tenant] = {str(d.document_id) for d in docs[1:]}
    await env.store._client.delete_collection(env.store.collection_name)

    batches: list[int] = []

    class _Recording(DeterministicEmbeddingProvider):
        async def embed_texts(self, texts: Any) -> Any:
            batches.append(len(texts))
            return await super().embed_texts(texts)

    fresh = QdrantVectorStore(
        client=env.store._client, collection_name=env.store.collection_name, dimension=DIM
    )
    await fresh.init_collection()
    service = QdrantReconciliationService(
        env.uow, fresh, embedding_provider=_Recording(dimension=DIM), batch_size=4
    )
    collections = await ops.list_collections()
    assert {t for t, _ in collections} == set(expected)
    for tenant, col in collections:
        report = await service.reconcile_collection(tenant, col, repair=True)
        assert report.repaired_missing == 6
        assert {p["document_id"] for p in await env.points(tenant, col)} == expected[tenant]
        assert (await service.reconcile_collection(tenant, col)).total_discrepancies == 0
    assert batches == [4, 2, 4, 2], "repair must embed in bounded batches"


async def test_revision_0008_roundtrip_and_interrupted_build(scratch_url: str) -> None:
    cfg = _alembic(scratch_url)
    names = (
        "SELECT array_agg(indexname::text ORDER BY indexname) FROM pg_indexes "
        "WHERE indexname LIKE 'idx_outbox%' OR indexname LIKE 'idx_indexing%'"
    )
    await asyncio.to_thread(command.upgrade, cfg, "20261222_0007")
    engine = create_async_engine(scratch_url, poolclass=NullPool, isolation_level="AUTOCOMMIT")
    try:
        async with engine.connect() as conn:
            before = (await conn.execute(text(names))).scalar_one()
            # What an interrupted CREATE INDEX CONCURRENTLY leaves behind.
            await conn.execute(
                text("CREATE INDEX idx_outbox_events_tenant_open ON outbox_events (tenant_id)")
            )
            await conn.execute(
                text(
                    "UPDATE pg_index SET indisvalid = false WHERE indexrelid = "
                    "'idx_outbox_events_tenant_open'::regclass"
                )
            )
        await asyncio.to_thread(command.upgrade, cfg, "head")
        async with engine.connect() as conn:
            invalid = "SELECT count(*) FROM pg_index WHERE NOT indisvalid"
            assert (await conn.execute(text(invalid))).scalar_one() == 0
            after = (await conn.execute(text(names))).scalar_one()
            assert len(after) == len(before) + 5
        await asyncio.to_thread(command.check, cfg)
        await asyncio.to_thread(command.downgrade, cfg, "20261222_0007")
        async with engine.connect() as conn:
            assert (await conn.execute(text(names))).scalar_one() == before
        await asyncio.to_thread(command.upgrade, cfg, "head")
    finally:
        await engine.dispose()


async def test_fair_claim_uses_the_open_event_index(env: _Env) -> None:
    """The claim must not degrade into reading finished history."""
    from ragforge.adapters.postgres.repositories import _FAIR_RANKING

    tenant = uuid4()
    await env.ingest_doc(tenant, derive_collection_uuid(tenant, "c"), "a.md", "x")
    async with PostgresUnitOfWork(env.session_factory) as uow:
        await uow.session.execute(
            text(
                "INSERT INTO outbox_events (event_id, tenant_id, collection_id, aggregate_type,"
                " aggregate_id, event_type, idempotency_key, status, processed_at) "
                "SELECT gen_random_uuid(), tenant_id, id, 'document', "
                "gen_random_uuid(), 'upsert_version_chunks', 'h' || g, 'completed', now() "
                "FROM collections, generate_series(1, 20000) g"
            )
        )
        await uow.commit()
    async with env.session_factory() as session:
        await session.execute(text("ANALYZE outbox_events"))
        params = {"claim_now": datetime.now(UTC), "per_tenant": 32, "candidates": 512}
        rows = (await session.execute(_FAIR_RANKING, params)).all()
        assert [r[1] for r in rows] == [1]
        plan = "\n".join(
            row[0]
            for row in await session.execute(text(f"EXPLAIN {_FAIR_RANKING.element.text}"), params)
        )
        await session.commit()
    assert "idx_outbox_events_tenant_open" in plan
    assert "Seq Scan on outbox_events" not in plan


async def test_schema_gate_and_readiness(scratch_url: str) -> None:
    engine = create_postgres_engine(database_url=scratch_url)
    sessions = create_session_factory(engine)

    async def gate() -> None:
        async with sessions() as session:
            await require_current_schema(session)

    try:
        with pytest.raises(SchemaBehindError, match="no revision"):
            await gate()  # never migrated
        await asyncio.to_thread(command.upgrade, _alembic(scratch_url), "20261222_0007")
        with pytest.raises(SchemaBehindError, match="0007"):
            await gate()

        app = create_app(
            Settings(
                _env_file=None,
                env="test",
                database_url=scratch_url,
                qdrant_url=_qdrant_url(),
                embedding_provider="deterministic",
                qdrant_vector_dimension=DIM,
            )
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            before = await http.get("/health/ready")
            assert before.status_code == 503, before.text
            await asyncio.to_thread(command.upgrade, _alembic(scratch_url), "head")
            await gate()
            await asyncio.sleep(1.1)  # answers are shared for a second
            after = await http.get("/health/ready")
            assert after.json()["checks"]["postgres"] == "ok", after.text

        # The previous release meets the next release's schema on every rolling deploy.
        async with sessions() as session:
            await session.execute(text("UPDATE alembic_version SET version_num = '20991231_9999'"))
            await session.commit()
        await gate()
    finally:
        await engine.dispose()


async def test_concurrent_migrations_wait_for_each_other(scratch_url: str) -> None:
    """Two deployments start 'alembic upgrade head' at once: both succeed."""

    async def upgrade() -> tuple[int, str]:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "alembic",
            "upgrade",
            "head",
            cwd=m15.REPO_ROOT,
            env={**os.environ, "RAGFORGE_DATABASE_URL": scratch_url},
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await process.communicate()
        assert process.returncode is not None
        return process.returncode, stderr.decode(errors="replace")[-2000:]

    results = await asyncio.gather(*(upgrade() for _ in range(3)))
    assert [code for code, _ in results] == [0, 0, 0], results


async def test_requeue_publishes_unfinished_jobs_again(env: _Env, scratch_url: str) -> None:
    api = _Api(env, scratch_url)
    try:
        tenant = await api.tenant()
        jobs: dict[str, str] = {}
        for name in ("lost", "done", "fresh"):
            response = await api.ingest(tenant, f"{name}.md")
            assert response.status_code == 202, response.text
            jobs[name] = response.json()["job_id"]
        operations = PostgresOperations(env.session_factory)
        now = datetime.now(UTC)
        async with env.session_factory() as session:
            await session.execute(
                text("UPDATE outbox_events SET status = 'completed', processed_at = :old"),
                {"old": now - timedelta(hours=2)},
            )
            await session.execute(
                text(
                    "UPDATE outbox_events SET processed_at = :now WHERE payload->>'job_id' = :job"
                ),
                {"now": now, "job": jobs["fresh"]},
            )
            await session.execute(
                text("UPDATE indexing_jobs SET status = 'completed' WHERE id = CAST(:job AS uuid)"),
                {"job": jobs["done"]},
            )
            await session.commit()
        cutoff = now - timedelta(hours=1)
        assert await operations.requeue_unfinished(cutoff, batch_size=1) == 1
        assert await operations.requeue_unfinished(cutoff) == 0  # nothing left to requeue
        async with env.session_factory() as session:
            pending = await session.execute(
                text("SELECT payload->>'job_id' FROM outbox_events WHERE status = 'pending'")
            )
            assert list(pending.scalars()) == [jobs["lost"]]
    finally:
        await api.close()


async def test_running_worker_survives_the_loss_of_its_index(env: _Env, scratch_url: str) -> None:
    """The collection disappears under a running worker: nothing is dead-lettered."""
    api = _Api(env, scratch_url)
    try:
        tenant = await api.tenant()
        registry = QdrantEmbeddingSpaceRegistry(env.store._client)  # as the real worker has
        worker, consumer = env.worker(space_registry=registry)
        assert (await api.ingest(tenant, "a.md")).status_code == 202
        await env.deliver(await env.publish(tenant), (worker, consumer))

        await env.store._client.delete_collection(env.store.collection_name)
        assert (await api.ingest(tenant, "b.md")).status_code == 202
        events = await env.publish(tenant)
        consumer.feed(events)
        committed = len(consumer.committed)
        with pytest.raises(VectorStoreConnectionError):
            await worker.process_once()  # what run() catches: rewind, back off, poll again
        assert len(consumer.committed) == committed
        await env.deliver(events, (worker, consumer))

        async def count(table: str, status: str) -> Any:
            return await _scalar(env, f"SELECT count(*) FROM {table} WHERE status = '{status}'")

        assert await count("outbox_events", "dead_letter") == 0
        assert await count("indexing_jobs", "failed") == 0
        assert await count("indexing_jobs", "completed") == 2
    finally:
        await api.close()


async def test_largest_accepted_document_is_stored_and_indexed_completely(
    env: _Env, scratch_url: str
) -> None:
    """More chunks than fit into one INSERT statement (32767 parameters)."""
    api = _Api(env, scratch_url)
    try:
        tenant = await api.tenant()
        words = " ".join(f"word{i}" for i in range(12))
        limit = Settings(_env_file=None).max_document_chars
        content = "\n\n".join([words] * (limit // (len(words) + 2)))
        response = await api.ingest(tenant, "big.md", content=content)
        assert response.status_code == 202, response.text
        stored = await _scalar(env, "SELECT count(*) FROM chunks")
        assert stored == response.json()["chunk_count"] > 1927

        registry = QdrantEmbeddingSpaceRegistry(env.store._client)
        await env.deliver(await env.publish(tenant), env.worker(space_registry=registry))
        assert await _scalar(env, "SELECT last_error FROM outbox_events") is None
        assert await _scalar(env, "SELECT status FROM indexing_jobs") == "completed"
        points = await env.points(tenant, UUID(response.json()["collection_id"]))
        assert len(points) == stored
    finally:
        await api.close()
