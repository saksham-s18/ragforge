"""Live PostgreSQL + Qdrant tests for M1.6 production hardening.

Interleavings are injected deterministically through real code paths (an activation
run from inside a repair upsert, a switch run from inside a retrieval channel), never
with sleeps. Reuses the M1.5 migration harness: real outbox, workers, Qdrant indexes.
"""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import Any
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from qdrant_client import models
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import create_async_engine

from ragforge.adapters.embedding_space_registry import QdrantEmbeddingSpaceRegistry
from ragforge.adapters.fusion import ReciprocalRankFusion
from ragforge.adapters.postgres import PostgresTenantChunkAuthority
from ragforge.domain.enums import EmbeddingMigrationStatus, SearchStrategy
from ragforge.domain.exceptions import (
    EmbeddingMigrationNotReadyError,
    EmbeddingMigrationStateError,
    RetrievalConsistencyError,
    VectorStoreError,
)
from ragforge.domain.models import RetrievedChunk, TenantContext, TenantScope
from ragforge.services.embedding_migration import EmbeddingMigrationService
from ragforge.services.reconciliation import QdrantReconciliationService
from ragforge.services.retrieval import RetrievalService
from tests.integration import test_m1_5_embedding_migration_integration as m15
from tests.integration.test_m1_2_hardening_integration import _Env, _pg_url

env = m15.env
m = m15.m
_M = m15._M

pytestmark = pytest.mark.integration


async def _sql(env: _Env, statement: str, **params: Any) -> None:
    """Run one statement in its own transaction (a trigger error rolls it back)."""
    async with env.session_factory() as session:
        await session.execute(text(statement), params)
        await session.commit()


async def _scalar(env: _Env, statement: str, **params: Any) -> Any:
    async with env.session_factory() as session:
        value = (await session.execute(text(statement), params)).scalar()
        await session.commit()
    return value


async def _epoch(env: _Env, tenant: UUID, col: UUID) -> int:
    return int(
        await _scalar(
            env,
            "SELECT serving_epoch FROM collections WHERE tenant_id=:t AND id=:c",
            t=tenant,
            c=col,
        )
    )


async def _built(m: _M, n: int = 3) -> tuple[UUID, UUID, Any]:
    """A collection with ``n`` docs and a fully built, verified (not activated) migration."""
    tenant, col = uuid4(), uuid4()
    await m.seed(tenant, col, n=n)
    migration = await m.start(tenant, col)
    await m.pump(tenant)
    assert (await m.svc.verify(migration.id)).complete
    return tenant, col, migration


# --------------------------------------------------------------------------------------
# B. Database-level immutability and lifecycle guards (migration 20261221_0005)
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_db_refuses_embedding_space_identity_changes_but_allows_retirement(
    m: _M, env: _Env
) -> None:
    space = await m.space(8, "imm")
    for column, value in (
        ("provider", "'other'"),
        ("model", "'other'"),
        ("model_revision", "'r2'"),
        ("dimension", "dimension + 1"),
        ("distance", "'dot'"),
        ("fingerprint", f"'{'0' * 64}'"),
        ("qdrant_collection", "'elsewhere'"),
        ("created_at", "created_at - interval '1 day'"),
    ):
        with pytest.raises(DBAPIError, match="identity is immutable"):
            await _sql(
                env, f"UPDATE embedding_spaces SET {column} = {value} WHERE id=:i", i=space.id
            )
    # Renaming is not an identity change.
    await _sql(env, "UPDATE embedding_spaces SET name = name || '-r' WHERE id=:i", i=space.id)

    # The application's retirement transition is permitted ...
    retired = await m.svc.retire_space(f"{space.name}-r")
    assert retired.retired_at is not None
    # ... and final: no reactivation, no rewriting the retirement time.
    with pytest.raises(DBAPIError, match="retirement is final"):
        await _sql(
            env,
            "UPDATE embedding_spaces SET status='active', retired_at=NULL WHERE id=:i",
            i=space.id,
        )
    with pytest.raises(DBAPIError, match="retirement is final"):
        await _sql(env, "UPDATE embedding_spaces SET retired_at=now() WHERE id=:i", i=space.id)
    # Application code and the trigger agree: the record is unchanged.
    assert (await m.svc.get_space(space.id)).spec == space.spec


@pytest.mark.asyncio
async def test_db_enforces_migration_lifecycle_bindings_and_serving_epoch(m: _M, env: _Env) -> None:
    tenant, col, migration = await _built(m, n=2)
    mid = migration.id
    for statement in (
        "UPDATE embedding_migrations SET status='completed' WHERE id=:i",
        "UPDATE embedding_migrations SET status='aborted' WHERE id=:i",
    ):
        with pytest.raises(DBAPIError, match="illegal embedding migration transition"):
            await _sql(env, statement, i=mid)
    for column, value in (
        ("target_generation", "target_generation + 5"),
        ("source_space_id", ":other"),
        ("collection_id", ":other"),
    ):
        with pytest.raises(DBAPIError, match="identity is immutable"):
            await _sql(
                env,
                f"UPDATE embedding_migrations SET {column} = {value} WHERE id=:i",
                i=mid,
                other=m.tgt.id if column == "source_space_id" else uuid4(),
            )
    # Bookkeeping fields stay writable.
    await _sql(env, "UPDATE embedding_migrations SET last_error='probe' WHERE id=:i", i=mid)

    with pytest.raises(DBAPIError, match="bindings are immutable"):
        await _sql(
            env,
            "UPDATE collection_generation_spaces SET embedding_space_id=:s "
            "WHERE tenant_id=:t AND collection_id=:c AND collection_generation=2",
            s=m.src.id,
            t=tenant,
            c=col,
        )
    with pytest.raises(DBAPIError, match="maintained by the database"):
        await _sql(
            env,
            "UPDATE collections SET serving_epoch = serving_epoch + 7 WHERE id=:c",
            c=col,
        )
    epoch = await _epoch(env, tenant, col)
    await _sql(env, "UPDATE collections SET updated_at = now() WHERE id=:c", c=col)
    assert await _epoch(env, tenant, col) == epoch  # non-serving updates keep the epoch

    # Every permitted lifecycle edge still works through the service.
    activated = await m.svc.activate(mid)
    assert activated.status == EmbeddingMigrationStatus.ACTIVATED
    with pytest.raises(DBAPIError, match="write-once"):
        await _sql(env, "UPDATE embedding_migrations SET activated_at=now() WHERE id=:i", i=mid)
    assert (await m.svc.rollback(mid)).status == EmbeddingMigrationStatus.ROLLED_BACK
    assert (await m.svc.retire(mid)).status == EmbeddingMigrationStatus.ABORTED
    with pytest.raises(DBAPIError, match="illegal embedding migration transition"):
        await _sql(env, "UPDATE embedding_migrations SET status='running' WHERE id=:i", i=mid)


# --------------------------------------------------------------------------------------
# D. Serving epoch
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_serving_epoch_advances_on_every_switch_including_aba(m: _M, env: _Env) -> None:
    tenant, col, migration = await _built(m, n=2)
    authority = PostgresTenantChunkAuthority(m.base.uow)
    ctx = TenantContext(tenant_id=tenant, collection_id=col)
    before = await authority.resolve_scope(ctx)

    await m.svc.activate(migration.id)
    during = await authority.resolve_scope(ctx)
    await m.svc.rollback(migration.id)
    after = await authority.resolve_scope(ctx)

    assert during.serving_epoch == before.serving_epoch + 1
    assert after.serving_epoch == before.serving_epoch + 2
    # A -> B -> A: everything but the epoch is identical again.
    assert after.model_dump(exclude={"serving_epoch"}) == before.model_dump(
        exclude={"serving_epoch"}
    )
    assert not RetrievalService._same_serving_epoch(before, after)


class _SwitchingAuthority(PostgresTenantChunkAuthority):
    """Runs ``switch`` around the first retrieval channel call (a deterministic race)."""

    def __init__(
        self, uow: Any, switch: Callable[[Callable[[], Awaitable[Any]]], Awaitable[Any]]
    ) -> None:
        super().__init__(uow)
        self._switch = switch
        self._pending = True
        self.resolutions = 0

    async def resolve_scope(self, context: TenantContext) -> TenantScope:
        self.resolutions += 1
        return await super().resolve_scope(context)

    async def _maybe_switch(self, call: Callable[[], Awaitable[Any]]) -> Any:
        if self._pending:
            self._pending = False
            return await self._switch(call)
        return await call()

    async def authorize_candidates(
        self, scope: TenantScope, candidates: Sequence[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        parent = super().authorize_candidates
        return await self._maybe_switch(lambda: parent(scope, candidates))  # type: ignore[no-any-return]

    async def lexical_search(
        self, scope: TenantScope, query: str, top_k: int
    ) -> list[RetrievedChunk]:
        parent = super().lexical_search
        return await self._maybe_switch(lambda: parent(scope, query, top_k))  # type: ignore[no-any-return]


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", list(m15.STRATEGIES))
async def test_activation_and_rollback_during_one_query_is_detected(
    m: _M, strategy: SearchStrategy
) -> None:
    """Regression (ABA): the serving generation goes 1 -> 2 -> 1 while a query runs.

    The channel executed inside the window is authorized against generation 1 while
    generation 2 serves, so it finds nothing. Before M1.6 the final check saw the same
    generation and space as at the start and returned that empty/partial result.
    """
    tenant, col, migration = await _built(m, n=3)
    ctx = TenantContext(tenant_id=tenant, collection_id=col)
    expected = await m.search(tenant, col, "orbital lattice", strategy)
    assert len({str(r.chunk.document_id) for r in expected}) == 3

    async def activate_then_roll_back(call: Callable[[], Awaitable[Any]]) -> Any:
        await m.svc.activate(migration.id)
        try:
            return await call()
        finally:
            await m.svc.rollback(migration.id)

    authority = _SwitchingAuthority(m.base.uow, activate_then_roll_back)
    service = RetrievalService(
        embedding_provider=m.base.embedder,
        vector_store=m.base.store,
        fusion=ReciprocalRankFusion(),
        chunk_authority=authority,
        space_registry=m.registry,
    )
    results = await service.retrieve(
        "orbital lattice", top_k=50, search_strategy=strategy, tenant=ctx
    )
    assert authority.resolutions == 3, "the A->B->A switch was not detected"
    assert {r.chunk.id for r in results} == {r.chunk.id for r in expected}
    assert (await m.svc.get(migration.id)).status == EmbeddingMigrationStatus.ROLLED_BACK


# --------------------------------------------------------------------------------------
# A. Reconciliation repair racing an activation
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reconciliation_repair_racing_activation_keeps_the_rollback_target_complete(
    m: _M,
) -> None:
    """Regression: a repair of the serving generation commits while an activation lands.

    The repaired generation becomes the retained rollback target. The M1.5 compensation
    treated every non-active generation as superseded and deleted the repaired points,
    leaving the rollback target incomplete (rollback then refused, or served gaps).
    """
    tenant, col, migration = await _built(m, n=3)
    src_store = await m.store(m.src)
    points = await src_store.list_point_identities(tenant_id=tenant, collection_id=col)
    victim = points[0][0]
    await m.client.delete(
        m.src.qdrant_collection,
        points_selector=models.PointIdsList(points=[str(victim)]),
        wait=True,
    )

    racing = QdrantEmbeddingSpaceRegistry(m.client)
    racing_store = (await racing.runtime(m.src)).store
    real_upsert = racing_store.upsert_version_points

    async def upsert_then_activate(chunks: Any, vectors: Any) -> list[UUID]:
        upserted = await real_upsert(chunks, vectors)
        # Activation commits between the repair upsert and its compensation check.
        await m.svc.activate(migration.id)
        return upserted

    racing_store.upsert_version_points = upsert_then_activate  # type: ignore[method-assign]
    service = QdrantReconciliationService(m.base.uow, m.base.store, space_registry=racing)
    report = await service.reconcile_collection(tenant, col, repair=True)

    assert report.missing_point_ids == [victim]
    assert report.repaired_missing == 1  # kept, not compensated
    assert await src_store.verify_points_exist([victim]) is True
    assert (await m.svc.get(migration.id)).status == EmbeddingMigrationStatus.ACTIVATED
    retained = await m.svc.verify(migration.id)  # verifies the retained source
    assert retained.complete, retained.summary()
    assert (await m.svc.rollback(migration.id)).status == EmbeddingMigrationStatus.ROLLED_BACK


@pytest.mark.asyncio
async def test_reconciliation_still_undoes_repairs_of_retired_generations(m: _M) -> None:
    """The compensation still removes repairs whose generation stopped serving for good."""
    tenant, col, migration = await _built(m, n=2)
    src_store = await m.store(m.src)
    points = await src_store.list_point_identities(tenant_id=tenant, collection_id=col)
    victim = points[0][0]
    await m.client.delete(
        m.src.qdrant_collection,
        points_selector=models.PointIdsList(points=[str(victim)]),
        wait=True,
    )
    racing = QdrantEmbeddingSpaceRegistry(m.client)
    racing_store = (await racing.runtime(m.src)).store
    real_upsert = racing_store.upsert_version_points

    async def upsert_then_activate_and_complete(chunks: Any, vectors: Any) -> list[UUID]:
        upserted = await real_upsert(chunks, vectors)
        await m.svc.activate(migration.id)
        await m.svc.retire(migration.id)  # source generation retired: never served again
        return upserted

    racing_store.upsert_version_points = upsert_then_activate_and_complete  # type: ignore[method-assign]
    service = QdrantReconciliationService(m.base.uow, m.base.store, space_registry=racing)
    report = await service.reconcile_collection(tenant, col, repair=True)
    assert report.repaired_missing == 0
    assert await src_store.verify_points_exist([victim]) is False
    assert await m.count(m.src, tenant, col, 1) == 0


# --------------------------------------------------------------------------------------
# C. Retry reconstruction
# --------------------------------------------------------------------------------------


async def _pinned_ingest(m: _M, tenant: UUID, col: UUID, path: str, content: str) -> Any:
    """Ingestion pinned to the serving generation: skips the migration's dual-write."""
    return await m.ingest.ingest_text_document(
        tenant_id=tenant,
        collection_id=col,
        canonical_source_path=path,
        content=content,
        collection_generation=1,
    )


@pytest.mark.asyncio
async def test_retry_reconstructs_a_document_missing_from_the_target(m: _M) -> None:
    tenant, col, migration = await _built(m, n=2)
    receipt = await _pinned_ingest(m, tenant, col, "d/late.md", f"orbital lattice late {m.run}")
    await m.pump(tenant)
    verification = await m.svc.verify(migration.id)
    assert not verification.complete
    assert receipt.document_id in verification.pending_document_ids

    outcome = await m.svc.retry(migration.id)
    assert outcome["reconstructed"] == 1 and outcome["requeued"] == 0
    # Idempotent: the reconstructed copy is in flight, nothing is staged twice.
    again = await m.svc.retry(migration.id)
    assert again["reconstructed"] == 0 and again["in_flight"] == 1
    await m.pump(tenant)
    assert (await m.svc.verify(migration.id)).complete
    await m.svc.activate(migration.id)
    found = await m15._docs_found(m, tenant, col, "orbital lattice")
    assert all(str(receipt.document_id) in docs for docs in found.values())


@pytest.mark.asyncio
async def test_diverged_target_copy_is_never_verified_complete(m: _M) -> None:
    """Regression: an update that reached only the serving generation.

    The target's older copy is ACTIVE, so M1.5 counted the document as ready: verify
    passed and activation would have served the old content. It is now pending until a
    retry reconstructs it from the serving content.
    """
    tenant, col, migration = await _built(m, n=2)
    await _pinned_ingest(m, tenant, col, "d/doc0.md", f"quasar meridian rewrite {m.run}")
    await m.pump(tenant)
    verification = await m.svc.verify(migration.id)
    assert not verification.complete and len(verification.pending_document_ids) == 1

    assert (await m.svc.retry(migration.id))["reconstructed"] == 1
    await m.pump(tenant)
    assert (await m.svc.verify(migration.id)).complete
    await m.svc.activate(migration.id)
    for strategy in m15.STRATEGIES:
        hits = await m.search(tenant, col, "quasar meridian rewrite", strategy)
        contents = {r.chunk.content for r in hits}
        assert any("quasar meridian rewrite" in c for c in contents), strategy
        assert not any("item0" in c for c in contents), f"stale content served ({strategy})"


@pytest.mark.asyncio
async def test_failed_target_version_is_reconstructed_and_duplicates_converge(
    m: _M, env: _Env
) -> None:
    tenant, col, migration = await _built(m, n=2)
    version_id = await _scalar(
        env,
        "SELECT id FROM document_versions WHERE tenant_id=:t AND collection_id=:c "
        "AND collection_generation=2 ORDER BY generation LIMIT 1",
        t=tenant,
        c=col,
    )
    await _sql(env, "UPDATE document_versions SET status='failed' WHERE id=:i", i=version_id)
    assert not (await m.svc.verify(migration.id)).complete

    assert (await m.svc.retry(migration.id))["reconstructed"] == 1
    envs = await m.publish(tenant)
    assert envs
    await m.base.deliver(envs, m.worker())
    first = await m.svc.verify(migration.id)
    assert first.complete
    await m.base.deliver(envs, m.worker())  # duplicate (late) delivery of the same events
    second = await m.svc.verify(migration.id)
    assert second.complete and second.expected_points == first.expected_points
    assert await m.count(m.tgt, tenant, col, 2) == first.expected_points


@pytest.mark.asyncio
async def test_retained_source_is_reconstructed_before_rollback_after_activation(
    m: _M,
) -> None:
    """After activation the standby is the retained source (below the serving generation).

    An update that reached only the serving target leaves the rollback target stale:
    rollback must be refused, and retry must rebuild the source copy from the target.
    """
    tenant, col, migration = await _built(m, n=2)
    await m.svc.activate(migration.id)
    await m.ingest.ingest_text_document(
        tenant_id=tenant,
        collection_id=col,
        canonical_source_path="d/doc1.md",
        content=f"nebula cascade rewrite {m.run}",
        collection_generation=2,  # pinned to the serving target: no dual-write
    )
    await m.pump(tenant)
    assert not (await m.svc.verify(migration.id)).complete
    with pytest.raises(EmbeddingMigrationNotReadyError):
        await m.svc.rollback(migration.id)

    outcome = await m.svc.retry(migration.id)
    assert outcome["reconstructed"] == 1
    await m.pump(tenant)
    assert (await m.svc.verify(migration.id)).complete
    assert (await m.svc.rollback(migration.id)).status == EmbeddingMigrationStatus.ROLLED_BACK
    assert (await m.collection(tenant, col)).active_generation == 1
    for strategy in m15.STRATEGIES:
        hits = await m.search(tenant, col, "nebula cascade rewrite", strategy)
        contents = {r.chunk.content for r in hits}
        assert any("nebula cascade rewrite" in c for c in contents), strategy
        assert not any("item1" in c for c in contents), f"stale content served ({strategy})"


@pytest.mark.asyncio
async def test_retry_refuses_when_the_migration_switches_underneath_it(m: _M) -> None:
    """An activation committing mid-retry must not let it stage into the wrong role."""
    tenant, col, migration = await _built(m, n=2)
    await _pinned_ingest(m, tenant, col, "d/late.md", f"orbital lattice late {m.run}")
    await m.pump(tenant)
    real_verify = m.svc._verify_generation
    switched = False

    async def verify_then_switch(*args: Any) -> Any:
        nonlocal switched
        result = await real_verify(*args)
        if not switched:
            switched = True
            # Roll back the (complete) build: the collection stops migrating.
            await m.svc.rollback(migration.id)
        return result

    m.svc._verify_generation = verify_then_switch  # type: ignore[method-assign]
    try:
        with pytest.raises(EmbeddingMigrationStateError):
            await m.svc.retry(migration.id)
    finally:
        m.svc._verify_generation = real_verify  # type: ignore[method-assign]
    staged = await _scalar(
        m.base,
        "SELECT count(*) FROM document_versions WHERE tenant_id=:t AND collection_id=:c "
        "AND collection_generation=2 AND status='staged'",
        t=tenant,
        c=col,
    )
    assert staged == 0  # nothing was staged into the abandoned target


@pytest.mark.asyncio
async def test_concurrent_retries_stage_each_document_once(m: _M) -> None:
    tenant, col, migration = await _built(m, n=2)
    late = [
        await _pinned_ingest(m, tenant, col, f"d/late{i}.md", f"orbital lattice late{i} {m.run}")
        for i in range(3)
    ]
    await m.pump(tenant)
    outcomes = await asyncio.gather(*(m.svc.retry(migration.id) for _ in range(4)))
    assert sum(o["reconstructed"] for o in outcomes) == len(late)
    await m.pump(tenant)
    verification = await m.svc.verify(migration.id)
    assert verification.complete
    assert verification.live_documents == 2 + len(late)


# --------------------------------------------------------------------------------------
# B. Migration 0005 upgrade / downgrade on a scratch database
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_migrations_0005_0006_upgrade_downgrade_round_trip(env: _Env) -> None:
    base = _pg_url()
    scratch = f"ragforge_m16_migtest_{uuid4().hex[:10]}"
    admin = create_async_engine(m15._with_database(base, "postgres"), isolation_level="AUTOCOMMIT")
    scratch_url = m15._with_database(base, scratch)
    cfg = Config(str(m15.REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", scratch_url)
    try:
        async with admin.connect() as conn:
            await conn.execute(text(f'CREATE DATABASE "{scratch}"'))
        await asyncio.to_thread(command.upgrade, cfg, "20261220_0004")
        engine = create_async_engine(scratch_url)
        tid, cid = uuid4(), uuid4()
        async with engine.begin() as conn:
            await conn.execute(
                text("INSERT INTO tenants (id, slug, name) VALUES (:i, :s, 'pre-m16')"),
                {"i": tid, "s": f"pre-{tid.hex[:8]}"},
            )
            await conn.execute(
                text(
                    "INSERT INTO collections (id, tenant_id, name, qdrant_collection, "
                    "embedding_provider, embedding_model, vector_dimension) "
                    "VALUES (:c, :t, 'legacy', 'ragforge_chunks', 'deterministic', 'm', 16)"
                ),
                {"c": cid, "t": tid},
            )

        async def triggers() -> set[str]:
            async with engine.connect() as conn:
                rows = await conn.execute(
                    text("SELECT tgname FROM pg_trigger WHERE tgname LIKE 'trg_%'")
                )
                return {r[0] for r in rows}

        async def epoch() -> Any:
            async with engine.connect() as conn:
                return (
                    await conn.execute(
                        text("SELECT serving_epoch FROM collections WHERE id=:c"), {"c": cid}
                    )
                ).scalar()

        expected = {
            "trg_collections_serving_epoch",
            "trg_embedding_spaces_guard",
            "trg_generation_bindings_guard",
            "trg_embedding_migrations_guard",
            # 20261221_0006
            "trg_generation_bindings_delete_guard",
            "trg_embedding_migrations_delete_guard",
            "trg_embedding_migrations_insert_guard",
        }
        await asyncio.to_thread(command.upgrade, cfg, "head")
        assert expected <= await triggers()
        assert await epoch() == 0  # existing rows start at epoch 0, nothing rewritten
        async with engine.begin() as conn:
            await conn.execute(
                text("UPDATE collections SET active_generation=2 WHERE id=:c"), {"c": cid}
            )
        assert await epoch() == 1

        await asyncio.to_thread(command.downgrade, cfg, "20261220_0004")
        assert not expected & await triggers()
        async with engine.connect() as conn:
            row = (
                await conn.execute(
                    text("SELECT active_generation FROM collections WHERE id=:c"), {"c": cid}
                )
            ).one()
            assert row == (2,)  # data kept
            columns = {
                r[0]
                for r in await conn.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_name='collections'"
                    )
                )
            }
            assert "serving_epoch" not in columns
        await asyncio.to_thread(command.upgrade, cfg, "head")  # re-upgrade is clean
        assert expected <= await triggers()
        await engine.dispose()
    finally:
        async with admin.connect() as conn:
            await conn.execute(text(f'DROP DATABASE IF EXISTS "{scratch}" WITH (FORCE)'))
        await admin.dispose()


# --------------------------------------------------------------------------------------
# M1.6 audit regressions
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_db_refuses_binding_and_migration_deletes_except_by_cascade(m: _M, env: _Env) -> None:
    """Regression (audit): 0005 guarded UPDATE only; DELETE + INSERT re-bound a serving
    generation to another space, and open migrations could be deleted or forged."""
    tenant, col, migration = await _built(m, n=1)
    with pytest.raises(DBAPIError, match="only together with their collection"):
        await _sql(
            env,
            "DELETE FROM collection_generation_spaces WHERE tenant_id=:t AND collection_id=:c "
            "AND collection_generation=1",
            t=tenant,
            c=col,
        )
    async with env.session_factory() as session:  # the rebind attempt, in one transaction
        with pytest.raises(DBAPIError, match="only together with their collection"):
            await session.execute(
                text(
                    "DELETE FROM collection_generation_spaces WHERE tenant_id=:t "
                    "AND collection_id=:c AND collection_generation=1"
                ),
                {"t": tenant, "c": col},
            )
        await session.rollback()
    assert (
        await _scalar(
            env,
            "SELECT embedding_space_id FROM collection_generation_spaces WHERE tenant_id=:t "
            "AND collection_id=:c AND collection_generation=1",
            t=tenant,
            c=col,
        )
        == m.src.id
    )
    with pytest.raises(DBAPIError, match="only together with their collection"):
        await _sql(env, "DELETE FROM embedding_migrations WHERE id=:i", i=migration.id)
    with pytest.raises(DBAPIError, match="created running"):
        await _sql(
            env,
            "INSERT INTO embedding_migrations (id, tenant_id, collection_id, source_space_id, "
            "target_space_id, source_generation, target_generation, status, requested_by, "
            "activated_at, finished_at) VALUES (:i, :t, :c, :s, :g, 1, 9, 'completed', "
            "'forged', now(), now())",
            i=uuid4(),
            t=tenant,
            c=col,
            s=m.src.id,
            g=m.tgt.id,
        )
    assert (await m.svc.get(migration.id)).status == EmbeddingMigrationStatus.RUNNING

    # The collection's own ON DELETE CASCADE still removes both kinds of rows.
    doomed = uuid4()
    await _sql(
        env,
        "INSERT INTO collections (id, tenant_id, name, qdrant_collection, embedding_provider, "
        "embedding_model, vector_dimension, embedding_space_id) VALUES (:c, :t, :n, :q, "
        "'deterministic', 'deterministic-v1', 16, :s)",
        c=doomed,
        t=tenant,
        n=f"doomed-{doomed.hex[:8]}",
        q=m.src.qdrant_collection,
        s=m.src.id,
    )
    await _sql(
        env,
        "INSERT INTO collection_generation_spaces (tenant_id, collection_id, "
        "collection_generation, embedding_space_id) VALUES (:t, :c, 1, :s)",
        t=tenant,
        c=doomed,
        s=m.src.id,
    )
    await _sql(
        env,
        "INSERT INTO embedding_migrations (id, tenant_id, collection_id, source_space_id, "
        "target_space_id, source_generation, target_generation, status, requested_by) "
        "VALUES (:i, :t, :c, :s, :g, 1, 2, 'running', 'it')",
        i=uuid4(),
        t=tenant,
        c=doomed,
        s=m.src.id,
        g=m.tgt.id,
    )
    await _sql(env, "DELETE FROM collections WHERE id=:c", c=doomed)
    for table in ("collection_generation_spaces", "embedding_migrations"):
        left = await _scalar(env, f"SELECT count(*) FROM {table} WHERE collection_id=:c", c=doomed)
        assert left == 0, table


async def _until_lock_wait(env: _Env) -> None:
    """Return once another session of this database is blocked on a lock (bounded)."""
    for _ in range(1000):
        waiting = await _scalar(
            env,
            "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
            "AND wait_event_type = 'Lock'",
        )
        if waiting:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the concurrent transition never blocked on a lock")


@pytest.mark.asyncio
async def test_retry_and_concurrent_rollback_do_not_deadlock(m: _M, env: _Env) -> None:
    """Regression (audit): retry locked the collection first and the migration row last,
    the reverse of activate/rollback/retire. A rollback arriving mid-retry deadlocked
    (PostgreSQL aborted one side). Retry now takes the migration row first."""
    tenant, col, migration = await _built(m, n=2)
    for i in range(3):
        await _pinned_ingest(m, tenant, col, f"d/race{i}.md", f"orbital lattice race{i} {m.run}")
    real = m.svc._reconstruct_document
    rollback: asyncio.Task[Any] | None = None

    async def reconstruct_while_rollback_waits(*args: Any, **kwargs: Any) -> Any:
        nonlocal rollback
        if rollback is None:
            rollback = asyncio.create_task(m.svc.rollback(migration.id))
            await _until_lock_wait(env)  # the rollback is now queued behind this retry
        return await real(*args, **kwargs)

    m.svc._reconstruct_document = reconstruct_while_rollback_waits  # type: ignore[method-assign]
    try:
        outcome = await m.svc.retry(migration.id)
    finally:
        m.svc._reconstruct_document = real  # type: ignore[method-assign]
    assert rollback is not None
    rolled_back = await rollback
    assert outcome["reconstructed"] == 3
    assert rolled_back.status == EmbeddingMigrationStatus.ROLLED_BACK
    assert (await m.collection(tenant, col)).active_generation == 1


@pytest.mark.asyncio
async def test_retry_reconstructs_unactivated_documents_and_caps_each_call(m: _M) -> None:
    """Regression (audit): a document whose first serving version was still in flight was
    pending in verify but never reconstructed. Also: each call is bounded."""
    tenant, col, migration = await _built(m, n=2)
    for i in range(3):  # not pumped: their only serving version is STAGED
        await _pinned_ingest(m, tenant, col, f"d/new{i}.md", f"orbital lattice new{i} {m.run}")

    first = await m.svc.retry(migration.id, max_reconstructions=1)
    assert (first["reconstructed"], first["deferred"]) == (1, 2)
    assert not (await m.svc.verify(migration.id)).complete  # deferred work stays pending
    second = await m.svc.retry(migration.id, max_reconstructions=1)
    assert (second["reconstructed"], second["deferred"]) == (1, 1)
    third = await m.svc.retry(migration.id)
    assert (third["reconstructed"], third["deferred"]) == (1, 0)
    assert (await m.svc.retry(migration.id))["reconstructed"] == 0  # idempotent
    await m.pump(tenant)
    verification = await m.svc.verify(migration.id)
    assert verification.complete and verification.live_documents == 5


@pytest.mark.asyncio
async def test_crash_during_reconstruction_stages_nothing(m: _M, env: _Env) -> None:
    tenant, col, migration = await _built(m, n=2)
    for i in range(3):
        await _pinned_ingest(m, tenant, col, f"d/crash{i}.md", f"orbital lattice crash{i} {m.run}")
    ingestion = m.svc._ingestion
    real = ingestion.stage_document_copy
    calls = 0

    async def crash_on_second(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("process killed mid-reconstruction")
        return await real(*args, **kwargs)

    ingestion.stage_document_copy = crash_on_second  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError):
            await m.svc.retry(migration.id)
    finally:
        ingestion.stage_document_copy = real  # type: ignore[method-assign]
    staged = await _scalar(
        env,
        "SELECT count(*) FROM document_versions WHERE tenant_id=:t AND collection_id=:c "
        "AND collection_generation=2 AND status='staged'",
        t=tenant,
        c=col,
    )
    assert staged == 0  # one transaction: the first copy was rolled back too
    assert (await m.svc.retry(migration.id))["reconstructed"] == 3
    await m.pump(tenant)
    assert (await m.svc.verify(migration.id)).complete


class _DownRegistry(QdrantEmbeddingSpaceRegistry):
    async def runtime(self, space: Any) -> Any:
        raise VectorStoreError("qdrant unavailable")


@pytest.mark.asyncio
async def test_qdrant_outage_before_and_after_the_postgres_commit(m: _M, env: _Env) -> None:
    tenant, col, migration = await _built(m, n=2)
    await _pinned_ingest(m, tenant, col, "d/q.md", f"orbital lattice q {m.run}")

    # Before: retry verifies against Qdrant first and stages nothing when it is down.
    down = EmbeddingMigrationService(m.base.uow, _DownRegistry(m.client))
    with pytest.raises(VectorStoreError):
        await down.retry(migration.id)
    staged = await _scalar(
        env,
        "SELECT count(*) FROM document_versions WHERE tenant_id=:t AND collection_id=:c "
        "AND collection_generation=2 AND status='staged'",
        t=tenant,
        c=col,
    )
    assert staged == 0

    # After: the reconstructed copy is committed, then its Qdrant write fails.
    assert (await m.svc.retry(migration.id))["reconstructed"] == 1
    failing = QdrantEmbeddingSpaceRegistry(m.client)
    store = (await failing.runtime(m.tgt)).store

    async def write_fails(*args: Any, **kwargs: Any) -> Any:
        raise VectorStoreError("qdrant write failed")

    store.upsert_version_points = write_fails  # type: ignore[method-assign]
    envs = await m.publish(tenant)
    worker, consumer = m.worker(registry=failing, max_retries=1)
    consumer.feed(envs)
    await worker.process_once()
    assert len(consumer.committed) == len(envs)  # dead-lettered, not lost or stuck
    assert (await m.svc.progress(migration.id))["dead_lettered_events"] >= 1
    assert not (await m.svc.verify(migration.id)).complete

    again = await m.svc.retry(migration.id)
    assert again["replayed"] >= 1 and again["reconstructed"] == 0  # no double staging
    await m.pump(tenant)
    assert (await m.svc.verify(migration.id)).complete


@pytest.mark.asyncio
async def test_out_of_order_delivery_after_reconstruction_converges_on_newest(m: _M) -> None:
    tenant, col, migration = await _built(m, n=2)
    await _pinned_ingest(m, tenant, col, "d/doc0.md", f"quasar interim {m.run}")
    await m.pump(tenant)
    assert (await m.svc.retry(migration.id))["reconstructed"] == 1
    await m.ingest_doc(tenant, col, "d/doc0.md", f"zephyr newest {m.run}")  # dual-written
    envs = await m.publish(tenant)
    assert len(envs) == 3  # reconstructed copy + both halves of the newer update
    await m.base.deliver(list(reversed(envs)), m.worker())  # newest first
    assert (await m.svc.verify(migration.id)).complete
    await m.svc.activate(migration.id)
    for strategy in m15.STRATEGIES:
        contents = {r.chunk.content for r in await m.search(tenant, col, "zephyr quasar", strategy)}
        assert any("zephyr newest" in c for c in contents), strategy
        assert not any("quasar interim" in c for c in contents), strategy


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", list(m15.STRATEGIES))
async def test_concurrent_queries_never_mix_generations(m: _M, strategy: SearchStrategy) -> None:
    """Queries racing activation and rollback return one generation's results, whole."""
    tenant, col, migration = await _built(m, n=3)
    query = "orbital lattice"
    gen1 = frozenset(r.chunk.id for r in await m.search(tenant, col, query, strategy))
    assert gen1
    gen2: set[frozenset[UUID]] = set()

    async def switch() -> None:
        await m.svc.activate(migration.id)
        gen2.add(frozenset(r.chunk.id for r in await m.search(tenant, col, query, strategy)))
        await m.svc.rollback(migration.id)

    async def query_once() -> frozenset[UUID] | None:
        try:
            return frozenset(r.chunk.id for r in await m.search(tenant, col, query, strategy))
        except RetrievalConsistencyError:
            return None  # failing closed is allowed; mixing is not

    outcomes = await asyncio.gather(switch(), *(query_once() for _ in range(24)))
    (served_gen2,) = gen2
    assert served_gen2 and not served_gen2 & gen1  # chunk ids differ per generation
    for result in outcomes[1:]:
        assert result is None or result in (gen1, served_gen2), "mixed or partial result"
