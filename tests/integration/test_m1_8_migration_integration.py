"""M1.8 live tests: online, batched, resumable embedding-migration backfill.

Until M1.7, ``start`` staged every document while holding the collection FOR UPDATE, which
blocked ingestion for about 28 ms per document. M1.8 initializes in one short transaction
and backfills in bounded batches that hold the collection only FOR SHARE. These tests pin:

* no collection-wide write lock during backfill (ingestion of other documents proceeds
  while a batch is open);
* fail-closed activation until the backfill completed (service and database);
* crash/resume without gaps or duplicate copies, and concurrent backfills;
* convergence with concurrent updates, deletions and new documents;
* rollback during backfill;
* revision 0007 upgrade/downgrade with pre-existing migrations.
"""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from ragforge.domain.enums import EmbeddingMigrationStatus, SearchStrategy
from ragforge.domain.exceptions import (
    EmbeddingMigrationNotReadyError,
    EmbeddingMigrationStateError,
)
from tests.integration import test_m1_5_embedding_migration_integration as m15
from tests.integration.test_m1_2_hardening_integration import _Env, _pg_url

env = m15.env
m = m15.m
_M = m15._M

pytestmark = pytest.mark.integration


async def _scalar(env: _Env, statement: str, **params: Any) -> Any:
    async with env.session_factory() as session:
        value = (await session.execute(text(statement), params)).scalar()
        await session.commit()
    return value


async def _target_copies(m: _M, col: UUID, cg: int) -> dict[str, int]:
    """document id -> number of versions staged in generation ``cg``."""
    async with m.base.session_factory() as session:
        rows = await session.execute(
            text(
                "SELECT document_id, count(*) FROM document_versions "
                "WHERE collection_id = :c AND collection_generation = :g GROUP BY document_id"
            ),
            {"c": col, "g": cg},
        )
        out = {str(r[0]): int(r[1]) for r in rows}
        await session.commit()
    return out


async def _doc_ids(m: _M, col: UUID, *, live: bool = True) -> list[str]:
    cond = "deleted_at IS NULL" if live else "deleted_at IS NOT NULL"
    async with m.base.session_factory() as session:
        rows = await session.execute(
            text(f"SELECT id FROM documents WHERE collection_id = :c AND {cond} ORDER BY id"),
            {"c": col},
        )
        out = [str(r[0]) for r in rows]
        await session.commit()
    return out


async def _init(m: _M, tenant: UUID, col: UUID) -> Any:
    return await m.svc.start(
        tenant_id=tenant,
        collection_id=col,
        target_space_ref=m.tgt.name,
        requested_by="it-m18",
        backfill=False,
    )


async def test_initialization_stages_nothing_and_activation_fails_closed(m: _M) -> None:
    tenant, col = uuid4(), uuid4()
    await m.seed(tenant, col, n=5)
    migration = await _init(m, tenant, col)
    assert migration.status == EmbeddingMigrationStatus.RUNNING
    assert not migration.backfill_complete and migration.backfill_staged == 0
    assert await _target_copies(m, col, migration.target_generation) == {}
    assert (await m.collection(tenant, col)).status == "migrating"

    with pytest.raises(EmbeddingMigrationNotReadyError, match="backfill"):
        await m.svc.activate(migration.id)
    # The database refuses too, even when the application checks are bypassed.
    with pytest.raises(DBAPIError, match="activated_after_backfill"):
        await _scalar(
            m.base,
            "UPDATE embedding_migrations SET status='activated', activated_at=now() "
            "WHERE id=:i RETURNING id",
            i=migration.id,
        )

    # Written after initialization: dual-staged by ingestion, so the backfill skips it.
    late = await m.ingest_doc(tenant, col, "d/after-init.md", f"after init {m.run}")
    assert (await _target_copies(m, col, migration.target_generation)) == {str(late.document_id): 1}
    result = await m.svc.backfill(migration.id, batch_size=2)
    assert result["complete"] and result["staged"] == 5 and result["scanned"] == 6
    copies = await _target_copies(m, col, migration.target_generation)
    assert len(copies) == 6 and set(copies.values()) == {1}  # nothing copied twice
    await m.pump(tenant)
    assert (await m.svc.verify(migration.id)).complete
    activated = await m.svc.activate(migration.id)
    assert activated.status == EmbeddingMigrationStatus.ACTIVATED
    # Frozen once complete: the database rejects any further backfill change.
    with pytest.raises(DBAPIError, match="backfill changes only while running|frozen"):
        await _scalar(
            m.base,
            "UPDATE embedding_migrations SET backfill_staged = backfill_staged + 1 "
            "WHERE id=:i RETURNING id",
            i=migration.id,
        )


async def test_open_backfill_batch_does_not_block_ingestion_of_other_documents(
    m: _M, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While a batch transaction is open, writes to documents outside it complete.

    The pre-M1.8 ``start`` held the collection FOR UPDATE for the whole staging, so both
    probes below would have waited for it.
    """
    tenant, col = uuid4(), uuid4()
    receipts = await m.seed(tenant, col, n=6)
    migration = await _init(m, tenant, col)
    ids = sorted(str(r.document_id) for r in receipts)
    last_path = next(
        f"d/doc{i}.md" for i, r in enumerate(receipts) if str(r.document_id) == ids[-1]
    )

    entered, release = asyncio.Event(), asyncio.Event()
    real = m.svc._reconstruct_document

    async def paused(*args: Any, **kwargs: Any) -> bool:
        staged = await real(*args, **kwargs)
        if not entered.is_set():
            entered.set()
            await release.wait()  # keep the batch transaction (and its locks) open
        return staged

    monkeypatch.setattr(m.svc, "_reconstruct_document", paused)
    batch = asyncio.create_task(m.svc.backfill(migration.id, batch_size=2, max_batches=1))
    await asyncio.wait_for(entered.wait(), timeout=30)
    try:
        # A brand-new document and an update of a document outside the open batch.
        await asyncio.wait_for(m.ingest_doc(tenant, col, "d/new.md", f"fresh {m.run}"), 5)
        await asyncio.wait_for(m.ingest_doc(tenant, col, last_path, f"changed {m.run}"), 5)
        assert not batch.done()
    finally:
        release.set()
    first = await batch
    assert first["batches"] == 1 and not first["complete"]
    monkeypatch.undo()

    await m.svc.backfill(migration.id)
    await m.pump(tenant)
    assert (await m.svc.verify(migration.id)).complete
    await m.svc.activate(migration.id)
    hits = await m.search(tenant, col, f"changed {m.run}", SearchStrategy.SPARSE)
    assert any("changed" in r.chunk.content for r in hits)


async def test_interrupted_batch_rolls_back_whole_and_resume_has_no_gaps_or_duplicates(
    m: _M, monkeypatch: pytest.MonkeyPatch
) -> None:
    tenant, col = uuid4(), uuid4()
    await m.seed(tenant, col, n=7)
    migration = await _init(m, tenant, col)
    cg = migration.target_generation

    first = await m.svc.backfill(migration.id, batch_size=3, max_batches=1)
    assert first["staged"] == 3 and not first["complete"]
    after_first = await m.svc.get(migration.id)

    calls = 0
    real = m.svc._reconstruct_document

    async def crash_on_second(*args: Any, **kwargs: Any) -> bool:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated crash mid-batch")
        return await real(*args, **kwargs)

    monkeypatch.setattr(m.svc, "_reconstruct_document", crash_on_second)
    with pytest.raises(RuntimeError, match="simulated crash"):
        await m.svc.backfill(migration.id, batch_size=3)
    monkeypatch.undo()
    # Nothing of the failed batch survived: same cursor, same count, same copies.
    unchanged = await m.svc.get(migration.id)
    assert unchanged.backfill_cursor == after_first.backfill_cursor
    assert unchanged.backfill_staged == 3
    assert sum((await _target_copies(m, col, cg)).values()) == 3

    # retry() finishes an interrupted backfill before anything else.
    outcome = await m.svc.retry(migration.id)
    assert outcome["backfilled"] == 4
    copies = await _target_copies(m, col, cg)
    assert set(copies) == set(await _doc_ids(m, col)) and set(copies.values()) == {1}
    await m.pump(tenant)
    assert (await m.svc.verify(migration.id)).complete
    await m.svc.activate(migration.id)


async def test_concurrent_backfills_serialize_and_copy_each_document_once(m: _M) -> None:
    tenant, col = uuid4(), uuid4()
    await m.seed(tenant, col, n=9)
    migration = await _init(m, tenant, col)
    results = await asyncio.gather(*(m.svc.backfill(migration.id, batch_size=2) for _ in range(4)))
    assert sum(r["staged"] for r in results) == 9
    assert all(r["complete"] for r in results)
    copies = await _target_copies(m, col, migration.target_generation)
    assert len(copies) == 9 and set(copies.values()) == {1}
    assert (await m.svc.get(migration.id)).backfill_staged == 9


async def test_backfill_converges_with_concurrent_updates_deletes_and_new_documents(
    m: _M,
) -> None:
    tenant, col = uuid4(), uuid4()
    receipts = await m.seed(tenant, col, n=10)
    migration = await _init(m, tenant, col)
    paths = [f"d/doc{i}.md" for i in range(10)]

    async def writers() -> None:
        for i in range(4):
            await m.ingest_doc(tenant, col, paths[i], f"revised{i} {m.run}")
            await asyncio.sleep(0)
        for r in receipts[4:6]:
            await m.ingest.delete_document(
                tenant_id=tenant, collection_id=col, document_id=r.document_id
            )
        for i in range(3):
            await m.ingest_doc(tenant, col, f"d/late{i}.md", f"late{i} {m.run}")

    await asyncio.gather(m.svc.backfill(migration.id, batch_size=2), writers())
    await m.pump(tenant)
    verification = await m.svc.verify(migration.id)
    assert verification.complete and verification.live_documents == 10 - 2 + 3
    await m.svc.activate(migration.id)

    deleted = {str(r.document_id) for r in receipts[4:6]}
    target_docs = await m.doc_ids_in(m.tgt, tenant, col, migration.target_generation)
    assert not deleted & target_docs
    assert set(await _doc_ids(m, col)) <= target_docs
    for i in range(4):  # no stale content: the revision is what serves after activation
        hits = await m.search(tenant, col, f"revised{i} {m.run}", SearchStrategy.SPARSE)
        assert any(f"revised{i}" in r.chunk.content for r in hits)
    for i in range(3):
        hits = await m.search(tenant, col, f"late{i} {m.run}", SearchStrategy.SPARSE)
        assert any(f"late{i}" in r.chunk.content for r in hits)


async def test_rollback_during_backfill_stops_it_and_keeps_serving_the_source(m: _M) -> None:
    tenant, col = uuid4(), uuid4()
    await m.seed(tenant, col, n=4)
    migration = await _init(m, tenant, col)
    await m.svc.backfill(migration.id, batch_size=2, max_batches=1)
    rolled = await m.svc.rollback(migration.id)
    assert rolled.status == EmbeddingMigrationStatus.ROLLED_BACK
    with pytest.raises(EmbeddingMigrationStateError):
        await m.svc.backfill(migration.id)
    record = await m.collection(tenant, col)
    assert record.status == "active" and record.active_generation == migration.source_generation
    hits = await m.search(tenant, col, f"orbital lattice {m.run}", SearchStrategy.SPARSE)
    assert len({r.chunk.document_id for r in hits}) == 4


async def test_revision_0007_upgrade_marks_existing_backfills_and_downgrades_cleanly(
    env: _Env,
) -> None:
    base = _pg_url()
    scratch = f"ragforge_m18_migtest_{uuid4().hex[:10]}"
    admin = create_async_engine(m15._with_database(base, "postgres"), isolation_level="AUTOCOMMIT")
    scratch_url = m15._with_database(base, scratch)
    cfg = Config(str(m15.REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", scratch_url)
    try:
        async with admin.connect() as conn:
            await conn.execute(text(f'CREATE DATABASE "{scratch}"'))
        await asyncio.to_thread(command.upgrade, cfg, "20261221_0006")
        # NullPool: no prepared statement outlives the schema changes made below.
        engine = create_async_engine(scratch_url, poolclass=NullPool)
        tid, cid, src, tgt, mid = uuid4(), uuid4(), uuid4(), uuid4(), uuid4()
        async with engine.begin() as conn:
            await conn.execute(
                text("INSERT INTO tenants (id, slug, name) VALUES (:i, :s, 'pre-m18')"),
                {"i": tid, "s": f"pre-{tid.hex[:8]}"},
            )
            for sid, label in ((src, "a"), (tgt, "b")):
                await conn.execute(
                    text(
                        "INSERT INTO embedding_spaces (id, name, provider, model, dimension, "
                        "distance, fingerprint, qdrant_collection) VALUES (:i, :n, "
                        "'deterministic', 'm', 16, 'cosine', :f, :q)"
                    ),
                    {"i": sid, "n": f"s-{label}-{sid.hex[:6]}", "f": label * 64, "q": f"q_{label}"},
                )
            await conn.execute(
                text(
                    "INSERT INTO collections (id, tenant_id, name, qdrant_collection, "
                    "embedding_provider, embedding_model, vector_dimension, embedding_space_id) "
                    "VALUES (:c, :t, 'pre', 'q_a', 'deterministic', 'm', 16, :s)"
                ),
                {"c": cid, "t": tid, "s": src},
            )
            await conn.execute(
                text(
                    "INSERT INTO embedding_migrations (id, tenant_id, collection_id, "
                    "source_space_id, target_space_id, source_generation, target_generation, "
                    "status, requested_by) VALUES (:i, :t, :c, :a, :b, 1, 2, 'running', 'pre')"
                ),
                {"i": mid, "t": tid, "c": cid, "a": src, "b": tgt},
            )

        async def row() -> Any:
            async with engine.connect() as conn:
                return (
                    (
                        await conn.execute(
                            text("SELECT * FROM embedding_migrations WHERE id=:i"), {"i": mid}
                        )
                    )
                    .mappings()
                    .one()
                )

        await asyncio.to_thread(command.upgrade, cfg, "head")
        upgraded = await row()
        assert upgraded["backfill_completed_at"] == upgraded["created_at"]  # staged by old start
        assert upgraded["backfill_staged"] == 0 and upgraded["backfill_cursor"] is None
        async with engine.connect() as conn:
            with pytest.raises(DBAPIError, match="frozen"):
                await conn.execute(
                    text("UPDATE embedding_migrations SET backfill_cursor=:c WHERE id=:i"),
                    {"c": uuid4(), "i": mid},
                )
        async with engine.connect() as conn:
            with pytest.raises(DBAPIError, match="empty backfill"):
                await conn.execute(
                    text(
                        "INSERT INTO embedding_migrations (id, tenant_id, collection_id, "
                        "source_space_id, target_space_id, source_generation, "
                        "target_generation, status, requested_by, backfill_staged) VALUES "
                        "(:i, :t, :c, :a, :b, 1, 3, 'running', 'x', 5)"
                    ),
                    {"i": uuid4(), "t": tid, "c": cid, "a": src, "b": tgt},
                )

        await asyncio.to_thread(command.downgrade, cfg, "20261221_0006")
        downgraded = await row()
        assert "backfill_completed_at" not in downgraded and downgraded["status"] == "running"
        await asyncio.to_thread(command.upgrade, cfg, "head")  # re-upgrade is clean
        assert (await row())["backfill_completed_at"] is not None
        await engine.dispose()
    finally:
        async with admin.connect() as conn:
            await conn.execute(text(f'DROP DATABASE IF EXISTS "{scratch}" WITH (FORCE)'))
        await admin.dispose()
