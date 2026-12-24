"""M1.7 live regressions for defects found by the benchmark framework (PostgreSQL + Qdrant).

D3: concurrent first ingestions into a collection that does not exist yet deadlocked
(SQLSTATE 40P01, observed twice in a benchmark run and answered with HTTP 500). The PostgreSQL
log showed the cycle: the winner's ``UPDATE collections`` (binding the embedding space) waited
on the loser's *speculative* insert, while the loser's ``INSERT .. ON CONFLICT (id)`` waited on
the winner at the secondary unique index ``uq_collections_tenant_id``. The window is below a
millisecond, so a single event loop cannot hit it on demand; these tests instead pin the fix
itself: provisioning is serialized by a transaction-scoped advisory lock, and only provisioning.
"""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text

from tests.integration import test_m1_5_embedding_migration_integration as m15

env = m15.env
m = m15.m

pytestmark = pytest.mark.integration

_LOCK = "SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"


def _key(tenant: UUID, col: UUID) -> str:
    return f"ragforge:provision:{tenant}:{col}"


async def _counts(m: Any, col: UUID) -> tuple[int, ...]:
    async with m.base.session_factory() as session:
        row = (
            await session.execute(
                text(
                    "SELECT (SELECT count(*) FROM collections WHERE id = :c),"
                    " (SELECT count(*) FROM collection_generation_spaces"
                    "   WHERE collection_id = :c),"
                    " (SELECT count(*) FROM documents WHERE collection_id = :c)"
                ),
                {"c": col},
            )
        ).one()
        await session.commit()
    return tuple(row)


async def test_first_ingestion_waits_for_the_collection_provisioning_lock(m: Any) -> None:
    tenant, col = uuid4(), uuid4()
    await m.ingest_doc(tenant, uuid4(), "seed.md", f"seed {m.run}")  # tenant already exists

    async with m.base.session_factory() as holder:
        await holder.execute(text(_LOCK), {"k": _key(tenant, col)})
        first = asyncio.create_task(m.ingest_doc(tenant, col, "a.md", f"first {m.run}"))
        await asyncio.sleep(1.0)
        assert not first.done(), "provisioning a new collection must take the advisory lock"
        await holder.rollback()  # releases the transaction-scoped lock
    await asyncio.wait_for(first, timeout=30)
    assert await _counts(m, col) == (1, 1, 1)
    assert (await m.collection(tenant, col)).embedding_space_id == m.src.id

    # Steady state never takes the lock: the collection exists, so ingestion is not blocked.
    async with m.base.session_factory() as holder:
        await holder.execute(text(_LOCK), {"k": _key(tenant, col)})
        await asyncio.wait_for(m.ingest_doc(tenant, col, "b.md", f"second {m.run}"), timeout=10)
        await holder.rollback()
    assert await _counts(m, col) == (1, 1, 2)


async def test_concurrent_first_ingestions_provision_one_collection(m: Any) -> None:
    tenant = uuid4()
    await m.ingest_doc(tenant, uuid4(), "seed.md", f"seed {m.run}")
    clients = 16
    for _ in range(3):
        col = uuid4()
        results = await asyncio.gather(
            *(
                m.ingest_doc(tenant, col, f"race/{i}.md", f"race document {i} {m.run}")
                for i in range(clients)
            ),
            return_exceptions=True,
        )
        assert [r for r in results if isinstance(r, BaseException)] == []
        assert await _counts(m, col) == (1, 1, clients)
        assert (await m.collection(tenant, col)).embedding_space_id == m.src.id
