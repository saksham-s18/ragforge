"""M2.2 live tests: evaluating a real collection stays inside its tenant and writes nothing."""

from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import text

from ragforge.adapters.postgres.retrieval import PostgresTenantChunkAuthority
from ragforge.core.config import Settings
from ragforge.domain.exceptions import EvaluationError, TenantScopeError
from ragforge.domain.models import EvaluationCase, EvaluationDataset, TenantContext
from ragforge.evaluation.backends import collection_backend
from ragforge.evaluation.catalog import EvaluationSet
from ragforge.evaluation.experiment import run_experiment
from ragforge.evaluation.strategies import STRATEGIES
from tests.integration.test_m1_2_hardening_integration import _Env, _pg_url, _qdrant_url, env
from tests.integration.test_m1_3_tenant_retrieval_integration import _index_all

pytestmark = pytest.mark.integration

__all__ = ["env"]

NAMES = ("dense", "lexical", "hybrid", "hybrid-score", "hybrid-rerank-deterministic")


def _settings(env: _Env) -> Settings:
    return Settings(
        _env_file=None,
        database_url=_pg_url(),
        qdrant_url=_qdrant_url(),
        qdrant_collection=env.store.collection_name,
        embedding_provider="deterministic",
    )


def _questions(*paths: str) -> EvaluationSet:
    cases = [
        EvaluationCase(id=f"q{i}", question="ledger reconciliation protocol", relevance={path: 1})
        for i, path in enumerate(paths)
    ]
    return EvaluationSet(EvaluationDataset(name="live", cases=cases), ())


async def _rows(env: _Env) -> list[Any]:
    async with env.uow() as uow:
        counts = [
            await uow.session.scalar(text(f"SELECT count(*) FROM {table}"))  # noqa: S608
            for table in ("documents", "document_versions", "chunks", "outbox_events")
        ]
        await uow.commit()
    return counts


async def test_strategies_run_inside_one_tenant_and_leave_no_trace(env: _Env) -> None:
    ta, tb, ca, cb = uuid4(), uuid4(), uuid4(), uuid4()
    for i in range(3):
        await env.ingest_doc(ta, ca, f"a/doc{i}.md", f"ledger reconciliation protocol alpha{i}")
        await env.ingest_doc(tb, cb, f"b/doc{i}.md", f"ledger reconciliation protocol beta{i}")
    await _index_all(env)
    before = await _rows(env), await env.points(ta, ca), await env.points(tb, cb)

    evaluation_set = _questions("a/doc0.md", "a/doc1.md")
    tenant = TenantContext(tenant_id=ta, collection_id=ca)
    async with collection_backend(evaluation_set, tenant, env.embedder, _settings(env)) as backend:
        report = await run_experiment(
            evaluation_set,
            [STRATEGIES[name] for name in NAMES],
            backend.selector_for,
            backend=backend.description,
            tenant=backend.tenant,
            k_values=[5],
            top_k=5,
            concurrency=4,
        )
    assert report.backend["collection_generation"] >= 1
    for result in report.strategies:
        assert result.failed == result.degraded == 0
        assert result.metrics["recall@5"] == 1.0, result.strategy.name
        for case in result.cases:
            assert {i.document for i in case.retrieved} == {f"a/doc{i}.md" for i in range(3)}
    assert before == (await _rows(env), await env.points(ta, ca), await env.points(tb, cb))


async def test_judged_documents_must_be_served_to_this_tenant(env: _Env) -> None:
    ta, tb, ca, cb = uuid4(), uuid4(), uuid4(), uuid4()
    await env.ingest_doc(ta, ca, "a/doc.md", "ledger reconciliation protocol")
    await env.ingest_doc(tb, cb, "b/doc.md", "ledger reconciliation protocol")
    await _index_all(env)
    await env.ingest_doc(ta, ca, "a/pending.md", "stored but not indexed yet")

    tenant = TenantContext(tenant_id=ta, collection_id=ca)
    authority = PostgresTenantChunkAuthority(env.uow)
    scope = await authority.resolve_scope(tenant)
    wanted = {"a/doc.md", "a/pending.md", "b/doc.md", "nowhere.md"}
    assert await authority.servable_documents(scope, wanted) == {"a/doc.md"}

    for path in ("b/doc.md", "a/pending.md"):
        with pytest.raises(EvaluationError, match="1 of 2 judged documents"):
            async with collection_backend(
                _questions("a/doc.md", path), tenant, env.embedder, _settings(env)
            ):
                pass
    foreign = TenantContext(tenant_id=ta, collection_id=cb)
    with pytest.raises(TenantScopeError):
        async with collection_backend(
            _questions("a/doc.md"), foreign, env.embedder, _settings(env)
        ):
            pass
    await _index_all(env)
