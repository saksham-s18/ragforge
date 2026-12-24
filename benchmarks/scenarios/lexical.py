"""Lexical (PostgreSQL full-text) ranking: relevance and latency per ranking function.

Setup (not measured): the configured synthetic corpus is seeded through the real
pipeline as a haystack (its syllable vocabulary never matches English queries, but its
frequent words give large match sets), then the graded relevance dataset of
``benchmarks.relevance`` is ingested into tenant 0 *and*, under the same paths, tenant 1.

Measured, for each ranking variant, through the production adapter
(``PostgresTenantChunkAuthority.lexical_search``, same tenant/collection/generation/epoch
filtering as the API):

* relevance over the judged queries at document level: Recall@k, MRR (first grade-2
  document), nDCG@k, per query kind;
* latency of the judged queries and of "broad" queries built from the haystack's most
  frequent words (thousands of matches: the case where ranking cost dominates);
* agreement of each variant's broad top-k with ts_rank_cd (the reference ordering);
* one EXPLAIN (ANALYZE, BUFFERS) per variant for a broad query (artifacts).

Every result row is also checked to belong to the querying tenant (isolation).

Params: ``rankings`` (list of {"name", "ranking", "normalization"}), ``top_k`` (10),
``latency_repetitions`` (5), ``broad_queries`` (20), ``rerank_candidates`` (200).
"""

from __future__ import annotations

import statistics
import time
from typing import Any

from benchmarks.context import BenchContext
from benchmarks.dataset import SyntheticDocument
from benchmarks.relevance import (
    build_dataset,
    dedupe_documents,
    recall_at_k,
    reciprocal_rank,
)
from benchmarks.scenarios.common import ingest_documents, seed_corpus, start_pipeline
from benchmarks.stats import summarize

DEFAULT_RANKINGS: list[dict[str, Any]] = [
    {"name": "ts_rank_cd", "ranking": "ts_rank_cd", "normalization": 0},
    {"name": "ts_rank", "ranking": "ts_rank", "normalization": 0},
    {"name": "two_stage", "ranking": "two_stage", "normalization": 0},
    {"name": "ts_rank_cd/len", "ranking": "ts_rank_cd", "normalization": 1},
    {"name": "ts_rank/len", "ranking": "ts_rank", "normalization": 1},
    {"name": "two_stage/len", "ranking": "two_stage", "normalization": 1},
]


async def _explain(system: Any, authority: Any, scope: Any, query: str, top_k: int) -> str:
    """EXPLAIN ANALYZE the exact statement lexical_search issues for ``query``."""
    from sqlalchemy import event
    from sqlalchemy.engine import Engine

    captured: list[tuple[str, Any]] = []

    def listener(conn: Any, cursor: Any, statement: str, params: Any, *_: Any) -> None:
        if "ts_rank" in statement and statement.lstrip().upper().startswith("SELECT"):
            captured.append((statement, params))

    event.listen(Engine, "before_cursor_execute", listener)
    try:
        await authority.lexical_search(scope, query, top_k)
    finally:
        event.remove(Engine, "before_cursor_execute", listener)
    statement, params = captured[-1]
    async with system.engine.connect() as conn:
        raw = await conn.get_raw_connection()
        driver = raw.driver_connection
        args = list(params) if isinstance(params, (list, tuple)) else []
        rows = await driver.fetch("EXPLAIN (ANALYZE, BUFFERS, FORMAT TEXT) " + statement, *args)
        await conn.rollback()
    return statement + "\n\n" + "\n".join(r[0] for r in rows)


async def run(ctx: BenchContext) -> None:
    from ragforge.adapters.postgres import PostgresUnitOfWork, create_session_factory
    from ragforge.adapters.postgres.retrieval import PostgresTenantChunkAuthority
    from ragforge.domain.models import TenantContext
    from ragforge.evaluation.metrics import ndcg_at_k

    top_k = ctx.int_param("top_k", 10)
    reps = ctx.int_param("latency_repetitions", 5)
    broad_count = ctx.int_param("broad_queries", 20)
    candidates = ctx.int_param("rerank_candidates", 200)
    variants = list(ctx.param("rankings", DEFAULT_RANKINGS))  # type: ignore[call-overload]

    async with ctx.system() as system:
        await start_pipeline(ctx, system)
        seeded = await seed_corpus(ctx, system)
        ctx.report.add(
            "haystack seeding (setup)",
            kind="setup",
            **{k: v for k, v in seeded.items() if k != "ingest"},
        )
        if not ctx.report.check("haystack fully indexed", seeded["converged"]):
            return

        docs, queries = build_dataset()
        owner, other = system.tenants[0], system.tenants[1]
        pairs = [
            (tenant, SyntheticDocument(tenant.index, 0, 0, d.source_path, d.title, d.content, ""))
            for tenant in (owner, other)
            for d in docs
        ]
        before = await system.active_versions()
        stats, chunks = await ingest_documents(
            system, pairs, concurrency=8, timeout=ctx.cfg.workload.timeout_seconds
        )
        converged = await system.wait_converged(before + len(pairs), timeout=900)
        ctx.report.add(
            "relevance corpus (setup)",
            kind="setup",
            documents=len(docs),
            queries=len(queries),
            tenants=2,
            chunks=chunks,
            converged=converged["converged"],
        )
        if not ctx.report.check("relevance corpus indexed", converged["converged"]):
            return

        engine = system.engine
        assert engine is not None
        session_factory = create_session_factory(engine)

        def uow() -> PostgresUnitOfWork:
            return PostgresUnitOfWork(session_factory)

        context = TenantContext(tenant_id=owner.id, collection_id=system.collection_id(owner, 0))
        vocabulary = ctx.corpus.vocabulary
        broad = [
            " ".join(vocabulary[(i * 3 + j) % 12] for j in range(1 + i % 3))
            for i in range(broad_count)
        ]

        reference: dict[str, list[str]] = {}
        returned_docs: set[Any] = set()
        summary: dict[str, Any] = {}
        for variant in variants:
            authority = PostgresTenantChunkAuthority(
                uow,
                lexical_ranking=variant["ranking"],
                rank_normalization=int(variant.get("normalization", 0)),
                rerank_candidates=candidates,
            )
            scope = await authority.resolve_scope(context)

            per_kind: dict[str, dict[str, list[float]]] = {}
            judged_s: list[float] = []
            for q in queries:
                for rep in range(reps):
                    started = time.perf_counter()
                    results = await authority.lexical_search(scope, q.text, top_k * 3)
                    judged_s.append(time.perf_counter() - started)
                    if rep:
                        continue
                    returned_docs.update(r.chunk.document_id for r in results)
                    ranked = dedupe_documents(
                        [str(r.chunk.metadata.extra.get("file_path")) for r in results]
                    )[:top_k]
                    m = per_kind.setdefault(q.kind, {"recall": [], "mrr": [], "ndcg": []})
                    m["recall"].append(recall_at_k(ranked, q.judgments, top_k))
                    m["mrr"].append(reciprocal_rank(ranked, q.judgments))
                    m["ndcg"].append(ndcg_at_k(ranked, q.judgments, top_k))

            broad_s: list[float] = []
            agreement: list[float] = []
            for text in broad:
                for rep in range(reps):
                    started = time.perf_counter()
                    results = await authority.lexical_search(scope, text, top_k)
                    broad_s.append(time.perf_counter() - started)
                    if rep:
                        continue
                    returned_docs.update(r.chunk.document_id for r in results)
                    ids = [str(r.chunk.id) for r in results]
                    if variant["name"] == variants[0]["name"]:
                        reference[text] = ids
                    ref = reference.get(text, ids)
                    agreement.append(len(set(ids) & set(ref)) / max(1, len(ref)))

            def mean(values: list[float]) -> float:
                return round(statistics.fmean(values), 4) if values else 0.0

            all_metrics = {
                key: mean([v for kind in per_kind.values() for v in kind[key]])
                for key in ("recall", "mrr", "ndcg")
            }
            plan = await _explain(system, authority, scope, broad[-1], top_k)
            artifact = f"plan_lexical_{variant['name'].replace('/', '_')}.txt"
            (ctx.run_dir / artifact).write_text(plan, encoding="utf-8")
            execution = next((ln for ln in plan.splitlines() if "Execution Time" in ln), "")
            summary[variant["name"]] = {
                "ranking": variant["ranking"],
                "normalization": int(variant.get("normalization", 0)),
                f"recall@{top_k}": all_metrics["recall"],
                "mrr": all_metrics["mrr"],
                f"ndcg@{top_k}": all_metrics["ndcg"],
                "by_kind": {
                    kind: {key: mean(vals) for key, vals in m.items()}
                    for kind, m in per_kind.items()
                },
                "judged_latency_ms": summarize(judged_s),
                "broad_latency_ms": summarize(broad_s),
                f"broad_top{top_k}_overlap_with_{variants[0]['name']}": mean(agreement),
                "explain_execution": execution.strip(),
                "plan_artifact": artifact,
            }
            ctx.report.add(f"lexical ranking {variant['name']}", **summary[variant["name"]])

        async with engine.connect() as conn:
            from sqlalchemy import text as sql

            matches = []
            for q_text in broad[:5]:
                lexemes: list[str] = (
                    await conn.execute(
                        sql("SELECT tsvector_to_array(to_tsvector('english', :q))"), {"q": q_text}
                    )
                ).scalar_one()
                tsq = " | ".join(f"'{lx}'" for lx in lexemes)
                count: int = (
                    await conn.execute(
                        sql(
                            "SELECT count(*) FROM chunks WHERE tenant_id = :t AND "
                            "search_tsv @@ to_tsquery('simple', :q)"
                        ),
                        {"t": owner.id, "q": tsq},
                    )
                ).scalar_one()
                matches.append(int(count))
            leaks = int(
                (
                    await conn.execute(
                        sql(
                            "SELECT count(*) FROM documents WHERE id = ANY(:ids) "
                            "AND tenant_id <> :t"
                        ),
                        {"ids": list(returned_docs), "t": owner.id},
                    )
                ).scalar_one()
            )
            await conn.rollback()
        ctx.report.add(
            "broad query match-set sizes (tenant 0, all generations)",
            kind="context",
            sample_queries=broad[:5],
            matching_chunks=matches,
        )
        ctx.report.check(
            "lexical results never crossed tenants",
            leaks == 0 and bool(returned_docs),
            foreign_documents=leaks,
            documents_checked=len(returned_docs),
        )
        ctx.report.add("lexical ranking comparison", kind="summary", variants=summary)
