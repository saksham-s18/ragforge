"""Retrieval latency/throughput (dense, lexical, hybrid) through ``POST /api/v1/query``.

Setup (not measured): the corpus is ingested and fully indexed. Then:

1. Correctness pass over every query of every tenant and strategy. Each query embeds a
   document's unique anchor token, so the expected document is known exactly:
   * every cited chunk belongs to the caller's tenant and collection (tenant isolation);
   * every cited chunk belongs to an ACTIVE version of a live document (no stale or
     superseded content, no mixed generations);
   * citations reference real chunks (source path / chunk id consistent with PG);
   * recall@k / MRR of the expected document (quality signal, not a pass/fail gate);
   * cross-tenant probes: tenant A querying tenant B's anchors never sees B's content.
2. Load: closed loop per strategy and concurrency level with warm-up and measured phases.

Params: ``concurrency_levels`` (default [workload.concurrency]), ``cross_tenant_probes`` (50).
"""

from __future__ import annotations

import random
from typing import Any
from uuid import UUID

from sqlalchemy import text

from benchmarks.context import BenchContext
from benchmarks.runner import closed_loop, open_loop
from benchmarks.scenarios.common import seed_corpus, start_pipeline
from benchmarks.system import BenchSystem, BenchTenant

STRATEGY_LABEL = {"dense": "dense", "sparse": "lexical", "hybrid": "hybrid"}


async def chunk_facts(system: BenchSystem, chunk_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Authoritative facts for cited chunks, straight from PostgreSQL."""
    if not chunk_ids:
        return {}
    assert system.engine is not None
    async with system.engine.connect() as conn:
        rows = await conn.execute(
            text(
                """
                SELECT c.id, c.tenant_id, c.collection_id, v.status, d.deleted_at,
                       d.current_version_id = v.id AS is_current, d.canonical_source_path
                FROM chunks c
                JOIN document_versions v ON v.id = c.version_id
                JOIN documents d ON d.id = c.document_id
                WHERE c.id = ANY(:ids)
                """
            ),
            {"ids": [UUID(i) for i in chunk_ids]},
        )
        return {
            str(r[0]): {
                "tenant_id": r[1],
                "collection_id": r[2],
                "version_status": r[3],
                "deleted": r[4] is not None,
                "is_current": bool(r[5]),
                "source_path": r[6],
            }
            for r in rows
        }


async def correctness_pass(ctx: BenchContext, system: BenchSystem) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for strategy in ctx.cfg.workload.strategies:
        hits_at_1 = hits_at_k = total = 0
        rr_sum = 0.0
        violations: list[dict[str, Any]] = []
        cited: list[tuple[BenchTenant, int, str, str]] = []
        for tenant in system.tenants:
            for c in range(ctx.cfg.dataset.collections_per_tenant):
                for query in ctx.corpus.queries(tenant.index, c):
                    answer = await system.query(tenant, query, strategy, collection=c)
                    paths = [s.get("source_path") for s in answer["sources"]]
                    total += 1
                    if paths and paths[0] == query.expected_source_path:
                        hits_at_1 += 1
                    if query.expected_source_path in paths:
                        hits_at_k += 1
                        rr_sum += 1.0 / (paths.index(query.expected_source_path) + 1)
                    for source in answer["sources"]:
                        cited.append(
                            (tenant, c, str(source["chunk_id"]), str(source.get("source_path")))
                        )
        facts = await chunk_facts(system, {chunk for _, _, chunk, _ in cited})
        for tenant, c, chunk_id, path in cited:
            fact = facts.get(chunk_id)
            if fact is None:
                violations.append({"chunk": chunk_id, "issue": "cited chunk not in PostgreSQL"})
                continue
            if fact["tenant_id"] != tenant.id:
                violations.append({"chunk": chunk_id, "issue": "cross-tenant citation"})
            if fact["collection_id"] != system.collection_id(tenant, c):
                violations.append({"chunk": chunk_id, "issue": "cross-collection citation"})
            if fact["version_status"] != "active" or not fact["is_current"] or fact["deleted"]:
                violations.append(
                    {
                        "chunk": chunk_id,
                        "issue": "stale/inactive content",
                        **{k: fact[k] for k in ("version_status", "is_current", "deleted")},
                    }
                )
            if fact["source_path"] != path:
                violations.append({"chunk": chunk_id, "issue": "citation source mismatch"})
        label = STRATEGY_LABEL.get(strategy, strategy)
        results[label] = {
            "queries": total,
            "citations_checked": len(cited),
            "recall_at_1": round(hits_at_1 / total, 4) if total else None,
            f"recall_at_{ctx.cfg.workload.top_k}": round(hits_at_k / total, 4) if total else None,
            "mrr": round(rr_sum / total, 4) if total else None,
            "violations": violations[:20],
            "violation_count": len(violations),
        }
        ctx.report.check(
            f"{label}: citations tenant/collection-scoped, ACTIVE-only, consistent",
            not violations,
            citations=len(cited),
            violations=len(violations),
        )
    return results


async def cross_tenant_probes(ctx: BenchContext, system: BenchSystem, count: int) -> dict[str, Any]:
    if len(system.tenants) < 2:
        return {"skipped": "needs >= 2 tenants"}
    rng = random.Random(ctx.cfg.dataset.seed)
    leaks = 0
    probes = 0
    for _ in range(count):
        attacker, victim = rng.sample(system.tenants, 2)
        query = rng.choice(ctx.corpus.queries(victim.index, 0))
        for strategy in ctx.cfg.workload.strategies:
            answer = await system.query(attacker, query.text, strategy)
            probes += 1
            victim_prefix = f"bench/t{victim.index:03d}/"
            if any(
                str(s.get("source_path", "")).startswith(victim_prefix) for s in answer["sources"]
            ):
                leaks += 1
    ctx.report.check(
        "cross-tenant probes never return the victim's content",
        leaks == 0,
        probes=probes,
        leaks=leaks,
    )
    return {"probes": probes, "leaks": leaks}


async def run(ctx: BenchContext) -> None:
    cfg = ctx.cfg
    levels = ctx.ints_param("concurrency_levels", [cfg.workload.concurrency])
    async with ctx.system() as system:
        await start_pipeline(ctx, system)
        seeded = await seed_corpus(ctx, system)
        ctx.report.add(
            "corpus seeding (setup, not a retrieval measurement)",
            kind="setup",
            **{k: v for k, v in seeded.items() if k != "ingest"},
        )
        ctx.report.check("corpus fully indexed before measuring", seeded["converged"])
        if not seeded["converged"]:
            return
        ctx.report.add("correctness", **await correctness_pass(ctx, system))
        ctx.report.add(
            "cross-tenant isolation",
            **await cross_tenant_probes(ctx, system, ctx.int_param("cross_tenant_probes", 50)),
        )

        queries = [
            (tenant, c, q)
            for tenant in system.tenants
            for c in range(cfg.dataset.collections_per_tenant)
            for q in ctx.corpus.queries(tenant.index, c)
        ]
        random.Random(cfg.dataset.seed).shuffle(queries)
        operations: list[dict[str, Any]] = []
        system.monitor.start()
        try:
            for strategy in cfg.workload.strategies:
                for level in levels:
                    for rep in range(cfg.workload.repetitions):

                        async def op(seq: int, strategy: str = strategy) -> None:
                            tenant, c, q = queries[seq % len(queries)]
                            await system.query(tenant, q, strategy, collection=c)

                        if cfg.workload.rate_per_second:
                            stats = await open_loop(
                                strategy,
                                op,
                                rate_per_second=cfg.workload.rate_per_second,
                                warmup_seconds=cfg.workload.warmup_seconds,
                                measure_seconds=cfg.workload.measure_seconds,
                                timeout=cfg.workload.timeout_seconds,
                            )
                        else:
                            stats = await closed_loop(
                                strategy,
                                op,
                                concurrency=level,
                                warmup_seconds=cfg.workload.warmup_seconds,
                                measure_seconds=cfg.workload.measure_seconds,
                                timeout=cfg.workload.timeout_seconds,
                            )
                        data = stats.to_dict()
                        data["label"] = (
                            f"{STRATEGY_LABEL.get(strategy, strategy)} c={level} rep={rep}"
                        )
                        data["strategy"] = STRATEGY_LABEL.get(strategy, strategy)
                        data["repetition"] = rep
                        operations.append(data)
        finally:
            resources = system.monitor.stop()
        ctx.report.add(
            "query load (API end-to-end, stub LLM)",
            operations=operations,
            resources=resources,
            chunks_in_corpus=seeded["chunks"],
        )
        for data in operations:
            ctx.report.check(
                f"{data['label']}: no errors/timeouts",
                not data["errors"] and data["timeouts"] == 0,
                errors=data["errors"],
                timeouts=data["timeouts"],
            )
