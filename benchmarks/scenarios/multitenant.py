"""Noisy neighbour: does one tenant's ingestion flood hurt another tenant?

Tenant 0 is "noisy", tenant 1 the "victim"; both are seeded first. Two phases:

* quiet:  victim query load (closed loop) + victim freshness probes (ingest one document,
          time until its version is ACTIVE);
* noisy:  the same victim workload while the noisy tenant ingests a large batch at high
          concurrency (outbox, Kafka partitions and workers are shared, FIFO).

Reported: victim query latency and freshness in both phases, noisy throughput, and
whether any victim query saw noisy content (isolation is also re-checked under load).

Params: ``noisy_documents`` (1000), ``noisy_concurrency`` (32), ``victim_query_concurrency``
(4), ``freshness_probes`` (5).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any
from uuid import UUID

from sqlalchemy import text

from benchmarks.context import BenchContext
from benchmarks.runner import closed_loop
from benchmarks.scenarios.common import ingest_documents, seed_corpus, start_pipeline
from benchmarks.stats import summarize
from benchmarks.system import BenchSystem, BenchTenant


async def _version_active(system: BenchSystem, version_id: UUID) -> bool:
    assert system.engine is not None
    async with system.engine.connect() as conn:
        status = await conn.scalar(
            text("SELECT status FROM document_versions WHERE id = :v"), {"v": version_id}
        )
    return bool(status == "active")


async def _freshness_probes(
    ctx: BenchContext, system: BenchSystem, victim: BenchTenant, count: int, offset: int
) -> list[float]:
    """Sequential probes: ingest one new document, wait until ACTIVE."""
    out: list[float] = []
    for i in range(count):
        doc = ctx.corpus.document(victim.index, 0, 100_000 + offset + i)
        started = time.perf_counter()
        receipt = await system.ingest(victim, doc)
        version = UUID(str(receipt["version_id"]))
        while not await _version_active(system, version):
            if time.perf_counter() - started > 1800:
                break
            await asyncio.sleep(0.1)
        out.append(time.perf_counter() - started)
    return out


async def run(ctx: BenchContext) -> None:
    cfg = ctx.cfg
    if cfg.dataset.tenants < 2:
        raise ValueError("multitenant scenario needs dataset.tenants >= 2")
    noisy_docs = ctx.int_param("noisy_documents", 1000)
    noisy_conc = ctx.int_param("noisy_concurrency", 32)
    victim_conc = ctx.int_param("victim_query_concurrency", 4)
    probes = ctx.int_param("freshness_probes", 5)
    async with ctx.system() as system:
        await start_pipeline(ctx, system)
        seeded = await seed_corpus(ctx, system)
        if not ctx.report.check("corpus indexed", seeded["converged"]):
            return
        noisy, victim = system.tenants[0], system.tenants[1]
        victim_queries = ctx.corpus.queries(victim.index, 0)
        leaks = 0

        async def victim_query(seq: int) -> None:
            nonlocal leaks
            answer = await system.query(victim, victim_queries[seq % len(victim_queries)], "hybrid")
            if any(
                str(s.get("source_path", "")).startswith("bench/t000/") for s in answer["sources"]
            ):
                leaks += 1

        async def phase(label: str, offset: int, noisy_load: bool) -> dict[str, Any]:
            noisy_task = None
            if noisy_load:
                pairs = [
                    (noisy, ctx.corpus.document(0, 0, 50_000 + offset + i))
                    for i in range(noisy_docs)
                ]
                noisy_task = asyncio.create_task(
                    ingest_documents(
                        system,
                        pairs,
                        concurrency=noisy_conc,
                        timeout=cfg.workload.timeout_seconds,
                        name="noisy_ingest",
                    )
                )
                await asyncio.sleep(2.0)  # let a backlog build before measuring the victim
            queries_task = asyncio.create_task(
                closed_loop(
                    f"victim hybrid ({label})",
                    victim_query,
                    concurrency=victim_conc,
                    warmup_seconds=cfg.workload.warmup_seconds,
                    measure_seconds=cfg.workload.measure_seconds,
                    timeout=cfg.workload.timeout_seconds,
                )
            )
            fresh = await _freshness_probes(ctx, system, victim, probes, offset)
            q_stats = await queries_task
            result: dict[str, Any] = {
                "victim_queries": {
                    **q_stats.to_dict(),
                    "label": f"victim hybrid c={victim_conc} ({label})",
                },
                "victim_freshness": summarize(fresh),
            }
            if noisy_task is not None:
                noisy_stats, chunks = await noisy_task
                result["noisy_ingest"] = {
                    **noisy_stats,
                    "label": f"noisy ingest c={noisy_conc}",
                    "chunks": chunks,
                }
            return result

        system.monitor.start()
        try:
            quiet = await phase("quiet", 0, noisy_load=False)
            counts = await system.counts()
            noisy_phase = await phase("noisy", 10_000, noisy_load=True)
            converged = await system.wait_converged(
                counts["document_versions"].get("active", 0) + noisy_docs + probes, timeout=3600
            )
        finally:
            resources = system.monitor.stop()
        ops = [quiet["victim_queries"], noisy_phase["victim_queries"]]
        if "noisy_ingest" in noisy_phase:
            ops.append(noisy_phase["noisy_ingest"])
        ctx.report.add(
            "noisy neighbour",
            operations=ops,
            victim_freshness_quiet_ms=quiet["victim_freshness"],
            victim_freshness_noisy_ms=noisy_phase["victim_freshness"],
            resources=resources,
        )
        ctx.report.check("victim never saw noisy tenant content", leaks == 0, leaks=leaks)
        ctx.report.check("everything converged after the flood", converged["converged"])
        for op in ops:
            ctx.report.check(
                f"{op['label']}: no errors/timeouts",
                not op["errors"] and not op["timeouts"],
                errors=op["errors"],
                timeouts=op["timeouts"],
            )
