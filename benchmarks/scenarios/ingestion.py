"""Ingestion and indexing throughput: API accept latency + end-to-end time-to-ACTIVE.

For every (batch size, client concurrency) cell a fresh, never-seen batch of documents is
ingested through ``POST /api/v1/ingest`` into its own collection. Measured per cell:
API latency/throughput (202 accept = PostgreSQL commit of doc+version+chunks+outbox) and
end-to-end indexing time from first request to every version ACTIVE with an empty
outbox (outbox -> Kafka -> worker -> embed -> Qdrant -> PG activation).

Params: ``sizes`` (docs per cell, default [documents_per_collection]),
``concurrency_levels`` (default [workload.concurrency]), ``warmup_documents`` (20).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from benchmarks.context import BenchContext
from benchmarks.scenarios.common import ingest_documents, start_pipeline

# Workers log a metrics snapshot every 2 s; waiting longer guarantees a current one.
SNAPSHOT_SETTLE_SECONDS = 2.5


async def run(ctx: BenchContext) -> None:
    cfg = ctx.cfg
    sizes = ctx.ints_param("sizes", [cfg.dataset.documents_per_collection])
    levels = ctx.ints_param("concurrency_levels", [cfg.workload.concurrency])
    warmup_docs = ctx.int_param("warmup_documents", 20)
    async with ctx.system() as system:
        await start_pipeline(ctx, system)
        tenant = system.tenants[0]
        # Warm-up (discarded): JIT/caches, Kafka group join, Qdrant collection creation.
        warm = [(tenant, ctx.corpus.document(0, 90, i)) for i in range(warmup_docs)]
        await ingest_documents(system, warm, concurrency=4, timeout=cfg.workload.timeout_seconds)
        warm_converged = await system.wait_converged(warmup_docs, timeout=300)
        ctx.report.add(
            "warm-up (discarded)",
            kind="setup",
            converged=warm_converged["converged"],
            seconds=round(warm_converged["seconds"], 2),
        )
        expected_active = warmup_docs
        cells: list[dict[str, Any]] = []
        system.monitor.start()
        try:
            for cell_index, (size, level) in enumerate((s, c) for s in sizes for c in levels):
                pairs = [(tenant, ctx.corpus.document(0, cell_index, i)) for i in range(size)]
                await asyncio.sleep(SNAPSHOT_SETTLE_SECONDS)  # let workers log a fresh snapshot
                baseline = system.worker_metrics()
                stop = asyncio.Event()
                progress = asyncio.create_task(system.sample_progress(stop, interval=0.5))
                started = time.perf_counter()
                api, chunks = await ingest_documents(
                    system, pairs, concurrency=level, timeout=cfg.workload.timeout_seconds
                )
                accepted = int(api["succeeded"])
                expected_active += accepted
                converged = await system.wait_converged(expected_active, timeout=1800)
                e2e = time.perf_counter() - started
                stop.set()
                timeline = await progress
                await asyncio.sleep(SNAPSHOT_SETTLE_SECONDS)
                stages = system.stage_breakdown(system.worker_metrics(), baseline)
                peak_backlog = max((p["outbox_pending"] for p in timeline), default=0)
                api["label"] = f"ingest n={size} c={level}"
                cells.append(
                    {
                        "documents": size,
                        "client_concurrency": level,
                        "api": api,
                        "chunks": chunks,
                        "end_to_end_seconds": round(e2e, 3),
                        "end_to_end_docs_per_second": round(accepted / e2e, 2) if e2e else None,
                        "end_to_end_chunks_per_second": round(chunks / e2e, 1) if e2e else None,
                        "indexing_lag_after_last_accept_seconds": round(
                            e2e - api["wall_seconds"], 3
                        ),
                        "peak_outbox_backlog": peak_backlog,
                        "worker_stage_breakdown": stages,
                        "converged": converged["converged"],
                        "final_counts": converged["counts"],
                        "timeline": timeline[:: max(1, len(timeline) // 60)],
                    }
                )
                ctx.report.check(
                    f"cell n={size} c={level}: all accepted docs ACTIVE, no DLQ",
                    converged["converged"]
                    and converged["counts"]["outbox_events"].get("dead_letter", 0) == 0
                    and accepted == size,
                    accepted=accepted,
                    dead_letter=converged["counts"]["outbox_events"].get("dead_letter", 0),
                )
        finally:
            resources = system.monitor.stop()
        ctx.report.add(
            "ingestion cells",
            operations=[c["api"] for c in cells],
            cells=[{k: v for k, v in c.items() if k != "api"} for c in cells],
            topology={
                "api_processes": cfg.pipeline.api_processes,
                "outbox_publishers": cfg.pipeline.outbox_publishers,
                "indexing_workers": cfg.pipeline.indexing_workers,
                "kafka_partitions": cfg.pipeline.kafka_partitions,
                "embedding_provider": cfg.pipeline.embedding_provider,
            },
            resources=resources,
        )
