"""Worker scaling: indexing workers and outbox publishers draining a fixed backlog.

Indexing: with indexers stopped, N documents are ingested and published to Kafka (the
backlog) - as far as the publisher's admission cap allows (M1.8: with the default cap
the rest of the backlog waits in the outbox and the drain then includes publishing).
k indexers are then started and the drain is timed. Reported: total drain
time (includes consumer-group join/rebalance) and steady-state throughput between 10%
and 90% completion (excludes startup). Kafka parallelism is capped by the partition
count, so k > partitions cannot add throughput.

Outbox: with publishers stopped, N documents are ingested (outbox rows pending); p
publishers are started and the time until every row is published is measured.

Params: ``indexer_counts`` ([1, 2, 3, 6]), ``publisher_counts`` ([1, 2, 4]),
``backlog_documents`` (documents_per_collection).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from benchmarks.context import BenchContext
from benchmarks.scenarios.common import ingest_documents
from benchmarks.system import BenchSystem

SETTLE = 2.5  # one worker metrics snapshot interval + margin


def _steady_rate(timeline: list[dict[str, Any]], key: str, base: int, total: int) -> float | None:
    """Rate between 10% and 90% of ``total`` progress (above ``base``)."""
    lo, hi = base + 0.1 * total, base + 0.9 * total
    t_lo: float | None = next((float(p["t"]) for p in timeline if p[key] >= lo), None)
    t_hi: float | None = next((float(p["t"]) for p in timeline if p[key] >= hi), None)
    if t_lo is None or t_hi is None or t_hi <= t_lo:
        return None
    return round((hi - lo) / (t_hi - t_lo), 2)


async def _outbox_pending(system: BenchSystem) -> int:
    counts = await system.counts()
    return counts["outbox_events"].get("pending", 0) + counts["outbox_events"].get("processing", 0)


async def _wait_publishing_settled(system: BenchSystem, quiet: float = 3.0) -> None:
    """Until the outbox is empty, or stops shrinking (held back by admission control)."""
    last, since = -1, time.perf_counter()
    while (pending := await _outbox_pending(system)) > 0:
        if pending != last:
            last, since = pending, time.perf_counter()
        elif time.perf_counter() - since >= quiet:
            return
        await asyncio.sleep(0.25)


async def run(ctx: BenchContext) -> None:
    cfg = ctx.cfg
    indexer_counts = ctx.ints_param("indexer_counts", [1, 2, 3, 6])
    publisher_counts = ctx.ints_param("publisher_counts", [1, 2, 4])
    backlog = ctx.int_param("backlog_documents", cfg.dataset.documents_per_collection)
    async with ctx.system() as system:
        await system.provision_tenants()
        await asyncio.to_thread(system.start_api)
        tenant = system.tenants[0]
        collection = 0
        expected_active = 0

        # Warm-up (discarded): Qdrant collection creation, first group join.
        outbox = system.start_outbox(1)
        indexers = system.start_indexers(1)
        warm = [(tenant, ctx.corpus.document(0, 99, i)) for i in range(10)]
        await ingest_documents(system, warm, concurrency=4, timeout=cfg.workload.timeout_seconds)
        expected_active += 10
        await system.wait_converged(expected_active, timeout=300)

        indexing_rows: list[dict[str, Any]] = []
        outbox_rows: list[dict[str, Any]] = []
        system.monitor.start()
        try:
            for k in indexer_counts:
                for proc in indexers:
                    system.stop(proc)
                pairs = [(tenant, ctx.corpus.document(0, collection, i)) for i in range(backlog)]
                collection += 1
                _, chunks = await ingest_documents(
                    system, pairs, concurrency=16, timeout=cfg.workload.timeout_seconds
                )
                await _wait_publishing_settled(system)
                held_in_outbox = await _outbox_pending(system)
                await asyncio.sleep(SETTLE)
                indexers = system.start_indexers(k, start_index=100 * k)
                stop = asyncio.Event()
                progress = asyncio.create_task(system.sample_progress(stop, interval=0.25))
                started = time.perf_counter()
                converged = await system.wait_converged(expected_active + backlog, timeout=3600)
                drain = time.perf_counter() - started
                stop.set()
                timeline = await progress
                await asyncio.sleep(SETTLE)
                stages = system.stage_breakdown(
                    {
                        k_: v
                        for k_, v in system.worker_metrics().items()
                        if k_.startswith(tuple(p.label for p in indexers))
                    }
                )
                first_active_t = next(
                    (p["t"] for p in timeline if p["active"] > expected_active), None
                )
                indexing_rows.append(
                    {
                        "indexers": k,
                        "kafka_partitions": cfg.pipeline.kafka_partitions,
                        "backlog_documents": backlog,
                        "backlog_chunks": chunks,
                        "held_in_outbox_at_start_by_admission_cap": held_in_outbox,
                        "drain_seconds_including_startup": round(drain, 2),
                        "first_activation_after_seconds": first_active_t,
                        "steady_docs_per_second": _steady_rate(
                            timeline, "active", expected_active, backlog
                        ),
                        "overall_docs_per_second": round(backlog / drain, 2),
                        "worker_stage_breakdown": stages,
                        "converged": converged["converged"],
                    }
                )
                ctx.report.check(
                    f"{k} indexers: backlog fully indexed, no DLQ",
                    converged["converged"]
                    and converged["counts"]["outbox_events"].get("dead_letter", 0) == 0,
                )
                expected_active += backlog

            for p in publisher_counts:
                for proc in outbox:
                    system.stop(proc)
                pairs = [(tenant, ctx.corpus.document(0, collection, i)) for i in range(backlog)]
                collection += 1
                await ingest_documents(
                    system, pairs, concurrency=16, timeout=cfg.workload.timeout_seconds
                )
                pending = await _outbox_pending(system)
                outbox = system.start_outbox(p, start_index=100 * p)
                started = time.perf_counter()
                first_drop: float | None = None
                while (remaining := await _outbox_pending(system)) > 0:
                    if first_drop is None and remaining < pending:
                        first_drop = time.perf_counter() - started
                    await asyncio.sleep(0.05)
                elapsed = time.perf_counter() - started
                active = elapsed - (first_drop or 0.0)
                outbox_rows.append(
                    {
                        "publishers": p,
                        "events": pending,
                        "seconds_including_startup": round(elapsed, 2),
                        "first_publish_after_seconds": round(first_drop, 2) if first_drop else None,
                        "events_per_second_after_first_publish": round(pending / active, 1)
                        if active > 0
                        else None,
                    }
                )
                converged = await system.wait_converged(expected_active + backlog, timeout=3600)
                ctx.report.check(
                    f"{p} publishers: all events delivered and indexed", converged["converged"]
                )
                expected_active += backlog
        finally:
            resources = system.monitor.stop()
        ctx.report.add("indexing worker scaling", rows=indexing_rows, resources=resources)
        ctx.report.add("outbox publisher scaling", rows=outbox_rows)
