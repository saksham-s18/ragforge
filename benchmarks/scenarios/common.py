"""Helpers shared by scenarios."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from benchmarks.context import BenchContext
from benchmarks.dataset import SyntheticDocument
from benchmarks.runner import fixed_workload
from benchmarks.system import BenchSystem, BenchTenant


async def ingest_documents(
    system: BenchSystem,
    pairs: list[tuple[BenchTenant, SyntheticDocument]],
    *,
    concurrency: int,
    timeout: float,
    name: str = "api_ingest",
) -> tuple[dict[str, Any], int]:
    """Ingest through the API; returns (operation stats, total chunks accepted)."""
    chunks = 0

    async def op(pair: tuple[BenchTenant, SyntheticDocument]) -> None:
        nonlocal chunks
        receipt = await system.ingest(*pair)
        chunks += int(receipt.get("chunk_count", 0))

    stats = await fixed_workload(name, pairs, op, concurrency=concurrency, timeout=timeout)
    data = stats.to_dict()
    data["chunks_accepted"] = chunks
    return data, chunks


async def seed_corpus(
    ctx: BenchContext, system: BenchSystem, *, concurrency: int = 16, timeout: float = 900.0
) -> dict[str, Any]:
    """Load the full configured corpus and wait for convergence (setup, not measured)."""
    pairs = [
        (tenant, doc)
        for tenant in system.tenants
        for c in range(ctx.cfg.dataset.collections_per_tenant)
        for doc in ctx.corpus.documents(tenant.index, c)
    ]
    started = time.perf_counter()
    stats, chunks = await ingest_documents(
        system, pairs, concurrency=concurrency, timeout=ctx.cfg.workload.timeout_seconds
    )
    converged = await system.wait_converged(len(pairs), timeout=timeout)
    return {
        "documents": len(pairs),
        "chunks": chunks,
        "ingest": stats,
        "converged": converged["converged"],
        "seconds_total": round(time.perf_counter() - started, 2),
        "final_counts": converged["counts"],
    }


async def start_pipeline(ctx: BenchContext, system: BenchSystem) -> None:
    await system.provision_tenants()
    # Blocking subprocess startup: run off-loop so nothing else is starved.
    await asyncio.to_thread(system.start_api)
    system.start_outbox()
    system.start_indexers()
