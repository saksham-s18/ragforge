"""Collection provisioning: bursts of concurrent first ingestions into new collections.

Each round sends ``clients`` simultaneous ingestions to a collection that does not exist yet,
so every request races to auto-provision it. Measures the burst (first acknowledgement, last
acknowledgement) and counts every non-202 by kind. Found defect D3 (deadlock -> HTTP 500).
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from typing import Any

from benchmarks.context import BenchContext
from benchmarks.runner import OperationError
from benchmarks.stats import summarize


async def run(ctx: BenchContext) -> None:
    rounds = ctx.int_param("rounds", 30)
    clients = ctx.int_param("clients", 32)
    async with ctx.system() as system:
        await system.provision_tenants()
        await asyncio.to_thread(system.start_api)
        system.monitor.start()
        tenant = system.tenants[0]
        failures: Counter[str] = Counter()
        bursts: list[float] = []
        firsts: list[float] = []
        rounds_with_failures = 0
        for r in range(rounds):
            docs = [ctx.corpus.document(0, r, i) for i in range(clients)]
            started = time.perf_counter()
            acked: list[float] = []

            async def one(doc: Any, started: float = started, acked: list[float] = acked) -> None:
                await system.ingest(tenant, doc)
                acked.append(time.perf_counter() - started)

            results = await asyncio.gather(*(one(d) for d in docs), return_exceptions=True)
            errors = [x for x in results if isinstance(x, BaseException)]
            rounds_with_failures += bool(errors)
            for exc in errors:
                failures[exc.kind if isinstance(exc, OperationError) else type(exc).__name__] += 1
            if acked:
                firsts.append(min(acked))
                bursts.append(max(acked))
        resources = system.monitor.stop()
        ctx.report.add(
            "first-ingestion bursts into new collections",
            rounds=rounds,
            clients=clients,
            requests=rounds * clients,
            failed_requests=sum(failures.values()),
            failures_by_kind=dict(failures),
            rounds_with_failures=rounds_with_failures,
            first_ack=summarize(firsts),
            burst_complete=summarize(bursts),
            resources=resources,
        )
        ctx.report.check(
            "every concurrent first ingestion was acknowledged",
            not failures,
            detail=str(dict(failures)) if failures else "",
        )
