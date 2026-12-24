"""Embedding migration, retry reconstruction and reconciliation at increasing sizes.

For each collection size N (fresh collection, fully indexed through the pipeline):

* ``start()``: since M1.8 a short initialization (collection ``FOR UPDATE`` for a few
  statements) followed by the online staging backfill in bounded batches (collection
  ``FOR SHARE``). Measured: init and staging durations, the latency of one API ingest
  issued during init (the M1.7 probe), and write availability: ``concurrent_writers``
  clients keep updating random existing documents of the collection through the whole
  init + staging window (latency distribution and errors). M1.7 baseline for the same
  probe: the ingest waited for the whole one-transaction staging (27.8 s at N=1000);
* backfill time until every target copy is ACTIVE (outbox -> Kafka -> workers);
* ``verify()`` duration;
* retry reconstruction: a controlled share of target versions is marked FAILED in the
  scratch DB (simulated target-index failures), then ``retry()`` is timed. While it runs a
  probe takes the migration row ``FOR UPDATE`` (activate/rollback's first lock) and the
  wait is measured. Deferred work (500-per-call cap) is re-driven until none remains;
* ``activate()`` duration, with queries running through the switch (200/503 only, and
  every citation checked against ACTIVE versions afterwards);
* reconciliation: clean scan duration, then K points deleted from Qdrant (controlled
  drift in the run's own collection), detect (repair=False), repair, re-scan.

Params: ``sizes`` ([100, 500, 1000]), ``failed_fraction`` (0.6), ``drift_points`` (25),
``concurrent_writers`` (4), ``backfill_batch_size`` (100).
"""

from __future__ import annotations

import asyncio
import contextlib
import random
import time
from collections import Counter
from typing import Any
from uuid import UUID

from sqlalchemy import text

from benchmarks.context import BenchContext
from benchmarks.runner import OperationError
from benchmarks.scenarios.common import ingest_documents, start_pipeline
from benchmarks.scenarios.retrieval import chunk_facts
from benchmarks.stats import summarize
from benchmarks.system import BenchSystem


def _services(ctx: BenchContext, system: BenchSystem) -> dict[str, Any]:
    from qdrant_client import AsyncQdrantClient

    from ragforge.adapters.embedding_space_registry import QdrantEmbeddingSpaceRegistry
    from ragforge.adapters.embeddings.deterministic import DeterministicEmbeddingProvider
    from ragforge.adapters.embeddings.factory import EmbeddingProviderOptions
    from ragforge.adapters.postgres import PostgresUnitOfWork, create_session_factory
    from ragforge.adapters.vector_stores.qdrant import QdrantVectorStore
    from ragforge.services.embedding_migration import EmbeddingMigrationService
    from ragforge.services.reconciliation import QdrantReconciliationService

    assert system.engine is not None
    factory = create_session_factory(system.engine)

    def uow() -> PostgresUnitOfWork:
        return PostgresUnitOfWork(factory)

    client = AsyncQdrantClient(url=ctx.cfg.target.qdrant_url, check_compatibility=False)
    registry = QdrantEmbeddingSpaceRegistry(
        client, provider_options=EmbeddingProviderOptions(), owns_client=False
    )
    store = QdrantVectorStore(
        client=client,
        collection_name=ctx.infra.qdrant_collection,
        dimension=ctx.cfg.pipeline.embedding_dimension,
    )
    return {
        "client": client,
        "uow": uow,
        "registry": registry,
        "migration": EmbeddingMigrationService(uow, registry),
        "reconcile": QdrantReconciliationService(
            uow,
            store,
            embedding_provider=DeterministicEmbeddingProvider(ctx.cfg.pipeline.embedding_dimension),
            space_registry=registry,
        ),
    }


async def _lock_wait_probe(system: BenchSystem, sql: str, params: dict[str, Any]) -> float:
    """Time to acquire a row lock in a separate transaction (released immediately)."""
    assert system.engine is not None
    async with system.engine.connect() as conn:
        started = time.perf_counter()
        await conn.execute(text(sql), params)
        waited = time.perf_counter() - started
        await conn.rollback()
    return waited


async def _wait_backfill(svc: Any, migration_id: UUID, timeout: float) -> dict[str, Any]:
    started = time.perf_counter()
    progress: dict[str, Any] = {}
    while time.perf_counter() - started < timeout:
        progress = await svc.progress(migration_id)
        if progress.get("pending_documents", 1) == 0:
            return {"seconds": time.perf_counter() - started, "progress": progress, "done": True}
        await asyncio.sleep(0.5)
    return {"seconds": time.perf_counter() - started, "progress": progress, "done": False}


async def run(ctx: BenchContext) -> None:
    from ragforge.adapters.vector_stores.qdrant import generate_qdrant_point_id
    from ragforge.domain.models import EmbeddingSpaceSpec

    cfg = ctx.cfg
    sizes = ctx.ints_param("sizes", [100, 500, 1000])
    writers = ctx.int_param("concurrent_writers", 4)
    batch_size = ctx.int_param("backfill_batch_size", 100)
    failed_fraction = ctx.float_param("failed_fraction", 0.6)
    drift_points = ctx.int_param("drift_points", 25)
    async with ctx.system() as system:
        await start_pipeline(ctx, system)
        svc = _services(ctx, system)
        migration_svc = svc["migration"]
        tenant = system.tenants[0]
        target_qdrant = ctx.infra.qdrant_name("target")
        ctx.infra.track_qdrant_collection(target_qdrant)
        target_space = await migration_svc.register_space(
            EmbeddingSpaceSpec(provider="deterministic", model="deterministic-v1", dimension=32),
            name=f"bench-target-{ctx.infra.run_id}",
            qdrant_collection=target_qdrant,
        )
        results: list[dict[str, Any]] = []
        total_docs = 0
        try:
            for size_index, size in enumerate(sizes):
                collection = 10 + size_index
                cid = system.collection_id(tenant, collection)
                pairs = [(tenant, ctx.corpus.document(0, collection, i)) for i in range(size)]
                await ingest_documents(
                    system, pairs, concurrency=16, timeout=cfg.workload.timeout_seconds
                )
                total_docs += size
                seeded = await system.wait_converged(total_docs, timeout=3600)
                if not ctx.report.check(
                    f"n={size}: source collection indexed", seeded["converged"]
                ):
                    break
                row: dict[str, Any] = {"documents": size}

                # --- start(): M1.8 = short init + online batched staging ---------------
                # Continuous writers update random pre-existing documents for the whole
                # init + staging window: their latency is the write availability.
                writers_stop = asyncio.Event()
                write_latencies: list[float] = []
                write_errors: Counter[str] = Counter()

                async def writer(
                    w: int,
                    size: int = size,
                    collection: int = collection,
                    writers_stop: asyncio.Event = writers_stop,
                    write_latencies: list[float] = write_latencies,
                    write_errors: Counter[str] = write_errors,
                ) -> None:
                    rng = random.Random(f"{cfg.dataset.seed}:{size}:{w}")
                    while not writers_stop.is_set():
                        doc = ctx.corpus.document(
                            0, collection, rng.randrange(size), revision=rng.randint(1, 10**6)
                        )
                        t = time.perf_counter()
                        try:
                            await system.ingest(tenant, doc)
                            write_latencies.append(time.perf_counter() - t)
                        except OperationError as exc:
                            write_errors[exc.kind] += 1

                writer_tasks = [asyncio.create_task(writer(w)) for w in range(writers)]
                await asyncio.sleep(1.0)  # writers in steady state before the migration
                probe_doc = ctx.corpus.document(0, collection, size + 1)
                t0 = time.perf_counter()
                init_task = asyncio.create_task(
                    migration_svc.start(
                        tenant_id=tenant.id,
                        collection_id=cid,
                        target_space_ref=target_space.id,
                        requested_by="bench",
                        backfill=False,
                    )
                )
                await asyncio.sleep(0.005)
                probe_started = time.perf_counter()
                probe_ok: str = "accepted"
                try:
                    await system.ingest(tenant, probe_doc)
                except OperationError as exc:
                    probe_ok = exc.kind
                probe_latency = time.perf_counter() - probe_started
                migration = await init_task
                init_seconds = time.perf_counter() - t0
                t1 = time.perf_counter()
                staging = await migration_svc.backfill(migration.id, batch_size=batch_size)
                staging_seconds = time.perf_counter() - t1
                writers_stop.set()
                await asyncio.gather(*writer_tasks)
                row["start_seconds"] = round(time.perf_counter() - t0, 3)
                row["staging"] = {
                    "init_seconds": round(init_seconds, 3),
                    "staging_seconds": round(staging_seconds, 3),
                    "batch_size": batch_size,
                    "batches": staging["batches"],
                    "documents_copied": staging["staged"],
                    "documents_scanned": staging["scanned"],
                    "complete": staging["complete"],
                }
                row["ingest_during_start"] = {
                    "latency_seconds": round(probe_latency, 3),
                    "outcome": probe_ok,
                    "issued_during_init": probe_started - t0 < init_seconds,
                }
                row["write_availability_during_migration_start"] = {
                    "writers": writers,
                    "writes": len(write_latencies),
                    "errors": dict(write_errors),
                    "latency": summarize(write_latencies),
                }
                ctx.report.check(
                    f"n={size}: staging complete, every concurrent write accepted",
                    staging["complete"] and not write_errors and probe_ok == "accepted",
                    errors=dict(write_errors),
                )
                total_docs += 1

                backfill = await _wait_backfill(migration_svc, migration.id, timeout=3600)
                row["backfill_seconds"] = round(backfill["seconds"], 2)
                row["backfill_docs_per_second"] = (
                    round(size / backfill["seconds"], 2) if backfill["seconds"] else None
                )
                ctx.report.check(
                    f"n={size}: backfill completed",
                    backfill["done"],
                    progress={
                        k: backfill["progress"].get(k)
                        for k in (
                            "live_documents",
                            "ready_documents",
                            "pending_documents",
                            "dead_lettered_events",
                        )
                    },
                )

                t = time.perf_counter()
                verification = await migration_svc.verify(migration.id)
                row["verify_seconds"] = round(time.perf_counter() - t, 3)
                row["verify_complete"] = verification.complete
                row["verify_expected_points"] = verification.expected_points
                ctx.report.check(
                    f"n={size}: verify() complete before activation",
                    verification.complete,
                    missing_points=verification.missing_points,
                    pending=len(verification.pending_document_ids),
                )

                # --- retry reconstruction with controlled failures --------------------
                assert system.engine is not None
                async with system.engine.begin() as conn:
                    ids = [
                        r[0]
                        for r in await conn.execute(
                            text(
                                "SELECT id FROM document_versions WHERE tenant_id=:t "
                                "AND collection_id=:c AND collection_generation=:g "
                                "AND status='active' ORDER BY id"
                            ),
                            {"t": tenant.id, "c": cid, "g": migration.target_generation},
                        )
                    ]
                    failed = random.Random(cfg.dataset.seed + size).sample(
                        ids, int(len(ids) * failed_fraction)
                    )
                    await conn.execute(
                        text("UPDATE document_versions SET status='failed' WHERE id = ANY(:ids)"),
                        {"ids": failed},
                    )
                rounds: list[dict[str, Any]] = []
                for _round in range(10):
                    retry_task = asyncio.create_task(migration_svc.retry(migration.id))
                    t = time.perf_counter()
                    await asyncio.sleep(0.05)
                    lock_wait = None
                    if not retry_task.done():
                        lock_wait = await _lock_wait_probe(
                            system,
                            "SELECT id FROM embedding_migrations WHERE id=:i FOR UPDATE",
                            {"i": migration.id},
                        )
                    outcome = await retry_task
                    rounds.append(
                        {
                            "seconds": round(time.perf_counter() - t, 3),
                            "transition_lock_wait_seconds": round(lock_wait, 3)
                            if lock_wait is not None
                            else None,
                            **{
                                k: outcome.get(k)
                                for k in (
                                    "reconstructed",
                                    "deferred",
                                    "replayed",
                                    "requeued",
                                    "in_flight",
                                )
                            },
                        }
                    )
                    if not outcome.get("deferred"):
                        break
                reindexed = await _wait_backfill(migration_svc, migration.id, timeout=3600)
                row["retry"] = {
                    "failed_injected": len(failed),
                    "rounds": rounds,
                    "reconstructed_total": sum(int(r["reconstructed"] or 0) for r in rounds),
                    "reindex_seconds_after_last_retry": round(reindexed["seconds"], 2),
                }
                ctx.report.check(
                    f"n={size}: retry reconstructed every failed copy and converged",
                    row["retry"]["reconstructed_total"] == len(failed) and reindexed["done"],
                    failed=len(failed),
                    reconstructed=row["retry"]["reconstructed_total"],
                )

                # --- activate with queries in flight -------------------------------------
                statuses: dict[str, int] = {}
                stop = asyncio.Event()

                async def query_through_switch(
                    collection: int = collection,
                    stop: asyncio.Event = stop,
                    statuses: dict[str, int] = statuses,
                ) -> None:
                    queries = ctx.corpus.queries(0, collection)
                    i = 0
                    while not stop.is_set():
                        try:
                            await system.query(
                                tenant, queries[i % len(queries)], "dense", collection=collection
                            )
                            statuses["200"] = statuses.get("200", 0) + 1
                        except OperationError as exc:
                            statuses[exc.kind] = statuses.get(exc.kind, 0) + 1
                        i += 1

                queriers = [asyncio.create_task(query_through_switch()) for _ in range(4)]
                await asyncio.sleep(0.5)
                t = time.perf_counter()
                await migration_svc.activate(migration.id)
                row["activate_seconds"] = round(time.perf_counter() - t, 3)
                await asyncio.sleep(0.5)
                stop.set()
                await asyncio.gather(*queriers)
                row["queries_through_activation"] = statuses
                ctx.report.check(
                    f"n={size}: queries through activation only 200/503",
                    set(statuses) <= {"200", "http_503"},
                    statuses=statuses,
                )
                answer_chunks: set[str] = set()
                for q in ctx.corpus.queries(0, collection)[:20]:
                    answer = await system.query(tenant, q, "hybrid", collection=collection)
                    answer_chunks |= {str(s["chunk_id"]) for s in answer["sources"]}
                facts = await chunk_facts(system, answer_chunks)
                stale = [
                    c
                    for c, f in facts.items()
                    if f["version_status"] != "active" or not f["is_current"]
                ]
                ctx.report.check(
                    f"n={size}: post-activation citations ACTIVE/current only",
                    not stale and len(facts) == len(answer_chunks),
                    cited=len(answer_chunks),
                    stale=len(stale),
                )

                # --- reconciliation ------------------------------------------------------
                recon = svc["reconcile"]
                t = time.perf_counter()
                clean = await recon.reconcile_collection(tenant.id, cid, repair=False)
                scan_s = time.perf_counter() - t
                async with system.engine.connect() as conn:
                    # Real Qdrant point ids (derived from chunk identity and generations).
                    point_ids = [
                        str(
                            generate_qdrant_point_id(
                                tenant_id=r[1],
                                collection_id=r[2],
                                document_id=r[3],
                                collection_generation=r[4],
                                document_generation=r[5],
                                chunk_id=r[0],
                            )
                        )
                        for r in await conn.execute(
                            text(
                                "SELECT c.id, c.tenant_id, c.collection_id, c.document_id, "
                                "c.collection_generation, c.generation FROM chunks c "
                                "JOIN document_versions v ON v.id=c.version_id "
                                "WHERE c.tenant_id=:t AND c.collection_id=:c AND v.status='active' "
                                "AND c.collection_generation=:g ORDER BY c.id"
                            ),
                            {"t": tenant.id, "c": cid, "g": migration.target_generation},
                        )
                    ]
                victims = random.Random(cfg.dataset.seed).sample(
                    point_ids, min(drift_points, len(point_ids))
                )
                from qdrant_client import models as qm

                await svc["client"].delete(
                    collection_name=target_qdrant,
                    points_selector=qm.PointIdsList(points=list[int | str | UUID](victims)),
                    wait=True,
                )
                t = time.perf_counter()
                detected = await recon.reconcile_collection(tenant.id, cid, repair=False)
                detect_s = time.perf_counter() - t
                t = time.perf_counter()
                repaired = await recon.reconcile_collection(tenant.id, cid, repair=True)
                repair_s = time.perf_counter() - t
                after = await recon.reconcile_collection(tenant.id, cid, repair=False)
                row["reconciliation"] = {
                    "clean_scan_seconds": round(scan_s, 3),
                    "points_scanned": clean.qdrant_points_scanned,
                    "scan_points_per_second": round(clean.qdrant_points_scanned / scan_s, 1)
                    if scan_s
                    else None,
                    "clean_scan_discrepancies": len(clean.missing_point_ids)
                    + len(clean.stale_point_ids)
                    + len(clean.orphaned_point_ids),
                    "drift_injected": len(victims),
                    "detected_missing": len(detected.missing_point_ids),
                    "detect_seconds": round(detect_s, 3),
                    "repair_seconds": round(repair_s, 3),
                    "repaired_missing": repaired.repaired_missing,
                    "missing_after_repair": len(after.missing_point_ids),
                }
                ctx.report.check(
                    f"n={size}: drift detected exactly and repaired",
                    len(detected.missing_point_ids) == len(victims)
                    and repaired.repaired_missing == len(victims)
                    and not after.missing_point_ids
                    and row["reconciliation"]["clean_scan_discrepancies"] == 0,
                    **{
                        k: row["reconciliation"][k]
                        for k in (
                            "drift_injected",
                            "detected_missing",
                            "repaired_missing",
                            "missing_after_repair",
                        )
                    },
                )
                results.append(row)
                # Retire the migration's retained source generation before the next size.
                with contextlib.suppress(Exception):
                    await migration_svc.retire(migration.id)
                total_docs = await system.active_versions()
        finally:
            await svc["registry"].close()
            await svc["client"].close()
            # Recorded even when a later size fails, so completed sizes are never lost.
            ctx.report.add("migration / retry / reconciliation by collection size", sizes=results)
