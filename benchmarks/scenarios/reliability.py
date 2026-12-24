"""Reliability under controlled faults, plus sustained mixed load.

Faults are injected only into processes and resources owned by this run; the shared
PostgreSQL/Qdrant/Kafka containers are never stopped or paused.

Experiments (each on its own document batch, while indexing is in progress):

* ``indexer_crash``    - hard-kill the indexing worker mid-backlog, restart it;
* ``publisher_crash``  - hard-kill the outbox publisher mid-publish, restart it;
* ``duplicate_replay`` - a second indexer in a *fresh* consumer group re-delivers every
                         event ever published (at-least-once worst case);
* ``qdrant_outage``    - indexers reach Qdrant through a bench-owned TCP proxy that drops
                         all connections and refuses new ones for ``outage_seconds``;
* ``postgres_outage``  - the same for the indexers' PostgreSQL connections;
* ``kafka_outage_short`` / ``kafka_outage_prolonged`` - the outbox publisher's Kafka client
                         fails (aiokafka ``KafkaConnectionError``, injected in a bench-owned
                         publisher process only) for ``kafka_outage_short_seconds`` (5) /
                         ``kafka_outage_seconds`` (60) while a batch is ingested; the
                         publisher is hard-killed and restarted mid-outage. Verifies ingest
                         stays available, no attempt is spent, nothing is dead-lettered,
                         and measures recovery after the broker "returns";
* ``dead_letter_replay`` - a converged batch is dead-lettered (as after a consumer-side
                         failure), then bulk-replayed in bounded batches while another
                         tenant's freshness is probed; verifies idempotent re-indexing and
                         that the replay cannot flood the pipeline (admission backlog);
* ``sustained``        - mixed ingest (open loop) + query load for ``sustained_seconds``,
                         latency per window and process memory over time.

After every experiment the authoritative state is verified: every accepted document has
exactly one current ACTIVE version, Qdrant holds exactly the points of servable chunks
(no lost, no orphaned vectors), no outbox/job work is stuck and the DLQ is accounted for.
Kafka itself is not interrupted (its advertised listener cannot be proxied safely and
the shared broker must not be stopped) - see the report notes.

Params: ``experiments`` (all), ``batch_documents`` (300), ``outage_seconds`` (15),
``sustained_seconds`` (300), ``sustained_ingest_rate`` (5.0), ``sustained_query_concurrency`` (4).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from sqlalchemy import text

from benchmarks.context import BenchContext
from benchmarks.faults import FaultProxy
from benchmarks.processes import ManagedProcess
from benchmarks.runner import OperationError, closed_loop
from benchmarks.scenarios.common import ingest_documents
from benchmarks.scenarios.multitenant import _freshness_probes
from benchmarks.stats import OperationStats
from benchmarks.system import BenchSystem

ALL = (
    "indexer_crash",
    "publisher_crash",
    "duplicate_replay",
    "qdrant_outage",
    "postgres_outage",
    "kafka_outage_short",
    "kafka_outage_prolonged",
    "dead_letter_replay",
    "sustained",
)


async def verify_state(ctx: BenchContext, system: BenchSystem) -> dict[str, Any]:
    """Authoritative invariants after recovery."""
    from qdrant_client import AsyncQdrantClient

    assert system.engine is not None
    async with system.engine.connect() as conn:
        docs_bad = await conn.scalar(
            text(
                """SELECT count(*) FROM documents d
               LEFT JOIN document_versions v ON v.id = d.current_version_id
               WHERE d.deleted_at IS NULL AND (v.id IS NULL OR v.status <> 'active')"""
            )
        )
        multi_active = await conn.scalar(
            text(
                """SELECT count(*) FROM (
                     SELECT document_id, collection_generation FROM document_versions
                     WHERE status='active' GROUP BY 1,2 HAVING count(*) > 1) x"""
            )
        )
        servable_chunks = await conn.scalar(
            text(
                """SELECT count(*) FROM chunks c
                   JOIN documents d ON d.current_version_id = c.version_id
                   WHERE d.deleted_at IS NULL"""
            )
        )
        docs = await conn.scalar(text("SELECT count(*) FROM documents WHERE deleted_at IS NULL"))
        outbox = {
            r[0]: r[1]
            for r in await conn.execute(
                text("SELECT status, count(*) FROM outbox_events GROUP BY 1")
            )
        }
        jobs = {
            r[0]: r[1]
            for r in await conn.execute(
                text("SELECT status, count(*) FROM indexing_jobs GROUP BY 1")
            )
        }
    client = AsyncQdrantClient(url=ctx.cfg.target.qdrant_url, check_compatibility=False)
    try:
        points = (await client.count(ctx.infra.qdrant_collection, exact=True)).count
    finally:
        await client.close()
    state = {
        "documents": docs,
        "documents_without_active_current_version": docs_bad,
        "documents_with_multiple_active_versions": multi_active,
        "servable_chunks": servable_chunks,
        "qdrant_points": points,
        "outbox": outbox,
        "jobs": jobs,
    }
    state["ok"] = (
        docs_bad == 0
        and multi_active == 0
        and points == servable_chunks
        and not outbox.get("pending")
        and not outbox.get("processing")
        and not jobs.get("pending")
        and not jobs.get("running")
    )
    return state


async def _wait_progress(system: BenchSystem, target_active: int, timeout: float = 600) -> None:
    started = time.perf_counter()
    while await system.active_versions() < target_active:
        if time.perf_counter() - started > timeout:
            raise TimeoutError("progress target not reached")
        await asyncio.sleep(0.1)


def _fault_outbox(system: BenchSystem, label: str, env: dict[str, str]) -> ManagedProcess:
    """Outbox publisher whose Kafka client fails while ``env``'s flag file exists."""
    assert system.group is not None
    proc = system.group.spawn(
        label, ["-m", "benchmarks.fault_outbox", "worker", "outbox", "--worker-id", label], env
    )
    system.monitor.add_pid(label, proc.pid)
    return proc


async def _outbox_sample(system: BenchSystem, started: float) -> dict[str, Any]:
    assert system.engine is not None
    async with system.engine.connect() as conn:
        row = (
            await conn.execute(
                text(
                    """SELECT count(*) FILTER (WHERE status IN ('pending', 'processing')),
                              count(*) FILTER (WHERE status = 'dead_letter'),
                              coalesce(max(attempts) FILTER (WHERE status = 'pending'), 0)
                       FROM outbox_events"""
                )
            )
        ).one()
    return {
        "t": round(time.perf_counter() - started, 1),
        "unpublished": int(row[0]),
        "dead_letter": int(row[1]),
        "max_attempts_unpublished": int(row[2]),
    }


async def _pg_connections(system: BenchSystem) -> dict[str, int]:
    """Connections to this run's scratch database, by state (leak check under load)."""
    assert system.engine is not None
    async with system.engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT coalesce(state, 'unknown'), count(*) FROM pg_stat_activity "
                    "WHERE datname = current_database() GROUP BY 1"
                )
            )
        ).all()
    by_state = {str(state): int(n) for state, n in rows}
    return {"total": sum(by_state.values()), **by_state}


def summarize_seconds(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    if not ordered:
        return {}
    return {
        "count": len(ordered),
        "p50": round(ordered[len(ordered) // 2], 2),
        "max": round(ordered[-1], 2),
        "mean": round(sum(ordered) / len(ordered), 2),
    }


def _proxied_url(url: str, port: int) -> str:
    parts = urlsplit(url)
    netloc = parts.netloc.rsplit("@", 1)
    host = f"127.0.0.1:{port}"
    return urlunsplit(parts._replace(netloc=f"{netloc[0]}@{host}" if len(netloc) == 2 else host))


async def run(ctx: BenchContext) -> None:
    cfg = ctx.cfg
    experiments = ctx.strs_param("experiments", list(ALL))
    batch = ctx.int_param("batch_documents", 300)
    outage = ctx.float_param("outage_seconds", 15)
    async with ctx.system() as system:
        await system.provision_tenants()
        await asyncio.to_thread(system.start_api)
        tenant = system.tenants[0]
        outbox = system.start_outbox(1)
        indexers = system.start_indexers(1)
        collection = 0
        expected = 0
        results: dict[str, Any] = {}
        # Ingest requests that were not acknowledged (any non-202). They are excluded from
        # `expected`, so they can never count as data loss, but they must not pass silently.
        ingest_failures: dict[str, int] = {}

        async def new_batch(n: int = batch) -> int:
            nonlocal collection
            pairs = [(tenant, ctx.corpus.document(0, collection, i)) for i in range(n)]
            collection += 1
            stats, _ = await ingest_documents(
                system, pairs, concurrency=16, timeout=cfg.workload.timeout_seconds
            )
            for kind, count in stats["errors"].items():
                ingest_failures[kind] = ingest_failures.get(kind, 0) + int(count)
            if stats["timeouts"]:
                ingest_failures["timeout"] = ingest_failures.get("timeout", 0) + stats["timeouts"]
            return int(stats["succeeded"])

        previous = {"dead": 0, "stuck": 0}

        async def finish(name: str, extra: dict[str, Any]) -> None:
            converged = await system.wait_converged(expected, timeout=1800)
            state = await verify_state(ctx, system)
            dead = state["outbox"].get("dead_letter", 0)
            stuck = state["documents_without_active_current_version"]
            # Attributable to this experiment alone (checks below stay cumulative).
            delta = {
                "new_dead_letters": dead - previous["dead"],
                "new_stuck_documents": stuck - previous["stuck"],
            }
            previous.update(dead=dead, stuck=stuck)
            results[name] = {
                **extra,
                **delta,
                "recovery_seconds": round(converged["seconds"], 2),
                "converged": converged["converged"],
                "state": state,
            }
            ctx.report.check(
                f"{name}: converged, invariants hold",
                converged["converged"] and state["ok"],
                **{k: v for k, v in state.items() if k != "ok"},
            )
            ctx.report.check(
                f"{name}: no acknowledged document lost / dead-lettered",
                dead == 0,
                dead_letter=dead,
            )

        def restart_indexers(count: int, env: dict[str, str] | None = None) -> list[ManagedProcess]:
            assert system.group is not None
            procs = []
            for i in range(count):
                label = f"indexer_r{len(system.group.processes)}_{i}"
                proc = system.group.worker("indexing", label, env)
                system.monitor.add_pid(label, proc.pid)
                procs.append(proc)
            return procs

        # Warm-up (discarded).
        expected += await new_batch(10)
        await system.wait_converged(expected, timeout=300)
        system.monitor.start()
        try:
            if "indexer_crash" in experiments:
                base = expected
                expected += await new_batch()
                await _wait_progress(system, base + batch // 3)
                for proc in indexers:
                    proc.kill()
                    system.stop(proc)
                killed_at = await system.active_versions()
                await asyncio.sleep(3)
                indexers = restart_indexers(1)
                await finish(
                    "indexer_crash", {"killed_after_active": killed_at - base, "batch": batch}
                )

            if "publisher_crash" in experiments:
                for proc in outbox:
                    system.stop(proc)
                expected += await new_batch()  # backlog sits in the outbox
                outbox = system.start_outbox(1, start_index=10)
                started = time.perf_counter()
                while (await system.counts())["outbox_events"].get(
                    "completed", 0
                ) < expected - batch // 2:
                    if time.perf_counter() - started > 300:
                        break
                    await asyncio.sleep(0.02)
                for proc in outbox:
                    proc.kill()
                    system.stop(proc)
                await asyncio.sleep(3)
                outbox = system.start_outbox(1, start_index=20)
                await finish(
                    "publisher_crash",
                    {
                        "batch": batch,
                        "note": "killed mid-publish; leases expire, rows re-published",
                    },
                )

            if "duplicate_replay" in experiments:
                before = await verify_state(ctx, system)
                replayer = restart_indexers(
                    1, {"RAGFORGE_KAFKA_CONSUMER_GROUP": f"{ctx.infra.consumer_group}-replay"}
                )
                started = time.perf_counter()
                total_events = sum(before["outbox"].values())
                # Wait for the replaying group to consume everything (from its own metrics).
                await asyncio.sleep(3)
                consumed = 0
                while time.perf_counter() - started < 1200:
                    snap = system.worker_metrics().get(replayer[0].label, {})
                    consumed = int(snap.get("consumed_events_total", 0))
                    if consumed >= total_events:
                        break
                    await asyncio.sleep(1)
                replay_s = time.perf_counter() - started
                for proc in replayer:
                    system.stop(proc)
                after = await verify_state(ctx, system)
                await finish(
                    "duplicate_replay",
                    {
                        "events_redelivered": consumed,
                        "events_published": total_events,
                        "replay_seconds": round(replay_s, 2),
                        "state_unchanged": {
                            k: before[k] == after[k]
                            for k in ("documents", "servable_chunks", "qdrant_points")
                        },
                    },
                )
                ctx.report.check(
                    "duplicate_replay: every event redelivered, state unchanged",
                    consumed >= total_events
                    and all(results["duplicate_replay"]["state_unchanged"].values()),
                    consumed=consumed,
                    published=total_events,
                )

            for name, target_url, env_key in (
                ("qdrant_outage", cfg.target.qdrant_url, "RAGFORGE_QDRANT_URL"),
                ("postgres_outage", ctx.infra.database_url, "RAGFORGE_DATABASE_URL"),
            ):
                if name not in experiments:
                    continue
                parts = urlsplit(target_url)
                proxy = FaultProxy(parts.hostname or "localhost", parts.port or 0)
                port = proxy.start()
                try:
                    for proc in indexers:
                        system.stop(proc)
                    indexers = restart_indexers(1, {env_key: _proxied_url(target_url, port)})
                    base = expected
                    expected += await new_batch()
                    await _wait_progress(system, base + batch // 4)
                    proxy.down()
                    down_at = await system.active_versions()
                    await asyncio.sleep(outage)
                    during = await system.active_versions()
                    proxy.up()
                    restored = time.perf_counter()
                    await finish(
                        name,
                        {
                            "outage_seconds": outage,
                            "active_progress_during_outage": during - down_at,
                            "proxy_connections": proxy.connections_total,
                            "proxy_refused": proxy.refused_total,
                            "seconds_from_restore_to_converged_measured_below": True,
                        },
                    )
                    results[name]["restore_to_converged_seconds"] = round(
                        time.perf_counter() - restored, 2
                    )
                    for proc in indexers:
                        system.stop(proc)
                    indexers = restart_indexers(1)
                finally:
                    proxy.stop()
                logs = "\n".join(
                    p.read_text(errors="replace")
                    for p in (ctx.run_dir / "logs").glob("indexer_r*.log")
                )
                results[name]["worker_retry_log_lines"] = {
                    "per_event_transient": logs.count("Worker transient error"),
                    "dependency_unavailable": logs.count("Dependency unavailable"),
                    "loop_backoff": logs.count("Indexing worker iteration failed"),
                }

            for name, seconds in (
                ("kafka_outage_short", ctx.float_param("kafka_outage_short_seconds", 5)),
                ("kafka_outage_prolonged", ctx.float_param("kafka_outage_seconds", 60)),
            ):
                if name not in experiments:
                    continue
                flag = ctx.run_dir / f"{name}.flag"
                fault_env = {"BENCH_KAFKA_FAULT_FLAG": str(flag)}
                for proc in outbox:
                    system.stop(proc)
                if flag.exists():
                    flag.unlink()
                # The publisher starts healthy and is publishing when the broker "fails",
                # so in-flight batches hit the release path; the restart below then
                # exercises a producer that cannot start at all.
                outbox = [_fault_outbox(system, f"outbox_{name}_a", fault_env)]
                base = expected
                batch_task = asyncio.create_task(new_batch())
                # Fail the broker only once this publisher is publishing (startup takes
                # several seconds), so the outage hits claimed, in-flight batches.
                pub_log = ctx.run_dir / "logs" / f"outbox_{name}_a.log"
                deadline = time.perf_counter() + 60
                while time.perf_counter() < deadline and "Published outbox event" not in (
                    pub_log.read_text(errors="replace") if pub_log.exists() else ""
                ):
                    await asyncio.sleep(0.25)
                flag.write_text("down", encoding="utf-8")
                started = time.perf_counter()
                samples: list[dict[str, Any]] = []
                restarted = False
                while time.perf_counter() - started < seconds:
                    samples.append(await _outbox_sample(system, started))
                    # Long outages also crash + restart the publisher while still down.
                    if (
                        not restarted
                        and seconds >= 20
                        and time.perf_counter() - started >= seconds / 2
                    ):
                        # Publisher crash + restart while the broker is still down.
                        for proc in outbox:
                            proc.kill()
                            system.stop(proc)
                        outbox = [_fault_outbox(system, f"outbox_{name}_b", fault_env)]
                        restarted = True
                    await asyncio.sleep(1.0)
                at_restore = await _outbox_sample(system, started)
                active_during = await system.active_versions()
                outage_s = time.perf_counter() - started
                flag.unlink()
                restored = time.perf_counter()
                accepted = await batch_task  # ingest never depended on the broker
                expected += accepted
                await finish(
                    name,
                    {
                        "outage_seconds": round(outage_s, 1),
                        "batch_accepted": accepted,
                        "publisher_restarted_during_outage": restarted,
                        "outbox_at_restore": at_restore,
                        "active_progress_during_outage": active_during - base,
                        "max_attempts_seen_during_outage": max(
                            (s["max_attempts_unpublished"] for s in samples), default=0
                        ),
                    },
                )
                results[name]["restore_to_converged_seconds"] = round(
                    time.perf_counter() - restored, 2
                )
                logs = "\n".join(
                    p.read_text(errors="replace")
                    for p in (ctx.run_dir / "logs").glob(f"outbox_{name}_*.log")
                )
                results[name]["publisher_log_lines"] = {
                    "transport_unavailable_released": logs.count("Event transport unavailable"),
                    "cycle_failed_backoff": logs.count("Outbox publish cycle failed"),
                    "scheduled_retry_spending_attempts": logs.count("Scheduled retry"),
                    "dead_lettered": logs.count("to dead_letter"),
                }
                ctx.report.check(
                    f"{name}: no publish attempt spent and nothing dead-lettered by the outage",
                    results[name]["max_attempts_seen_during_outage"] == 0
                    and results[name]["publisher_log_lines"]["dead_lettered"] == 0
                    and results[name]["new_dead_letters"] == 0,
                    max_attempts=results[name]["max_attempts_seen_during_outage"],
                )
                for proc in outbox:
                    system.stop(proc)
                assert system.group is not None
                outbox = system.start_outbox(1, start_index=len(system.group.processes))

            if "dead_letter_replay" in experiments:
                victim = system.tenants[1] if len(system.tenants) > 1 else tenant
                replay_collection = collection
                expected += await new_batch()
                await system.wait_converged(expected, timeout=1800)
                engine = system.engine
                assert engine is not None
                async with engine.begin() as conn:
                    dead = (
                        await conn.execute(
                            text(
                                "UPDATE outbox_events SET status='dead_letter', "
                                "last_error='bench-injected consumer failure' "
                                "WHERE status='completed' AND collection_id = :c"
                            ),
                            {"c": system.collection_id(tenant, replay_collection)},
                        )
                    ).rowcount
                quiet = await _freshness_probes(ctx, system, victim, 3, 200_000)
                from ragforge.adapters.postgres import PostgresUnitOfWork, create_session_factory
                from ragforge.services.distributed_ingestion import DistributedIngestionService

                factory = create_session_factory(engine)
                service = DistributedIngestionService(lambda: PostgresUnitOfWork(factory))
                started = time.perf_counter()
                replay_task = asyncio.create_task(service.replay_dead_letters(batch_size=50))
                busy = await _freshness_probes(ctx, system, victim, 5, 300_000)
                replayed = await replay_task
                replay_s = time.perf_counter() - started
                expected += 8  # the freshness probes
                metrics = system.worker_metrics()
                backlogs = [
                    m.get("indexing_backlog")
                    for label, m in metrics.items()
                    if label.startswith("outbox")
                ]
                await finish(
                    "dead_letter_replay",
                    {
                        "dead_lettered": dead,
                        "replay": replayed,
                        "replay_plus_victim_probes_seconds": round(replay_s, 2),
                        "victim_freshness_quiet_s": summarize_seconds(quiet),
                        "victim_freshness_during_replay_s": summarize_seconds(busy),
                        "last_logged_indexing_backlog": backlogs,
                    },
                )
                ctx.report.check(
                    "dead_letter_replay: every dead letter replayed exactly once",
                    replayed["replayed"] == dead,
                    dead=dead,
                    replayed=replayed["replayed"],
                )

            if "sustained" in experiments:
                seconds = ctx.float_param("sustained_seconds", 300)
                rate = ctx.float_param("sustained_ingest_rate", 5.0)
                qconc = ctx.int_param("sustained_query_concurrency", 4)
                window = 30.0
                sustained_collection = collection
                collection += 1
                queries = ctx.corpus.queries(0, 0)
                windows: list[dict[str, Any]] = []
                started = time.perf_counter()
                stop_at = started + seconds
                ingested = 0
                ingest_stats = OperationStats("sustained_ingest")

                async def ingest_loop() -> None:
                    nonlocal ingested
                    i = 0
                    while time.perf_counter() < stop_at:
                        t = time.perf_counter()
                        try:
                            await system.ingest(
                                tenant, ctx.corpus.document(0, sustained_collection, i)
                            )
                            ingest_stats.ok(time.perf_counter() - t)
                            ingested += 1
                        except OperationError as exc:
                            ingest_stats.error(exc.kind)
                        i += 1
                        await asyncio.sleep(max(0.0, 1.0 / rate - (time.perf_counter() - t)))

                async def windows_loop() -> None:
                    w = 0
                    while time.perf_counter() + window <= stop_at + 0.1:

                        async def op(seq: int) -> None:
                            await system.query(tenant, queries[seq % len(queries)], "hybrid")

                        stats = await closed_loop(
                            f"window{w}",
                            op,
                            concurrency=qconc,
                            warmup_seconds=0,
                            measure_seconds=window,
                            timeout=cfg.workload.timeout_seconds,
                        )
                        counts = await system.counts()
                        connections = await _pg_connections(system)
                        snap = system.monitor.summary()["processes"]
                        windows.append(
                            {
                                "window": w,
                                "t_end": round(time.perf_counter() - started, 1),
                                "query": {
                                    k: stats.to_dict()[k]
                                    for k in (
                                        "succeeded",
                                        "errors",
                                        "timeouts",
                                        "throughput_per_second",
                                        "latency",
                                    )
                                },
                                "outbox_pending": counts["outbox_events"].get("pending", 0),
                                "staged_versions": counts["document_versions"].get("staged", 0),
                                "rss_mib": {k: v["rss_last_mib"] for k, v in snap.items()},
                                "pg_connections": connections,
                            }
                        )
                        w += 1

                await asyncio.gather(ingest_loop(), windows_loop())
                expected += ingested
                first, last = windows[0], windows[-1]
                await finish(
                    "sustained",
                    {
                        "seconds": seconds,
                        "ingest_rate_target": rate,
                        "ingested": ingested,
                        "ingest": ingest_stats.to_dict() | {"wall_seconds": seconds},
                        "windows": windows,
                        "query_p95_first_vs_last_window_ms": [
                            first["query"]["latency"].get("p95_ms"),
                            last["query"]["latency"].get("p95_ms"),
                        ],
                        "rss_first_vs_last_window_mib": [first["rss_mib"], last["rss_mib"]],
                        "max_staged_backlog": max(w_["staged_versions"] for w_ in windows),
                        "pg_connections_first_vs_last_window": [
                            first["pg_connections"],
                            last["pg_connections"],
                        ],
                        "pg_connections_max": max(w_["pg_connections"]["total"] for w_ in windows),
                    },
                )
                ctx.report.check(
                    "sustained: no query errors in any window",
                    all(
                        not w_["query"]["errors"] and not w_["query"]["timeouts"] for w_ in windows
                    ),
                )
        finally:
            resources = system.monitor.stop()
        ctx.report.check(
            "every ingest request was acknowledged (no 5xx, no timeout)",
            not ingest_failures,
            detail=str(ingest_failures) if ingest_failures else "",
        )
        results["ingest_request_failures"] = ingest_failures
        ctx.report.add("reliability experiments", experiments=results, resources=resources)
        ctx.report.notes.append(
            "Kafka outages are injected into the outbox publisher's Kafka client only (bench-owned "
            "process, aiokafka KafkaConnectionError): the shared broker must not be stopped and "
            "its advertised listener bypasses a TCP proxy. Indexing workers keep a working broker "
            "connection; consumer-side broker loss is covered by the M1.6/M1.7 worker tests."
        )
