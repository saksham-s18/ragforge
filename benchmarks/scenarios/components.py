"""Per-stage latency attribution and CPU profile of the query path (in-process).

The corpus is seeded through the real pipeline. A second, in-process instance of the
same application (same settings, same scratch resources, stub LLM) is then driven through
``httpx.ASGITransport``; after a warm-up request its cached service objects are wrapped
with timing proxies *in the benchmark process only*, attributing each query's time to:
authentication, scope resolution (pre + post check), query embedding, Qdrant search,
candidate authorization (PG), lexical search (PG), and the remainder (framework,
serialization, fusion, RAG assembly). Finally a cProfile of a query batch shows where
the API spends CPU.

Params: ``queries_per_strategy`` (200), ``profile_queries`` (300), ``profile_strategy``
("hybrid"), ``breakdown_concurrency`` ([1, 8]).
"""

from __future__ import annotations

import asyncio
import contextvars
import cProfile
import io
import os
import pstats
import random
import time
from typing import Any

import httpx

from benchmarks.context import BenchContext
from benchmarks.runner import fixed_workload
from benchmarks.scenarios.common import seed_corpus, start_pipeline
from benchmarks.stats import summarize
from benchmarks.system import BenchSystem, pipeline_env

_SPANS: contextvars.ContextVar[dict[str, float] | None] = contextvars.ContextVar(
    "bench_spans", default=None
)


class TimedProxy:
    """Delegates everything; times awaited coroutine methods into the current span dict."""

    def __init__(self, target: Any, prefix: str, methods: set[str] | None = None) -> None:
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_prefix", prefix)
        object.__setattr__(self, "_methods", methods)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._target, name)
        if not callable(attr) or (self._methods is not None and name not in self._methods):
            return attr
        if not asyncio.iscoroutinefunction(attr):
            return attr

        async def timed(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                return await attr(*args, **kwargs)
            finally:
                spans = _SPANS.get()
                if spans is not None:
                    key = f"{self._prefix}.{name}"
                    spans[key] = spans.get(key, 0.0) + time.perf_counter() - started

        return timed


class TimedRegistry(TimedProxy):
    async def runtime(self, space: Any) -> Any:
        from ragforge.ports.embedding_spaces import EmbeddingSpaceRuntime

        runtime = await self._target.runtime(space)
        provider: Any = TimedProxy(runtime.provider, "embed", {"embed_query", "embed_texts"})
        store: Any = TimedProxy(runtime.store, "qdrant", {"search"})
        return EmbeddingSpaceRuntime(space=runtime.space, provider=provider, store=store)


def _settings(env: dict[str, str]) -> Any:
    from ragforge.core.config import Settings

    values: dict[str, Any] = {
        k[len("RAGFORGE_") :].lower(): v for k, v in env.items() if k.startswith("RAGFORGE_")
    }
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


async def _in_process_client(
    ctx: BenchContext, system: BenchSystem
) -> tuple[httpx.AsyncClient, Any]:
    from benchmarks.bench_app import StubLLMProvider
    from ragforge.api.app import create_app
    from ragforge.api.dependencies import get_fallback_llm_provider, get_primary_llm_provider

    app = create_app(_settings(pipeline_env(ctx.cfg, ctx.infra)))
    stub = StubLLMProvider()
    app.dependency_overrides[get_primary_llm_provider] = lambda: stub
    app.dependency_overrides[get_fallback_llm_provider] = lambda: None
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://bench")
    return client, app


def _instrument(app: Any) -> None:
    retrieval = app.state.retrieval_service
    retrieval._chunk_authority = TimedProxy(
        retrieval._chunk_authority,
        "pg",
        {"resolve_scope", "authorize_candidates", "lexical_search"},
    )
    retrieval._space_registry = TimedRegistry(retrieval._space_registry, "registry")
    credentials = getattr(app.state, "api_credential_service", None)
    if credentials is not None:
        app.state.api_credential_service = TimedProxy(credentials, "auth", {"authenticate"})


_PLAN_MARKERS = {
    "lexical_search": "ts_rank_cd",
    "authorize_candidates": "chunks.id IN",
    "resolve_scope": "serving_epoch",
    "api_key_lookup": "api_credentials",
}


async def explain_statements(
    ctx: BenchContext, system: BenchSystem, issue: Any, strategies: list[str]
) -> dict[str, Any]:
    """Capture the SQL the app issues for real queries and EXPLAIN ANALYZE each kind once.

    The listener is attached to SQLAlchemy's Engine class in this (benchmark) process only
    and removed afterwards; it records statements, it never alters them.
    """
    from sqlalchemy import event
    from sqlalchemy.engine import Engine

    captured: dict[str, tuple[str, Any]] = {}

    def listener(conn: Any, cursor: Any, statement: str, params: Any, *_: Any) -> None:
        for kind, marker in _PLAN_MARKERS.items():
            if (
                kind not in captured
                and marker in statement
                and statement.lstrip().upper().startswith("SELECT")
            ):
                captured[kind] = (statement, params)

    event.listen(Engine, "before_cursor_execute", listener)
    try:
        for strategy in strategies:
            await issue(strategy)
    finally:
        event.remove(Engine, "before_cursor_execute", listener)
    plans: dict[str, Any] = {}
    assert system.engine is not None
    async with system.engine.connect() as conn:
        raw = await conn.get_raw_connection()
        driver = raw.driver_connection
        assert driver is not None
        for kind, (statement, params) in captured.items():
            args = list(params) if isinstance(params, (list, tuple)) else []
            rows = await driver.fetch("EXPLAIN (ANALYZE, BUFFERS, FORMAT TEXT) " + statement, *args)
            plan = "\n".join(r[0] for r in rows)
            (ctx.run_dir / f"plan_{kind}.txt").write_text(
                statement + "\n\n" + plan, encoding="utf-8"
            )
            execution = next((ln for ln in plan.splitlines() if "Execution Time" in ln), "")
            plans[kind] = {"execution": execution.strip(), "artifact": f"plan_{kind}.txt"}
        await conn.rollback()
    return plans


async def run(ctx: BenchContext) -> None:
    cfg = ctx.cfg
    per_strategy = ctx.int_param("queries_per_strategy", 200)
    levels = ctx.ints_param("breakdown_concurrency", [1, 8])
    async with ctx.system() as system:
        await start_pipeline(ctx, system)
        seeded = await seed_corpus(ctx, system)
        ctx.report.add(
            "corpus seeding (setup)",
            kind="setup",
            **{k: v for k, v in seeded.items() if k != "ingest"},
        )
        if not ctx.report.check("corpus fully indexed", seeded["converged"]):
            return
        client, app = await _in_process_client(ctx, system)
        lifespan = app.router.lifespan_context(app)
        await lifespan.__aenter__()  # startup checks + shutdown cleanup, as under uvicorn
        tenant = system.tenants[0]
        queries = ctx.corpus.queries(0, 0)
        rng = random.Random(cfg.dataset.seed)

        async def query(strategy: str, text: str) -> None:
            response = await client.post(
                "/api/v1/query",
                headers={"X-API-Key": tenant.api_key},
                json={
                    "question": text,
                    "top_k": cfg.workload.top_k,
                    "search_strategy": strategy,
                    "collection_name": ctx.corpus.collection_name(0),
                },
            )
            if response.status_code != 200:
                raise RuntimeError(f"query failed: {response.status_code} {response.text[:200]}")

        try:
            # Warm-up builds and caches every service (not measured), then instrument.
            for strategy in cfg.workload.strategies:
                for q in queries[:10]:
                    await query(strategy, q.text)
            _instrument(app)

            breakdown: dict[str, Any] = {}
            for strategy in cfg.workload.strategies:
                for level in levels:
                    spans_per_query: list[dict[str, float]] = []

                    async def op(
                        text: str,
                        strategy: str = strategy,
                        spans_per_query: list[dict[str, float]] = spans_per_query,
                    ) -> None:
                        spans: dict[str, float] = {}
                        token = _SPANS.set(spans)
                        started = time.perf_counter()
                        try:
                            await query(strategy, text)
                        finally:
                            spans["total"] = time.perf_counter() - started
                            _SPANS.reset(token)
                        spans_per_query.append(spans)

                    texts = [rng.choice(queries).text for _ in range(per_strategy)]
                    stats = await fixed_workload(
                        strategy, texts, op, concurrency=level, timeout=cfg.workload.timeout_seconds
                    )
                    keys = sorted({k for s in spans_per_query for k in s})
                    stage = {k: summarize([s.get(k, 0.0) for s in spans_per_query]) for k in keys}
                    mean_total = stage["total"]["mean_ms"]
                    accounted = sum(stage[k]["mean_ms"] for k in keys if k != "total")
                    breakdown[f"{strategy} c={level}"] = {
                        "queries": len(spans_per_query),
                        "throughput_per_second": stats.to_dict()["throughput_per_second"],
                        "errors": dict(stats.errors),
                        "stages_ms": {
                            k: {m: v[m] for m in ("mean_ms", "p50_ms", "p95_ms")}
                            for k, v in stage.items()
                        },
                        "unattributed_mean_ms": round(mean_total - accounted, 3),
                        "unattributed_share": round((mean_total - accounted) / mean_total, 3)
                        if mean_total
                        else None,
                    }
            ctx.report.add(
                "query stage breakdown (in-process ASGI, stub LLM)",
                note="Stage spans are summed per query; hybrid dense+lexical run concurrently, "
                "so their sum can exceed wall time. 'unattributed' = framework, auth "
                "dependency plumbing, serialization, fusion, RAG assembly.",
                breakdown=breakdown,
            )

            sample = queries[0].text

            async def issue(strategy: str) -> None:
                await query(strategy, sample)

            ctx.report.add(
                "PostgreSQL plans of the query path (EXPLAIN ANALYZE, app-issued SQL)",
                chunks_in_corpus=seeded["chunks"],
                plans=await explain_statements(ctx, system, issue, ["dense", "sparse"]),
            )

            # CPU profile (deterministic profiler: absolute numbers inflate, ranking holds).
            strategy = ctx.str_param("profile_strategy", "hybrid")
            count = ctx.int_param("profile_queries", 300)
            profiler = cProfile.Profile()
            texts = [rng.choice(queries).text for _ in range(count)]
            started = time.perf_counter()
            profiler.enable()
            for text in texts:
                await query(strategy, text)
            profiler.disable()
            wall = time.perf_counter() - started
            profile_path = ctx.run_dir / f"profile_{strategy}.pstats"
            profiler.dump_stats(profile_path)
            buffer = io.StringIO()
            stats_obj = pstats.Stats(profiler, stream=buffer)
            stats_obj.sort_stats("tottime").print_stats(30)
            stats_obj.sort_stats("cumulative").print_stats(40)
            (ctx.run_dir / f"profile_{strategy}.txt").write_text(
                buffer.getvalue(), encoding="utf-8"
            )
            cpu = time.process_time()
            ctx.report.add(
                f"cProfile of {count} sequential {strategy} queries",
                wall_seconds_with_profiler=round(wall, 2),
                per_query_ms_with_profiler=round(1000 * wall / count, 2),
                artifact=str(profile_path.name),
                process_cpu_seconds_total=round(cpu, 2),
                pid=os.getpid(),
            )
        finally:
            await client.aclose()
            await lifespan.__aexit__(None, None, None)
