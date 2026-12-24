"""Full-stack harness: real API server(s) + outbox publishers + indexing workers.

Topology:  client --HTTP--> uvicorn(bench_app) --PG txn--> outbox --> [outbox publisher]
           --Kafka--> [indexing worker(s)] --> Qdrant + PG activation.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from benchmarks.config import BenchConfig
from benchmarks.dataset import SyntheticCorpus, SyntheticDocument, SyntheticQuery
from benchmarks.infra import BenchInfra
from benchmarks.processes import ManagedProcess, ProcessGroup, free_port, wait_http_ready
from benchmarks.resources import ResourceMonitor
from benchmarks.runner import OperationError
from ragforge.adapters.postgres import (
    PostgresUnitOfWork,
    create_postgres_engine,
    create_session_factory,
    ensure_tenant,
)
from ragforge.domain.enums import ApiScope
from ragforge.services.api_credentials import ApiCredentialService
from ragforge.services.distributed_ingestion import derive_collection_uuid, derive_tenant_uuid

CONTAINERS = ["ragforge-postgres", "ragforge-qdrant", "ragforge-kafka"]


@dataclass(frozen=True)
class BenchTenant:
    index: int
    slug: str
    id: UUID
    api_key: str


def pipeline_env(cfg: BenchConfig, infra: BenchInfra) -> dict[str, str]:
    p = cfg.pipeline
    env = {
        **infra.app_env(),
        "RAGFORGE_ENV": "development",
        "RAGFORGE_API_AUTH_REQUIRED": "true",
        "RAGFORGE_ALLOW_STATIC_API_KEYS": "false",
        # Production default level: workers then emit their periodic metrics snapshots.
        "RAGFORGE_LOG_LEVEL": str(cfg.params.get("log_level", "INFO")),
        "RAGFORGE_EMBEDDING_PROVIDER": p.embedding_provider,
        "RAGFORGE_EMBEDDING_MODEL": p.embedding_model,
        "RAGFORGE_DATABASE_POOL_SIZE": str(p.db_pool_size),
        "RAGFORGE_WORKER_BATCH_SIZE": str(p.worker_batch_size),
        "RAGFORGE_OUTBOX_BATCH_SIZE": str(p.outbox_batch_size),
        "RAGFORGE_OUTBOX_POLL_INTERVAL_SECONDS": "0.2",
        "RAGFORGE_WORKER_POLL_TIMEOUT_MS": "200",
        "RAGFORGE_HYBRID_ENABLED": "true",
        "RAGFORGE_WORKER_METRICS_LOG_INTERVAL_SECONDS": "2",
        # Measure the system, not its admission limits.
        "RAGFORGE_RATE_LIMIT_QUERY_PER_MINUTE": "0",
        "RAGFORGE_RATE_LIMIT_INGEST_PER_MINUTE": "0",
        "RAGFORGE_RATE_LIMIT_OTHER_PER_MINUTE": "0",
        "RAGFORGE_MAX_CONCURRENT_QUERIES_PER_TENANT": "0",
        "RAGFORGE_TENANT_MAX_DOCUMENTS": "0",
        "RAGFORGE_TENANT_MAX_COLLECTIONS": "0",
        "RAGFORGE_TENANT_MAX_PENDING_EVENTS": "0",
    }
    if p.embedding_threads:
        env["RAGFORGE_EMBEDDING_THREADS"] = str(p.embedding_threads)
    if p.embedding_provider == "deterministic":
        env["RAGFORGE_QDRANT_VECTOR_DIMENSION"] = str(p.embedding_dimension)
    else:
        env["RAGFORGE_QDRANT_VECTOR_DIMENSION"] = "384"
        cache = cfg.params.get("embedding_cache_dir")
        if cache:
            env["RAGFORGE_EMBEDDING_CACHE_DIR"] = str(cache)
    for key, value in dict(cfg.params.get("extra_env", {})).items():
        if not key.startswith("RAGFORGE_"):
            raise ValueError(f"extra_env may only set RAGFORGE_* settings, got {key}")
        env[key] = str(value)
    return env


@dataclass
class BenchSystem:
    cfg: BenchConfig
    infra: BenchInfra
    run_dir: Path
    corpus: SyntheticCorpus
    env: dict[str, str] = field(default_factory=dict)
    tenants: list[BenchTenant] = field(default_factory=list)
    api_urls: list[str] = field(default_factory=list)
    group: ProcessGroup | None = None
    monitor: ResourceMonitor = field(default_factory=ResourceMonitor)
    engine: AsyncEngine | None = None
    http: httpx.AsyncClient | None = None
    _rr: int = 0

    async def __aenter__(self) -> BenchSystem:
        self.env = pipeline_env(self.cfg, self.infra)
        self.group = ProcessGroup(self.run_dir, self.env)
        self.engine = create_postgres_engine(database_url=self.infra.database_url, pool_size=5)
        limits = httpx.Limits(max_connections=1024, max_keepalive_connections=1024)
        self.http = httpx.AsyncClient(limits=limits, timeout=None)
        self.monitor.containers = list(CONTAINERS)
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self.http is not None:
            await self.http.aclose()
        if self.group is not None:
            self.group.stop_all()
        if self.engine is not None:
            await self.engine.dispose()

    # ----- provisioning --------------------------------------------------------------
    async def provision_tenants(self) -> list[BenchTenant]:
        assert self.engine is not None
        factory = create_session_factory(self.engine)

        def uow() -> PostgresUnitOfWork:
            return PostgresUnitOfWork(factory)

        service = ApiCredentialService(uow)
        for index in range(self.cfg.dataset.tenants):
            slug = self.corpus.tenant_slug(index)
            tenant_id = derive_tenant_uuid(slug)
            async with uow() as unit:
                await ensure_tenant(unit.session, tenant_id=tenant_id, slug=slug, name=slug)
                await unit.commit()
            issued = await service.create(
                tenant_id=tenant_id,
                name=f"bench-{index}",
                scopes=[s.value for s in ApiScope],
                actor="ragforge-bench",
            )
            self.tenants.append(
                BenchTenant(index, slug, tenant_id, issued.api_key.get_secret_value())
            )
        return self.tenants

    def collection_id(self, tenant: BenchTenant, collection: int) -> UUID:
        return derive_collection_uuid(tenant.id, self.corpus.collection_name(collection))

    # ----- processes -----------------------------------------------------------------
    def start_api(self, count: int | None = None) -> list[str]:
        assert self.group is not None
        for i in range(count or self.cfg.pipeline.api_processes):
            port = free_port()
            proc = self.group.api(f"api{i}", port)
            url = f"http://127.0.0.1:{port}"
            wait_http_ready(f"{url}/health", timeout=90, proc=proc)
            self.monitor.add_pid(proc.label, proc.pid)
            self.api_urls.append(url)
        return self.api_urls

    def start_outbox(self, count: int | None = None, start_index: int = 0) -> list[ManagedProcess]:
        assert self.group is not None
        procs = []
        for i in range(start_index, start_index + (count or self.cfg.pipeline.outbox_publishers)):
            proc = self.group.worker("outbox", f"outbox{i}")
            self.monitor.add_pid(proc.label, proc.pid)
            procs.append(proc)
        return procs

    def start_indexers(
        self, count: int | None = None, start_index: int = 0
    ) -> list[ManagedProcess]:
        assert self.group is not None
        procs = []
        for i in range(start_index, start_index + (count or self.cfg.pipeline.indexing_workers)):
            proc = self.group.worker("indexing", f"indexer{i}")
            self.monitor.add_pid(proc.label, proc.pid)
            procs.append(proc)
        return procs

    def stop(self, proc: ManagedProcess) -> None:
        assert self.group is not None
        proc.terminate()
        if proc in self.group.processes:
            self.group.processes.remove(proc)
        self.monitor.pids.pop(proc.label, None)

    # ----- HTTP operations -----------------------------------------------------------
    def _url(self) -> str:
        self._rr += 1
        return self.api_urls[self._rr % len(self.api_urls)]

    async def ingest(
        self, tenant: BenchTenant, doc: SyntheticDocument, *, force: bool = False
    ) -> dict[str, Any]:
        assert self.http is not None
        response = await self.http.post(
            f"{self._url()}/api/v1/ingest",
            headers={"X-API-Key": tenant.api_key},
            json={
                "tenant_slug": tenant.slug,
                "collection_name": self.corpus.collection_name(doc.collection_index),
                "source_path": doc.source_path,
                "content": doc.content,
                "title": doc.title,
                "force": force,
                "auto_provision": True,
            },
        )
        if response.status_code != 202:
            raise OperationError(f"http_{response.status_code}", response.text[:200])
        return dict(response.json())

    async def query(
        self,
        tenant: BenchTenant,
        query: SyntheticQuery | str,
        strategy: str,
        *,
        collection: int = 0,
    ) -> dict[str, Any]:
        assert self.http is not None
        text_ = query.text if isinstance(query, SyntheticQuery) else query
        response = await self.http.post(
            f"{self._url()}/api/v1/query",
            headers={"X-API-Key": tenant.api_key},
            json={
                "question": text_,
                "top_k": self.cfg.workload.top_k,
                "search_strategy": strategy,
                "collection_name": self.corpus.collection_name(collection),
            },
        )
        if response.status_code != 200:
            raise OperationError(f"http_{response.status_code}", response.text[:200])
        return dict(response.json())

    # ----- worker self-reported metrics (periodic ``pipeline_metrics`` log lines) -------
    def worker_metrics(self) -> dict[str, dict[str, Any]]:
        """Last metrics snapshot each worker logged (cumulative since it started)."""
        out: dict[str, dict[str, Any]] = {}
        for log in sorted((self.run_dir / "logs").glob("*.log")):
            last = None
            for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
                if "pipeline_metrics role=" not in line:
                    continue
                try:  # structured (JSON) log line: the snapshot is inside "message"
                    message = str(json.loads(line).get("message", ""))
                except (json.JSONDecodeError, AttributeError):
                    message = line
                if " snapshot=" in message:
                    last = message.split(" snapshot=", 1)[1]
            if last:
                try:
                    out[log.stem] = json.loads(last)
                except json.JSONDecodeError:
                    continue
        return out

    @staticmethod
    def stage_breakdown(
        snapshots: dict[str, dict[str, Any]], baseline: dict[str, dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        """Per-event indexing stage averages from indexer snapshots (measured in-process).

        ``baseline`` (an earlier ``worker_metrics()``) is subtracted, so a cell is
        attributed only the work done since it.
        """
        totals = {"events": 0, "processing": 0.0, "embedding": 0.0, "qdrant": 0.0}
        keys = (
            ("processing", "processing_latency"),
            ("embedding", "embedding_latency"),
            ("qdrant", "qdrant_upsert_latency"),
        )
        for label, snap in snapshots.items():
            if not label.startswith("indexer"):
                continue
            base = (baseline or {}).get(label)
            totals["events"] += int(snap["processing_latency"]["count"]) - (
                int(base["processing_latency"]["count"]) if base else 0
            )
            for total_key, metric in keys:
                totals[total_key] += float(snap[metric]["total_seconds"]) - (
                    float(base[metric]["total_seconds"]) if base else 0.0
                )
        events = totals["events"]
        if not events:
            return {"events": 0}
        other = totals["processing"] - totals["embedding"] - totals["qdrant"]
        return {
            "events": events,
            "avg_event_ms": round(1000 * totals["processing"] / events, 2),
            "avg_embedding_ms": round(1000 * totals["embedding"] / events, 2),
            "avg_qdrant_upsert_verify_ms": round(1000 * totals["qdrant"] / events, 2),
            # Two PG transactions + stale-generation cleanup + skips/validation.
            "avg_postgres_and_other_ms": round(1000 * other / events, 2),
            "share": {
                "embedding": round(totals["embedding"] / totals["processing"], 3),
                "qdrant": round(totals["qdrant"] / totals["processing"], 3),
                "postgres_and_other": round(other / totals["processing"], 3),
            },
        }

    # ----- authoritative state probes (read-only SQL on the scratch DB) ---------------
    async def counts(self) -> dict[str, dict[str, int]]:
        assert self.engine is not None
        out: dict[str, dict[str, int]] = {}
        async with self.engine.connect() as conn:
            for table in ("document_versions", "outbox_events", "indexing_jobs"):
                rows = await conn.execute(
                    text(f"SELECT status, count(*) FROM {table} GROUP BY status")
                )
                out[table] = {str(r[0]): int(r[1]) for r in rows}
        return out

    async def active_versions(self) -> int:
        assert self.engine is not None
        async with self.engine.connect() as conn:
            value = await conn.scalar(
                text("SELECT count(*) FROM document_versions WHERE status = 'active'")
            )
        return int(value or 0)

    async def wait_converged(self, expected_active: int, timeout: float) -> dict[str, Any]:
        """Wait until every expected version is ACTIVE and no outbox/job work is pending."""
        started = time.perf_counter()
        last: dict[str, dict[str, int]] = {}
        while time.perf_counter() - started < timeout:
            last = await self.counts()
            active = last["document_versions"].get("active", 0)
            pending_outbox = sum(
                v for k, v in last["outbox_events"].items() if k in ("pending", "processing")
            )
            pending_jobs = sum(
                v for k, v in last["indexing_jobs"].items() if k in ("pending", "running")
            )
            if active >= expected_active and pending_outbox == 0 and pending_jobs == 0:
                return {"converged": True, "seconds": time.perf_counter() - started, "counts": last}
            await asyncio.sleep(0.25)
        return {"converged": False, "seconds": time.perf_counter() - started, "counts": last}

    async def sample_progress(
        self, stop: asyncio.Event, interval: float = 1.0
    ) -> list[dict[str, Any]]:
        """Timeline of pipeline state (outbox backlog, active versions) while load runs."""
        started = time.perf_counter()
        series: list[dict[str, Any]] = []
        while not stop.is_set():
            c = await self.counts()
            series.append(
                {
                    "t": round(time.perf_counter() - started, 2),
                    "active": c["document_versions"].get("active", 0),
                    "staged": c["document_versions"].get("staged", 0),
                    "outbox_pending": c["outbox_events"].get("pending", 0)
                    + c["outbox_events"].get("processing", 0),
                    "outbox_dead": c["outbox_events"].get("dead_letter", 0),
                }
            )
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
            except TimeoutError:
                pass
        return series
