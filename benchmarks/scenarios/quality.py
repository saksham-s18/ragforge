"""Answer-source relevance with real embeddings: dense, lexical, hybrid (one process).

The hand-written, graded corpus of ``benchmarks.relevance`` (20 topics with a focused
document each, area overviews, term-overlap distractors and a keyword glossary) plus
``haystack_documents`` synthetic documents is ingested by the production ingestion service,
embedded by FastEmbed and indexed by the production worker; events are handed over in
memory instead of through Kafka. Every judged query then runs through ``RetrievalService``.

Reported per strategy and lexical ranking, for keyword queries and natural questions:
Recall@k, MRR (first grade-2 document), nDCG@k at document level, and latency including
the query embedding. The judgments are objective but synthetic: they compare strategies,
they do not predict satisfaction of real users.

Params: ``top_k`` (5), ``rankings``, ``haystack_documents`` (200; 60 takes about a minute).
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Sequence
from typing import Any

from benchmarks.context import BenchContext
from benchmarks.dataset import bench_uuid
from benchmarks.relevance import (
    build_dataset,
    dedupe_documents,
    recall_at_k,
    reciprocal_rank,
)
from benchmarks.stats import summarize

DIM = 384
TOPIC = "quality"


async def run(ctx: BenchContext) -> None:
    from qdrant_client import AsyncQdrantClient

    from ragforge.adapters.embeddings import FastEmbedProvider
    from ragforge.adapters.fusion import build_fusion
    from ragforge.adapters.postgres import (
        PostgresUnitOfWork,
        create_postgres_engine,
        create_session_factory,
    )
    from ragforge.adapters.postgres.retrieval import PostgresTenantChunkAuthority
    from ragforge.adapters.vector_stores.qdrant import QdrantVectorStore
    from ragforge.domain.enums import SearchStrategy
    from ragforge.domain.models import EventEnvelope, TenantContext
    from ragforge.evaluation.metrics import ndcg_at_k
    from ragforge.ports.messaging import BaseEventConsumer, BaseEventPublisher, ConsumedEvent
    from ragforge.services.distributed_ingestion import (
        DistributedIngestionService,
        derive_collection_uuid,
    )
    from ragforge.services.indexing_worker import DistributedIndexingWorker
    from ragforge.services.outbox_publisher import OutboxPublisher
    from ragforge.services.retrieval import RetrievalService

    class HandOver(BaseEventPublisher, BaseEventConsumer):
        """Publisher and consumer sides of an in-memory topic."""

        def __init__(self) -> None:
            self.events: list[ConsumedEvent] = []

        async def start(self) -> None: ...

        async def stop(self) -> None: ...

        async def publish(self, topic: str, envelope: EventEnvelope) -> None:
            self.events.append(
                ConsumedEvent(envelope=envelope, topic=topic, partition=0, offset=len(self.events))
            )

        async def poll_batch(
            self, timeout_ms: int = 500, max_records: int = 32
        ) -> list[ConsumedEvent]:
            batch, self.events = self.events[:max_records], self.events[max_records:]
            return batch

        async def commit(self, events: Sequence[ConsumedEvent]) -> None: ...

        async def consumer_lag(self) -> dict[str, int]:
            return {}

    top_k = ctx.int_param("top_k", 5)
    rankings = ctx.strs_param("rankings", ["ts_rank_cd", "two_stage", "weighted"])
    engine = create_postgres_engine(database_url=ctx.infra.database_url, pool_size=5)
    sessions = create_session_factory(engine)
    client = AsyncQdrantClient(url=ctx.cfg.target.qdrant_url, check_compatibility=False, timeout=60)
    provider = FastEmbedProvider(threads=ctx.cfg.pipeline.embedding_threads or None)

    def uow() -> PostgresUnitOfWork:
        return PostgresUnitOfWork(sessions)

    try:
        name = ctx.infra.qdrant_name("quality")
        ctx.infra.track_qdrant_collection(name)
        store = QdrantVectorStore(client=client, collection_name=name, dimension=DIM)
        await store.init_collection()
        tenant = bench_uuid("quality")
        context = TenantContext(tenant_id=tenant, collection_id=derive_collection_uuid(tenant, "q"))
        ingestion = DistributedIngestionService(uow)
        docs, queries = build_dataset()
        corpus = [(d.source_path, d.title, d.content) for d in docs]
        for i in range(ctx.int_param("haystack_documents", 200)):
            extra = ctx.corpus.document(0, 0, i)
            corpus.append((extra.source_path, extra.title, extra.content))
        chunks = 0
        for path, title, content in corpus:
            receipt = await ingestion.ingest_text_document(
                tenant_id=context.tenant_id,
                collection_id=context.collection_id,
                canonical_source_path=path,
                title=title,
                content=content,
                auto_provision=True,
                tenant_slug="quality",
                collection_name="q",
                embedding_model=provider.model_name,
                vector_dimension=DIM,
            )
            chunks += receipt.chunk_count
        topic = HandOver()
        publisher = OutboxPublisher(uow, topic, topic=TOPIC)
        while await publisher.publish_once():
            pass
        worker = DistributedIndexingWorker(uow, topic, provider, store)
        started = time.perf_counter()
        while topic.events:
            await worker.process_once()
        seconds = time.perf_counter() - started
        async with engine.connect() as conn:
            raw = (await conn.get_raw_connection()).driver_connection
            await raw.execute("VACUUM ANALYZE chunks")
            stuck = await raw.fetchval(
                "SELECT count(*) FROM indexing_jobs WHERE status <> 'completed'"
            )
        ctx.report.add(
            "indexing with FastEmbed (one worker)",
            documents=len(corpus),
            chunks=chunks,
            seconds=round(seconds, 1),
            chunks_per_second=round(chunks / seconds, 1),
            embedding_threads=provider.threads or "all CPUs",
        )
        ctx.report.check("every document indexed", stuck == 0, unfinished=stuck)

        cells = [("dense", rankings[0], SearchStrategy.DENSE, "rrf")]
        for ranking in rankings:
            cells.append((f"lexical/{ranking}", ranking, SearchStrategy.SPARSE, "rrf"))
            cells.append((f"hybrid/{ranking}", ranking, SearchStrategy.HYBRID, "rrf"))
            cells.append(
                (f"hybrid-score/{ranking}", ranking, SearchStrategy.HYBRID, "relative_score")
            )
        summary: dict[str, Any] = {}
        for label, ranking, strategy, fusion in cells:
            service = RetrievalService(
                provider,
                store,
                fusion=build_fusion(fusion),
                chunk_authority=PostgresTenantChunkAuthority(uow, lexical_ranking=ranking),
            )
            scores: dict[str, list[tuple[float, float, float]]] = {}
            latencies = []
            for query in queries:
                started = time.perf_counter()
                found = await service.retrieve(
                    query.text, top_k=top_k * 3, search_strategy=strategy, tenant=context
                )
                latencies.append(time.perf_counter() - started)
                ranked = dedupe_documents(
                    [str(r.chunk.metadata.extra.get("file_path")) for r in found]
                )[:top_k]
                scores.setdefault(query.kind, []).append(
                    (
                        recall_at_k(ranked, query.judgments, top_k),
                        reciprocal_rank(ranked, query.judgments),
                        ndcg_at_k(ranked, query.judgments, top_k),
                    )
                )
            scores["all"] = [row for rows in scores.values() for row in rows]
            summary[label] = {
                "latency_ms": summarize(latencies),
                **{
                    kind: {
                        metric: round(statistics.fmean(row[i] for row in rows), 3)
                        for i, metric in enumerate((f"recall@{top_k}", "mrr", f"ndcg@{top_k}"))
                    }
                    for kind, rows in scores.items()
                },
            }
        ctx.report.add("relevance", queries=len(queries), strategies=summary)
    finally:
        await client.close()
        await engine.dispose()
