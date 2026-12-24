"""Retrieval at increasing collection sizes with uneven tenants (one process, no HTTP).

The data is written directly (PostgreSQL COPY, production Qdrant upsert), because sending
100,000 chunks through the pipeline takes hours and says nothing about retrieval. The
measured path is the production ``RetrievalService`` with tenant scope, PostgreSQL
authorization and epoch check. One tenant owns 80 % of the chunks, nine share the rest;
all tenants live in the same tables and the same Qdrant collection.

Per size and strategy: latency at each concurrency level for the large and for a small
tenant, recall@10 of the one relevant document (known by construction), and storage used.
Vectors are random 384-dimensional unit vectors and a query vector is its document's vector
plus noise: realistic for index cost, not for semantic quality (see ``quality`` for that).

Query kinds: ``specific`` = one rare word and three words of the document;
``common`` = three frequent words only (thousands of matches, worst case for ranking).

Params: ``chunk_counts`` ([2000, 20000, 100000]), ``concurrency_levels`` ([1, 8]),
``rankings`` (["two_stage", "weighted"]), ``seconds`` (4), ``pool_size`` (10).
"""

from __future__ import annotations

import math
import random
from array import array
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from benchmarks.context import BenchContext
from benchmarks.dataset import bench_uuid
from benchmarks.runner import closed_loop

DIM = 384
CHUNKS_PER_DOCUMENT = 5
WORDS_PER_CHUNK = 120
TENANTS = 10
LARGE_SHARE = 0.8
SETUP_TIMEOUT = 900.0  # bulk loading exceeds the application's statement timeout


def _unit(rng: random.Random) -> list[float]:
    vector = [rng.gauss(0, 1) for _ in range(DIM)]
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector]


class _QueryVectors:
    """Embedding provider returning the prepared vector of each benchmark query."""

    dimension = DIM

    def __init__(self) -> None:
        self.vectors: dict[str, list[float]] = {}

    async def embed_query(self, query: str) -> list[float]:
        return self.vectors[query]


async def _seed(
    ctx: BenchContext, raw: Any, store: Any, size: int, provider: _QueryVectors
) -> tuple[list[tuple[UUID, UUID]], dict[int, dict[str, list[tuple[str, str | None]]]]]:
    """Write one corpus of ``size`` chunks; returns scopes and queries per tenant."""
    from ragforge.domain.models import ChunkMetadata, StoredChunkRecord

    vocabulary, weights = ctx.corpus.vocabulary, ctx.corpus._weights
    now = datetime.now(UTC)
    scopes: list[tuple[UUID, UUID]] = []
    queries: dict[int, dict[str, list[tuple[str, str | None]]]] = {}
    for t in range(TENANTS):
        share = LARGE_SHARE if t == 0 else (1 - LARGE_SHARE) / (TENANTS - 1)
        documents = max(1, int(size * share / CHUNKS_PER_DOCUMENT))
        rng = random.Random(f"{ctx.cfg.dataset.seed}:{size}:{t}")
        tenant, collection = bench_uuid("scale", size, t), bench_uuid("scale", size, t, "c")
        scopes.append((tenant, collection))
        await raw.execute(
            "INSERT INTO tenants (id, slug, name) VALUES ($1, $2, $2)", tenant, f"scale-{size}-{t}"
        )
        await raw.execute(
            "INSERT INTO collections (id, tenant_id, name, qdrant_collection, embedding_provider,"
            " embedding_model, vector_dimension)"
            " VALUES ($1, $2, 'c', 'bench', 'bench', 'bench', $3)",
            collection,
            tenant,
            DIM,
        )
        doc_rows, version_rows, chunk_rows, records, vectors = [], [], [], [], []
        specific: list[tuple[str, str | None]] = []
        ask = set(rng.sample(range(documents), min(60, documents)))
        for d in range(documents):
            doc, version = bench_uuid(size, t, d), bench_uuid(size, t, d, "v")
            path = f"scale/t{t}/doc{d}.md"
            doc_rows.append((doc, tenant, collection, path, path, "text/markdown", 1))
            version_rows.append(
                (version, tenant, collection, doc, 1, "h", "f", CHUNKS_PER_DOCUMENT, "active")
            )
            for i in range(CHUNKS_PER_DOCUMENT):
                words = rng.choices(vocabulary, weights=weights, k=WORDS_PER_CHUNK)
                vector = _unit(rng)
                if i == 0:
                    anchor = "anc" + "".join(rng.choice("abcdefghijklmnop") for _ in range(12))
                    words[7] = anchor
                    if d in ask:
                        question = " ".join([anchor, *rng.sample(words[8:], 3)])
                        noise = _unit(rng)
                        provider.vectors[question] = [
                            v + 0.5 * n for v, n in zip(vector, noise, strict=True)
                        ]
                        specific.append((question, path))
                chunk = bench_uuid(size, t, d, i)
                content = " ".join(words)
                chunk_rows.append(
                    (chunk, tenant, collection, doc, version, 1, 1, i, content, "h", 160, "{}")
                )
                records.append(
                    StoredChunkRecord(
                        id=chunk,
                        tenant_id=tenant,
                        collection_id=collection,
                        document_id=doc,
                        version_id=version,
                        collection_generation=1,
                        generation=1,
                        chunk_index=i,
                        content=content,
                        content_hash="h",
                        token_count=160,
                        metadata=ChunkMetadata(),
                        created_at=now,
                    )
                )
                vectors.append(array("f", vector))  # 8 times smaller than a list
        await raw.copy_records_to_table(
            "documents",
            records=doc_rows,
            columns=["id", "tenant_id", "collection_id", "canonical_source_path", "title"]
            + ["mime_type", "active_generation"],
            timeout=SETUP_TIMEOUT,
        )
        await raw.copy_records_to_table(
            "document_versions",
            records=version_rows,
            columns=["id", "tenant_id", "collection_id", "document_id", "generation"]
            + ["content_hash", "indexing_fingerprint", "chunk_count", "status"],
            timeout=SETUP_TIMEOUT,
        )
        await raw.copy_records_to_table(
            "chunks",
            records=chunk_rows,
            columns=["id", "tenant_id", "collection_id", "document_id", "version_id"]
            + ["collection_generation", "generation", "chunk_index", "content", "content_hash"]
            + ["token_count", "extra"],
            timeout=SETUP_TIMEOUT,
        )
        await raw.execute(
            "UPDATE documents d SET current_version_id = v.id FROM document_versions v"
            " WHERE v.document_id = d.id AND d.tenant_id = $1",
            tenant,
        )
        for start in range(0, len(records), 2000):
            await store.upsert_version_points(
                records[start : start + 2000],
                [list(v) for v in vectors[start : start + 2000]],
                batch_size=500,
            )
        common: list[tuple[str, str | None]] = [
            (" ".join(vocabulary[(i * 3 + j) % 15] for j in range(3)), None) for i in range(15)
        ]
        for question, _ in common:
            provider.vectors[question] = _unit(rng)
        queries[t] = {"specific": specific, "common": common}
    return scopes, queries


async def run(ctx: BenchContext) -> None:
    from qdrant_client import AsyncQdrantClient

    from ragforge.adapters.fusion import ReciprocalRankFusion
    from ragforge.adapters.postgres import (
        PostgresUnitOfWork,
        create_postgres_engine,
        create_session_factory,
    )
    from ragforge.adapters.postgres.retrieval import PostgresTenantChunkAuthority
    from ragforge.adapters.vector_stores.qdrant import QdrantVectorStore
    from ragforge.domain.enums import SearchStrategy
    from ragforge.domain.models import TenantContext
    from ragforge.services.retrieval import RetrievalService

    levels = ctx.ints_param("concurrency_levels", [1, 8])
    seconds = ctx.float_param("seconds", 4)
    rankings = ctx.strs_param("rankings", ["two_stage", "weighted"])
    engine = create_postgres_engine(
        database_url=ctx.infra.database_url, pool_size=ctx.int_param("pool_size", 10)
    )
    sessions = create_session_factory(engine)
    client = AsyncQdrantClient(url=ctx.cfg.target.qdrant_url, check_compatibility=False, timeout=60)
    provider = _QueryVectors()
    try:
        for size in ctx.ints_param("chunk_counts", [2_000, 20_000, 100_000]):
            name = ctx.infra.qdrant_name(f"scale{size}")
            ctx.infra.track_qdrant_collection(name)
            store = QdrantVectorStore(client=client, collection_name=name, dimension=DIM)
            async with engine.connect() as conn:
                raw = (await conn.get_raw_connection()).driver_connection
                await raw.execute(
                    "TRUNCATE tenants, collections, documents, document_versions, chunks CASCADE"
                )
                scopes, queries = await _seed(ctx, raw, store, size, provider)
                await raw.execute("VACUUM ANALYZE", timeout=SETUP_TIMEOUT)
                bytes_ = {
                    r[0]: r[1]
                    for r in await raw.fetch(
                        "SELECT relname, pg_total_relation_size(oid) FROM pg_class WHERE relkind"
                        " = 'r' AND relname IN ('chunks', 'documents', 'document_versions')"
                        " UNION ALL SELECT 'chunks_heap', pg_relation_size('chunks')"
                        " UNION ALL SELECT 'gin_tsv', pg_relation_size('idx_chunks_search_tsv')"
                        " UNION ALL SELECT 'gin_extra', pg_relation_size('idx_chunks_extra_gin')"
                    )
                }
            info = await client.get_collection(name)
            ctx.report.add(
                f"{size} chunks: storage",
                kind="setup",
                postgres_bytes=bytes_,
                postgres_bytes_per_chunk=round(bytes_["chunks"] / size),
                qdrant_indexed_vectors=info.indexed_vectors_count,
                qdrant_segments=info.segments_count,
            )

            cells: list[tuple[str, str, SearchStrategy]] = [
                ("dense", "ts_rank_cd", SearchStrategy.DENSE)
            ]
            for ranking in rankings:
                cells.append((f"lexical/{ranking}", ranking, SearchStrategy.SPARSE))
                cells.append((f"hybrid/{ranking}", ranking, SearchStrategy.HYBRID))
            operations: list[dict[str, Any]] = []
            recall: dict[str, float] = {}
            foreign = 0
            for label, ranking, strategy in cells:
                service = RetrievalService(
                    provider,  # type: ignore[arg-type]
                    store,
                    fusion=ReciprocalRankFusion(),
                    chunk_authority=PostgresTenantChunkAuthority(
                        lambda: PostgresUnitOfWork(sessions), lexical_ranking=ranking
                    ),
                )
                for owner, t in (("large", 0), ("small", 1)):
                    context = TenantContext(tenant_id=scopes[t][0], collection_id=scopes[t][1])
                    prefix, hits = f"scale/t{t}/", 0
                    for question, path in queries[t]["specific"]:
                        found = await service.retrieve(
                            question, top_k=10, search_strategy=strategy, tenant=context
                        )
                        paths = [str(r.chunk.metadata.extra["file_path"]) for r in found]
                        hits += path in paths
                        foreign += sum(not p.startswith(prefix) for p in paths)
                    recall[f"{label} {owner}"] = round(hits / len(queries[t]["specific"]), 3)
                    for kind in ("specific", "common"):
                        if owner == "small" and kind == "common":
                            continue
                        if strategy == SearchStrategy.DENSE and kind == "common":
                            continue
                        pool = queries[t][kind]
                        for level in levels:

                            async def op(
                                seq: int,
                                pool: list[tuple[str, str | None]] = pool,
                                service: RetrievalService = service,
                                strategy: SearchStrategy = strategy,
                                context: TenantContext = context,
                            ) -> None:
                                await service.retrieve(
                                    pool[seq % len(pool)][0],
                                    top_k=10,
                                    search_strategy=strategy,
                                    tenant=context,
                                )

                            stats = await closed_loop(
                                label,
                                op,
                                concurrency=level,
                                warmup_seconds=0.5,
                                measure_seconds=seconds,
                                timeout=60,
                            )
                            data = stats.to_dict()
                            data["label"] = f"{size} {label} {owner} tenant, {kind}, c={level}"
                            operations.append(data)
                            ctx.report.check(
                                f"{data['label']}: no errors",
                                not data["errors"] and not data["timeouts"],
                                errors=data["errors"],
                            )
            ctx.report.add(f"{size} chunks: latency", operations=operations, recall_at_10=recall)
            ctx.report.check(f"{size} chunks: no foreign result", foreign == 0, foreign=foreign)
            await client.delete_collection(name)
    finally:
        await client.close()
        await engine.dispose()
