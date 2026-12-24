"""Graded lexical-relevance dataset (M1.8): hand-written text, judgments by construction.

Twenty technical topics in four areas. For every topic there is

* a *focused* document about it (grade 2 for the topic's queries); every other focused
  document is lengthened with generic sentences of its area, so length normalization
  is exercised;
* one *area overview* that mentions each topic of its area in one sentence (grade 1);
* a *term-overlap distractor* assembled from OTHER topics' sentences that contain the
  query's words, never all of them in one sentence (grade 0);
* plus one *glossary* that lists every topic's key terms side by side (grade 0): the
  keyword-stuffing failure mode, where proximity-based ranking is most at risk.

Each topic has two queries: a keyword query and a natural-language question. Judgments
are therefore objective but synthetic: they measure how ranking functions order
documents with known term statistics, not real users' satisfaction. Real query logs
with human judgments would be needed for the latter (see docs).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

AREAS: dict[str, str] = {
    "databases": "Databases",
    "streaming": "Event streaming",
    "search": "Search and retrieval",
    "operations": "Operations",
}

AREA_FILLER: dict[str, list[str]] = {
    "databases": [
        "Every production database deserves a tested backup and a rehearsed restore.",
        "Schema changes are reviewed like code and rolled out in small steps.",
        "Capacity planning starts from the slowest queries, not the average ones.",
        "Monitoring should alert on symptoms that users would notice first.",
    ],
    "streaming": [
        "Message schemas evolve, so producers and consumers agree on compatibility rules.",
        "Brokers are sized for peak throughput with headroom for recovery traffic.",
        "Operators watch end to end latency rather than any single component.",
        "Retention settings decide how far back an application can replay history.",
    ],
    "search": [
        "Relevance work starts with a set of judged queries that reflect real needs.",
        "Indexes trade write cost for read speed, and the balance shifts over time.",
        "Users rarely look past the first page of results.",
        "Evaluation must be repeated whenever the corpus or the ranking changes.",
    ],
    "operations": [
        "Runbooks are written before the incident, not during it.",
        "Every alert needs an owner and a documented first response.",
        "Change windows are less important than small, reversible changes.",
        "Post incident reviews focus on systems and signals, not on blame.",
    ],
}


@dataclass(frozen=True)
class Topic:
    key: str
    area: str
    title: str
    keyword_query: str
    question: str
    sentences: tuple[str, ...]
    mention: str
    key_terms: tuple[str, ...]


TOPICS: tuple[Topic, ...] = (
    Topic(
        "pg-vacuum",
        "databases",
        "Autovacuum and table bloat",
        "autovacuum table bloat",
        "why do my postgres tables keep growing after deletes",
        (
            "PostgreSQL never overwrites a row in place; updates and deletes leave dead tuples.",
            "Autovacuum reclaims dead tuples so their space can be reused by new rows.",
            "When autovacuum falls behind, table bloat grows and sequential scans slow down.",
            "Tuning autovacuum scale factors per table keeps bloat bounded on busy tables.",
        ),
        "Autovacuum keeps table bloat in check by reclaiming dead tuples.",
        ("autovacuum", "bloat", "dead tuples"),
    ),
    Topic(
        "pg-pooling",
        "databases",
        "Connection pooling",
        "connection pool exhaustion",
        "what happens when the application runs out of database connections",
        (
            "Each PostgreSQL connection is a separate server process with its own memory.",
            "A connection pool lets many application requests share a few server connections.",
            "Pool exhaustion makes requests wait for a free connection and then time out.",
            "Size the pool from measured concurrency and keep transactions short.",
        ),
        "A connection pool shares a small number of server connections among requests.",
        ("connection pool", "pgbouncer", "max_connections"),
    ),
    Topic(
        "pg-index",
        "databases",
        "Choosing index types",
        "gin index full text",
        "which index type speeds up text search in postgres",
        (
            "B-tree indexes serve equality and range predicates on ordered values.",
            "A GIN index stores, for each lexeme, the list of rows that contain it.",
            "Full text search uses a GIN index on a tsvector column to find matching rows.",
            "GIN indexes are slower to update, so pending list settings matter on busy tables.",
        ),
        "GIN indexes accelerate full text search over tsvector columns.",
        ("gin", "btree", "tsvector"),
    ),
    Topic(
        "pg-locks",
        "databases",
        "Row locks and deadlocks",
        "deadlock row lock order",
        "how do two transactions end up waiting for each other forever",
        (
            "A deadlock happens when two transactions each hold a lock the other one needs.",
            "PostgreSQL detects the cycle and aborts one transaction with a deadlock error.",
            "Acquiring row locks in a consistent order prevents most deadlocks.",
            "Keep lock scopes small and retry transactions that fail with a deadlock.",
        ),
        "Consistent row lock ordering prevents deadlocks between transactions.",
        ("deadlock", "row lock", "lock order"),
    ),
    Topic(
        "pg-replication",
        "databases",
        "Streaming replication lag",
        "replication lag replica",
        "why are reads from the standby server out of date",
        (
            "Streaming replication ships write ahead log records from the primary to a replica.",
            "Replication lag is the delay between a commit on the primary and its replay.",
            "Long running queries on a replica can pause replay and increase lag.",
            "Applications that need read after write consistency should read from the primary.",
        ),
        "Replicas replay the write ahead log and can lag behind the primary.",
        ("replica", "wal", "lag"),
    ),
    Topic(
        "kafka-rebalance",
        "streaming",
        "Consumer group rebalancing",
        "consumer group rebalance",
        "why does my consumer group keep rebalancing",
        (
            "A consumer group divides the partitions of a topic among its members.",
            "When a member joins, leaves or misses its heartbeat, the group rebalances.",
            "During a rebalance partitions are revoked and processing pauses.",
            "Slow message processing that exceeds the poll interval triggers repeated rebalances.",
        ),
        "Consumer groups rebalance partitions when members join, leave or stall.",
        ("consumer group", "rebalance", "heartbeat"),
    ),
    Topic(
        "kafka-offsets",
        "streaming",
        "Committing offsets",
        "manual offset commit",
        "how do I avoid losing messages when a consumer crashes",
        (
            "A consumer records progress by committing the offset of the next message to read.",
            "Committing only after processing gives at least once delivery.",
            "Automatic commits can mark messages done before the work is durable.",
            "After a crash the consumer resumes from the last committed offset.",
        ),
        "Manual offset commits after processing give at least once delivery.",
        ("offset", "commit", "at least once"),
    ),
    Topic(
        "kafka-partitions",
        "streaming",
        "Partition keys and ordering",
        "partition key ordering",
        "how do I keep events for the same entity in order",
        (
            "Messages with the same key are written to the same partition.",
            "Ordering is guaranteed only within a partition, not across a topic.",
            "Choosing the entity identifier as the key keeps its events in order.",
            "A skewed key distribution overloads one partition while others stay idle.",
        ),
        "Partition keys keep events of one entity in order within a partition.",
        ("partition", "key", "ordering"),
    ),
    Topic(
        "kafka-dlq",
        "streaming",
        "Dead letter queues",
        "dead letter queue poison message",
        "what should happen to a message that always fails processing",
        (
            "A poison message fails every time it is processed and blocks its partition.",
            "A dead letter queue receives such messages after a bounded number of retries.",
            "Operators inspect dead letters, fix the cause and replay them deliberately.",
            "Replays should be bounded so they do not flood the consumers.",
        ),
        "Dead letter queues park poison messages for inspection and replay.",
        ("dead letter", "poison message", "replay"),
    ),
    Topic(
        "kafka-outbox",
        "streaming",
        "Transactional outbox",
        "transactional outbox pattern",
        "how can a database write and an event publish never disagree",
        (
            "Writing to a database and publishing an event are two separate systems.",
            "The transactional outbox stores the event in the same database transaction.",
            "A relay process later publishes outbox rows and marks them as sent.",
            "Consumers must be idempotent because the relay can publish an event twice.",
        ),
        "The transactional outbox writes events in the same transaction as the data.",
        ("outbox", "relay", "idempotent"),
    ),
    Topic(
        "search-bm25",
        "search",
        "BM25 term weighting",
        "bm25 term frequency saturation",
        "how does bm25 score a document for a query",
        (
            "BM25 scores a document by the frequency of each query term it contains.",
            "Term frequency saturates, so the tenth occurrence adds little over the third.",
            "Rare terms receive a higher inverse document frequency weight.",
            "Document length normalization stops long documents from winning by size alone.",
        ),
        "BM25 weights terms by saturated frequency and inverse document frequency.",
        ("bm25", "term frequency", "idf"),
    ),
    Topic(
        "search-hybrid",
        "search",
        "Hybrid retrieval fusion",
        "reciprocal rank fusion hybrid",
        "how do I combine keyword and vector search results",
        (
            "Hybrid retrieval runs a lexical search and a dense vector search for each query.",
            "Their scores are not comparable, so results are fused by rank instead.",
            "Reciprocal rank fusion adds one over a constant plus the rank from each list.",
            "Fusion rewards documents that both retrievers place near the top.",
        ),
        "Hybrid retrieval fuses lexical and dense results with reciprocal rank fusion.",
        ("hybrid", "fusion", "reciprocal rank"),
    ),
    Topic(
        "search-chunking",
        "search",
        "Document chunking",
        "chunk size overlap",
        "how large should text chunks be for retrieval",
        (
            "Long documents are split into chunks before they are embedded and indexed.",
            "Small chunks are precise but lose the context around a passage.",
            "Large chunks keep context but dilute the embedding with unrelated text.",
            "A modest overlap between neighbouring chunks avoids cutting answers in half.",
        ),
        "Chunk size and overlap trade retrieval precision against context.",
        ("chunk", "overlap", "split"),
    ),
    Topic(
        "search-embeddings",
        "search",
        "Embedding model migration",
        "embedding model migration reindex",
        "what do I need to do when switching to a new embedding model",
        (
            "Vectors from two embedding models live in different spaces and cannot be mixed.",
            "Switching models requires re-embedding every document into a new index.",
            "The old index keeps serving until the new one is complete and verified.",
            "Activation switches traffic atomically and the old index is retired later.",
        ),
        "Changing the embedding model means a full re-embedding migration.",
        ("embedding", "migration", "vector space"),
    ),
    Topic(
        "search-eval",
        "search",
        "Ranking evaluation metrics",
        "ndcg mrr recall evaluation",
        "how do I measure whether search results got better",
        (
            "Recall at k counts how many relevant documents appear in the top k results.",
            "Mean reciprocal rank looks at the position of the first relevant result.",
            "NDCG rewards placing highly relevant documents above partially relevant ones.",
            "Metrics are computed over a fixed set of queries with graded judgments.",
        ),
        "Recall, MRR and NDCG measure ranking quality over judged queries.",
        ("ndcg", "mrr", "recall"),
    ),
    Topic(
        "ops-backpressure",
        "operations",
        "Backpressure and load shedding",
        "backpressure load shedding",
        "how should a service behave when it receives more work than it can handle",
        (
            "Backpressure slows producers down when consumers cannot keep up.",
            "Without it queues grow without bound and latency rises for everyone.",
            "Load shedding rejects excess work early with a clear retryable error.",
            "Bounded queues make overload visible instead of hiding it in memory.",
        ),
        "Backpressure and load shedding keep overload from growing queues without bound.",
        ("backpressure", "load shedding", "bounded queue"),
    ),
    Topic(
        "ops-retries",
        "operations",
        "Retries with exponential backoff",
        "exponential backoff jitter retry",
        "how long should a client wait before retrying a failed request",
        (
            "Retrying immediately after a failure often hits the same overloaded dependency.",
            "Exponential backoff doubles the wait after each failed attempt up to a cap.",
            "Random jitter spreads retries so clients do not retry in lockstep.",
            "A retry budget stops a struggling dependency from being overwhelmed.",
        ),
        "Exponential backoff with jitter spaces out retries of failed requests.",
        ("backoff", "jitter", "retry budget"),
    ),
    Topic(
        "ops-fairness",
        "operations",
        "Multi-tenant fairness",
        "noisy neighbour tenant fairness",
        "how do I stop one customer from slowing down everyone else",
        (
            "In a shared system one busy tenant can consume most of the capacity.",
            "This noisy neighbour raises latency for every other tenant.",
            "Fair scheduling serves tenants in turn instead of strictly first come first served.",
            "Per tenant quotas and admission control bound what any single tenant can queue.",
        ),
        "Fair scheduling and quotas protect tenants from a noisy neighbour.",
        ("noisy neighbour", "fair scheduling", "quota"),
    ),
    Topic(
        "ops-health",
        "operations",
        "Health checks and readiness",
        "readiness liveness health check",
        "when should a load balancer stop sending traffic to an instance",
        (
            "A liveness check tells the orchestrator whether a process should be restarted.",
            "A readiness check tells the load balancer whether the instance can take traffic.",
            "Readiness should fail while a required dependency is unavailable.",
            "Liveness should not depend on other services, or one outage restarts everything.",
        ),
        "Readiness and liveness checks decide traffic routing and restarts.",
        ("readiness", "liveness", "health check"),
    ),
    Topic(
        "ops-secrets",
        "operations",
        "Secret rotation",
        "api key rotation secret",
        "how do I replace a leaked api key without downtime",
        (
            "Secrets such as api keys should be rotated on a schedule and after any leak.",
            "Rotation issues a new key while the old one keeps working for a grace period.",
            "Clients switch to the new key, and the old key is then revoked.",
            "Store only hashes of api keys so a database leak does not expose them.",
        ),
        "Api keys are rotated with a grace period and then revoked.",
        ("api key", "rotation", "revoke"),
    ),
)


@dataclass(frozen=True)
class RelevanceDocument:
    source_path: str
    title: str
    content: str


@dataclass(frozen=True)
class RelevanceQuery:
    query_id: str
    text: str
    kind: str  # "keyword" | "question"
    judgments: dict[str, int] = field(default_factory=dict)  # source_path -> grade


_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be by do does for from how i in is it my of on or should the "
    "to what when which why with without keep can need".split()
)


def _terms(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


def build_dataset() -> tuple[list[RelevanceDocument], list[RelevanceQuery]]:
    """Deterministic documents and graded queries (no randomness at all)."""
    docs: list[RelevanceDocument] = []
    for i, t in enumerate(TOPICS):
        body = list(t.sentences)
        if i % 2:  # lengthen every other focused document with generic area text
            body += AREA_FILLER[t.area] * 2
        docs.append(RelevanceDocument(f"relevance/focused/{t.key}.md", t.title, " ".join(body)))
    for area, name in AREAS.items():
        mentions = [t.mention for t in TOPICS if t.area == area]
        docs.append(
            RelevanceDocument(
                f"relevance/overview/{area}.md",
                f"{name} overview",
                " ".join([f"This overview covers {name.lower()}.", *mentions, *AREA_FILLER[area]]),
            )
        )
    glossary = "; ".join(", ".join(t.key_terms) for t in TOPICS)
    docs.append(
        RelevanceDocument("relevance/glossary.md", "Glossary", f"Glossary terms: {glossary}.")
    )

    queries: list[RelevanceQuery] = []
    for t in TOPICS:
        for kind, text in (("keyword", t.keyword_query), ("question", t.question)):
            q_terms = _terms(text)
            # Distractor: other topics' sentences sharing query terms, but never a
            # sentence containing all of them (that would be genuinely relevant text).
            overlap = [
                s
                for other in TOPICS
                if other.key != t.key
                for s in other.sentences
                if _terms(s) & q_terms and not q_terms <= _terms(s)
            ]
            distractor_path = f"relevance/distractor/{t.key}-{kind}.md"
            if overlap:
                docs.append(
                    RelevanceDocument(
                        distractor_path, f"Notes {t.key} {kind}", " ".join(overlap[:8])
                    )
                )
            queries.append(
                RelevanceQuery(
                    query_id=f"{t.key}:{kind}",
                    text=text,
                    kind=kind,
                    judgments={
                        f"relevance/focused/{t.key}.md": 2,
                        f"relevance/overview/{t.area}.md": 1,
                    },
                )
            )
    return docs, queries


# ------------------------------------------------------------------------------ metrics


def recall_at_k(ranked: list[str], judgments: dict[str, int], k: int) -> float:
    relevant = {p for p, g in judgments.items() if g > 0}
    return len(relevant & set(ranked[:k])) / len(relevant) if relevant else 0.0


def reciprocal_rank(ranked: list[str], judgments: dict[str, int], *, min_grade: int = 2) -> float:
    for i, path in enumerate(ranked, start=1):
        if judgments.get(path, 0) >= min_grade:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], judgments: dict[str, int], k: int) -> float:
    def dcg(grades: list[int]) -> float:
        return float(sum((2.0**g - 1) / math.log2(i + 2) for i, g in enumerate(grades)))

    actual = dcg([judgments.get(p, 0) for p in ranked[:k]])
    ideal = dcg(sorted(judgments.values(), reverse=True)[:k])
    return actual / ideal if ideal else 0.0


def dedupe_documents(source_paths: list[str]) -> list[str]:
    """Chunk-level results -> document ranking (first occurrence = best chunk)."""
    return list(dict.fromkeys(source_paths))
