import os
from functools import lru_cache
from typing import Any, Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ragforge.core.pricing import LLMPrice
from ragforge.domain.enums import SearchStrategy
from ragforge.domain.exceptions import ConfigurationError, VectorDimensionMismatchError
from ragforge.ports.embeddings import BaseEmbeddingProvider


def unwrap_secret(value: SecretStr | str | None) -> str | None:
    """Safely unwrap a SecretStr or plain string at external client boundaries.

    Returns None when the secret is unset or consists solely of whitespace.
    """
    if value is None:
        return None
    raw = value.get_secret_value() if isinstance(value, SecretStr) else value
    if not raw or not raw.strip():
        return None
    return raw


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    model_config = SettingsConfigDict(
        env_prefix="RAGFORGE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Core Application Settings
    app_name: str = Field(
        default="ragforge", description="Name in API docs, logs and PostgreSQL connections"
    )
    env: Literal["development", "staging", "production", "test"] = Field(
        default="development",
        description=(
            "Deployment stage. staging and production refuse to start with an unsafe "
            "configuration (the container image sets production)"
        ),
    )
    debug: bool = Field(default=False, description="Debug mode; refused in production")
    log_level: str = Field(default="INFO", description="Log level; DEBUG is refused in production")
    api_v1_prefix: str = Field(default="/api/v1", description="Path prefix of the API routes")

    # Server Settings
    host: str = Field(default="0.0.0.0", description="Unused: pass --host to uvicorn")
    port: int = Field(default=8000, description="Unused: pass --port to uvicorn")

    # PostgreSQL persistence settings (no hardcoded credentials)
    database_url: SecretStr | None = Field(
        default=None,
        description="PostgreSQL async connection string (postgresql+asyncpg://...)",
    )
    database_pool_size: int = Field(
        default=10,
        ge=1,
        description="SQLAlchemy AsyncEngine persistent connection pool size",
    )
    database_max_overflow: int = Field(
        default=20,
        ge=0,
        description="Maximum overflow connections allowed above database_pool_size",
    )
    database_pool_timeout: float = Field(
        default=30.0,
        gt=0.0,
        description="Seconds to wait for an available connection from the pool",
    )
    database_pool_recycle: int = Field(
        default=1800,
        ge=0,
        description="Maximum connection age in seconds before transparent pool recycling",
    )
    database_command_timeout: float = Field(
        default=30.0,
        gt=0.0,
        description="Default PostgreSQL statement/command timeout in seconds",
    )
    database_ssl_mode: Literal["disable", "require", "verify-ca", "verify-full"] | None = Field(
        default=None,
        description=(
            "PostgreSQL TLS mode. Production needs verify-full (certificate and host name "
            "checked); unset leaves TLS to the connection URL"
        ),
    )
    database_ssl_root_cert: str | None = Field(
        default=None,
        description="CA bundle for verify-ca/verify-full (default: system trust store)",
    )
    database_echo: bool = Field(
        default=False,
        description="Enable SQLAlchemy SQL query logging (development debugging only)",
    )
    qdrant_url: str = Field(
        default="http://localhost:6333",
        description="Qdrant vector database endpoint URL",
    )
    qdrant_api_key: SecretStr | None = Field(
        default=None,
        description="Optional API key for Qdrant Cloud or protected instances",
    )
    qdrant_timeout_seconds: int = Field(
        default=20,
        ge=1,
        description="Time allowed for one Qdrant request. Creating a collection on a busy or "
        "freshly started server can take longer than the client's own default of 5 seconds",
    )
    qdrant_collection: str = Field(
        default="ragforge_chunks",
        description="Default Qdrant collection name for chunk storage",
    )
    qdrant_vector_dimension: int = Field(
        default=64,
        gt=0,
        description="Configured vector dimensionality for Qdrant collection",
    )
    embedding_provider: Literal["deterministic", "fastembed"] = Field(
        default="deterministic",
        description="Embedding provider identifier ('deterministic' or 'fastembed')",
    )
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="Embedding model name or identifier (e.g. BAAI/bge-small-en-v1.5)",
    )
    embedding_cache_dir: str | None = Field(
        default=None,
        description="Optional local cache directory for embedding and reranking models",
    )
    embedding_threads: int | None = Field(
        default=None,
        ge=1,
        description=(
            "CPU threads per embedding model (default: the container's CPU quota, or all "
            "CPUs without one). Set it where several processes share a host without quotas"
        ),
    )
    groq_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GROQ_API_KEY", "RAGFORGE_GROQ_API_KEY"),
        description="Groq API key for primary LLM generation",
    )
    openai_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("OPENAI_API_KEY", "RAGFORGE_OPENAI_API_KEY"),
        description="OpenAI API key for fallback LLM generation",
    )
    llm_provider: str = Field(
        default="groq",
        description="Primary LLM provider identifier (e.g. groq, openai)",
    )
    llm_model: str = Field(
        default="openai/gpt-oss-120b",
        description="Primary LLM model identifier",
    )
    llm_fallback_provider: str | None = Field(
        default="openai",
        description="Fallback LLM provider for transient errors of the primary one; without "
        "its API key there is no fallback",
    )
    llm_fallback_model: str = Field(
        default="gpt-6-luna",
        description="Fallback LLM model identifier",
    )
    llm_prices: dict[str, LLMPrice] = Field(
        default_factory=lambda: {
            "groq/openai/gpt-oss-120b": LLMPrice(input=0.33, output=0.71),
            "groq/openai/gpt-oss-20b": LLMPrice(input=0.17, output=0.36),
            "openai/gpt-6-luna": LLMPrice(input=0.10, output=0.50),
        },
        description=(
            'US dollars per million tokens as JSON, {"provider/model": {"input": 0.1, '
            '"output": 0.5}}, for cost estimates. The defaults are the providers\' list prices '
            "of 2026-12-25; calls to a model without a price are counted separately"
        ),
    )
    llm_daily_budget_usd: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Most that generated answers may cost per day (UTC), all tenants together, by "
            "RAGFORGE_LLM_PRICES; then questions get 503 until midnight. 0: no limit. Needs usage "
            "tracking. With several API processes it can be passed by what they spend in 30 seconds"
        ),
    )
    tenant_llm_daily_budget_usd: float = Field(
        default=0.0,
        ge=0.0,
        description="The same limit for each tenant (429 until midnight UTC). 0: no limit",
    )
    usage_tracking_enabled: bool = Field(
        default=True,
        description=(
            "Count requests, tokens and estimated cost per tenant and API key in PostgreSQL "
            "(hourly sums, no questions or contents). Without a database only the metrics exist"
        ),
    )
    usage_flush_seconds: float = Field(
        default=15.0,
        ge=1.0,
        le=600.0,
        description="How often a process adds its counts to PostgreSQL; a crash loses this much",
    )
    usage_hourly_retention_days: int = Field(
        default=30, ge=1, le=366, description="Days with hourly statistics; older ones are daily"
    )
    usage_daily_retention_days: int = Field(
        default=400, ge=1, le=3660, description="Days after which usage statistics are deleted"
    )
    llm_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Default sampling temperature for LLM generation",
    )
    llm_max_tokens: int = Field(
        default=4096,
        gt=0,
        description=(
            "Default maximum token count for generated completions. Reasoning models spend "
            "part of it before the answer"
        ),
    )
    rag_prompt_version: Literal["1", "2"] = Field(
        default="1",
        description=(
            "Prompt for answers: 2 asks for inline citations and a status (answered, partial, "
            "conflicting, insufficient) and returns citations and checked claims; 1 is the "
            "plain prompt of earlier releases"
        ),
    )
    claim_verification: Literal["lexical", "llm"] = Field(
        default="lexical",
        description=(
            "How the claims of an answer are checked (prompt version 2): lexical compares words, "
            "numbers and negation at no cost; llm asks the configured model, which understands "
            "paraphrases and costs a second call per answer"
        ),
    )
    withhold_unsupported_answers: bool = Field(
        default=False,
        description=(
            "Refuse instead of returning an answer of which no claim has any support in the "
            "documents (prompt version 2)"
        ),
    )
    llm_timeout: float = Field(
        default=30.0,
        gt=0.0,
        description="HTTP client timeout in seconds for LLM generation requests",
    )
    indexing_batch_size: int = Field(
        default=32,
        gt=0,
        description="Default batch size for chunk embedding and upserting",
    )
    index_state_file: str = Field(
        default=".ragforge/index_state.json",
        description="Path to JSON file tracking document indexing state and content hashes",
    )
    # Reranking Settings (Stage 10)
    reranking_enabled: bool = Field(
        default=False,
        description="Whether retrieval reranking is enabled before context assembly",
    )
    reranker_provider: str = Field(
        default="deterministic",
        description=(
            "Reranker: cross_encoder (a local transformer model, see docs/evaluation.md) or "
            "deterministic (word overlap, for tests)"
        ),
    )
    reranker_model: str = Field(
        default="Xenova/ms-marco-MiniLM-L-6-v2",
        description=(
            "FastEmbed cross-encoder of the cross_encoder reranker. It uses the cache "
            "directory and threads of the embedding model"
        ),
    )
    reranker_weight: float = Field(
        default=0.5,
        gt=0,
        le=1,
        description=(
            "Share of the cross-encoder in the final score; the rest is the retrieval score "
            "(1 = the model alone decides)"
        ),
    )
    rerank_timeout_seconds: float = Field(
        default=5.0,
        gt=0,
        description="Longest wait for the reranker; then the retrieval order is used",
    )
    rerank_candidate_k: int = Field(
        default=20,
        gt=0,
        description="Best retrieved chunks given to the reranker; its cost grows with them",
    )
    rerank_top_k: int = Field(
        default=5,
        gt=0,
        description="Final number of top reranked chunks to select for RAG context",
    )

    # Hybrid Retrieval Settings (Stage 11)
    hybrid_enabled: bool = Field(
        default=False,
        description="Enable hybrid retrieval (dense + lexical BM25 with score fusion)",
    )
    default_search_strategy: SearchStrategy = Field(
        default=SearchStrategy.DENSE,
        description=(
            "Default retrieval search strategy when omitted from requests "
            "('dense', 'sparse', or 'hybrid')"
        ),
    )
    lexical_index_file: str = Field(
        default=".ragforge/lexical_index.json",
        description="Path to JSON file persisting lexical BM25 index state and chunks",
    )
    fusion_strategy: str = Field(
        default="rrf",
        description=(
            "How hybrid retrieval combines both channels: rrf (reciprocal ranks) or "
            "relative_score (scores scaled to 0..1 per query)"
        ),
    )
    rrf_k: int = Field(
        default=60,
        gt=0,
        description="Rank smoothing constant k for reciprocal rank fusion",
    )
    rrf_dense_weight: float = Field(
        default=1.0,
        ge=0.0,
        description="Weight of the dense channel in hybrid fusion (both strategies)",
    )
    rrf_lexical_weight: float = Field(
        default=1.0,
        ge=0.0,
        description="Weight of the lexical channel in hybrid fusion (both strategies)",
    )
    lexical_ranking: Literal["ts_rank_cd", "ts_rank", "two_stage", "weighted"] = Field(
        default="weighted",
        description=(
            "PostgreSQL full-text ranking for tenant lexical search: weighted (word rarity, "
            "frequency and proximity), ts_rank_cd (cover density, proximity-aware), ts_rank "
            "(frequency only) or two_stage (ts_rank pre-selects lexical_rerank_candidates, "
            "ts_rank_cd orders them). Tenant/generation filtering is identical for all"
        ),
    )
    lexical_rank_normalization: int = Field(
        default=0,
        ge=0,
        le=63,
        description="PostgreSQL ts_rank/ts_rank_cd normalization bit mask (0 = none)",
    )
    lexical_rerank_candidates: int = Field(
        default=200,
        ge=1,
        description="Matches ordered by proximity in the two_stage and weighted lexical ranking",
    )
    hybrid_candidate_k: int = Field(
        default=20,
        gt=0,
        description="Candidate pool size retrieved from hybrid channels prior to top-k selection",
    )

    # API abuse protection (M1.9). Request limits are per API process: with N processes a
    # tenant can reach N times the configured rate, so the edge proxy remains the place for
    # a global limit. 0 disables an individual limit.
    max_request_body_bytes: int = Field(
        default=10 * 1024 * 1024,
        ge=1024,
        description="Largest accepted HTTP request body; larger bodies get 413 unread",
    )
    request_body_timeout_seconds: float = Field(
        default=30.0,
        gt=0.0,
        description="Time allowed to receive a complete request body (slow uploads get 408)",
    )
    max_document_chars: int = Field(
        default=2_000_000,
        ge=1,
        description="Largest document content accepted by POST /ingest, in characters",
    )
    max_metadata_bytes: int = Field(
        default=16 * 1024,
        ge=2,
        description="Largest document metadata object, as serialized JSON bytes",
    )
    max_question_chars: int = Field(
        default=4_000,
        ge=1,
        description="Longest question accepted by POST /query, in characters",
    )
    # Files: PDF, DOCX, HTML, Markdown and text (M2.4). Each is parsed in a process of its own.
    uploads_enabled: bool = Field(
        default=True,
        description="Accept files (POST /ingest/files and /documents/preview). When false "
        "they get 503; questions, answers and JSON text ingestion go on",
    )
    extraction_max_file_bytes: int = Field(
        default=10 * 1024 * 1024,
        ge=1024,
        description="Largest file that is extracted; uploads are also bound by "
        "max_request_body_bytes",
    )
    extraction_max_pages: int = Field(
        default=500, ge=1, description="Most pages a PDF may have to be extracted"
    )
    extraction_timeout_seconds: float = Field(
        default=120.0,
        gt=0.0,
        description="Longest extraction of one file (a dense PDF takes about 0.5 s per page); "
        "then the process is ended and the file refused",
    )
    extraction_max_memory_mb: int = Field(
        default=192,
        ge=128,
        description="Memory one extraction process may allocate (enforced on Linux). Reports "
        "of 130 pages need up to 128; OCR needs about 1024",
    )
    extraction_reserved_memory_mb: int = Field(
        default=640,
        ge=0,
        description="Memory of the container kept for the service itself (embedding model, "
        "requests, uploads). Extractions share the rest: if it is too small, fewer run at "
        "once than configured",
    )
    extraction_max_blocks: int = Field(
        default=50_000,
        ge=1,
        description="Most paragraphs, headings, lists and tables one file may have; each costs "
        "the API about 1 KB of memory",
    )
    extraction_max_concurrent: int = Field(
        default=2,
        ge=1,
        description="Files one API process extracts at the same time. One tenant never takes "
        "all of several places",
    )
    extraction_max_per_tenant: int = Field(
        default=4,
        ge=0,
        description="Files of one tenant that are extracted or wait, per API process; further "
        "uploads of that tenant get 429",
    )
    extraction_queue_timeout_seconds: float = Field(
        default=30.0,
        gt=0.0,
        description="Longest wait of a file for its extraction to begin; then the upload gets 503",
    )
    extraction_max_waiting: int = Field(
        default=8,
        ge=0,
        description="Files that may wait for extraction; further uploads get 503",
    )
    extraction_sandbox: Literal["auto", "required"] = Field(
        default="auto",
        description="Each extraction process is cut off from files, network and other processes "
        "by the Linux kernel (Landlock and seccomp). Where the kernel cannot: auto extracts "
        "without that protection and logs a warning, required refuses files with 503",
    )
    ocr_enabled: bool = Field(
        default=False,
        description="Recognize text on scanned PDF pages (needs the 'ocr' extra; takes "
        "seconds per page)",
    )
    ocr_max_pages: int = Field(
        default=20, ge=1, description="Most pages recognized per document; others stay without text"
    )
    structure_chunk_chars: int = Field(
        default=1_200,
        ge=200,
        le=8_000,
        description="Largest chunk of an extracted file, in characters without the title and "
        "headings put in front. Changing it indexes files again when they are next ingested",
    )
    structure_chunk_overlap: int = Field(
        default=150,
        ge=0,
        description="Characters repeated where a long paragraph is divided",
    )
    api_replicas: int = Field(
        default=1,
        ge=1,
        description="API processes behind the load balancer. Each enforces its share of the "
        "RATE_LIMIT_* settings and of MAX_CONCURRENT_QUERIES_PER_TENANT, so that together they "
        "never admit more than configured",
    )
    rate_limit_query_per_minute: int = Field(
        default=300, ge=0, description="Queries per tenant per minute, by all API processes"
    )
    rate_limit_ingest_per_minute: int = Field(
        default=1_200, ge=0, description="Ingest requests per tenant per minute, by all processes"
    )
    rate_limit_other_per_minute: int = Field(
        default=600,
        ge=0,
        description="Delete, job-status and replay requests per tenant per minute, all processes",
    )
    rate_limit_auth_failures_per_minute: int = Field(
        default=60,
        ge=0,
        description=(
            "Failed authentications per client address per minute, by all processes; further "
            "requests from that address get 429 before any credential lookup"
        ),
    )
    max_concurrent_queries_per_tenant: int = Field(
        default=16,
        ge=0,
        description="Queries one tenant may have in flight in all API processes",
    )
    tenant_max_documents: int = Field(
        default=100_000, ge=0, description="Live documents one tenant may store"
    )
    tenant_max_collections: int = Field(
        default=100, ge=0, description="Collections one tenant may own"
    )
    tenant_max_pending_events: int = Field(
        default=20_000,
        ge=0,
        description="Unindexed events one tenant may queue before ingestion answers 429",
    )
    tenant_usage_cache_seconds: float = Field(
        default=5.0,
        ge=0.0,
        description=(
            "How long measured tenant usage is reused. Quotas are soft: they can be "
            "exceeded by what one tenant ingests within this window"
        ),
    )
    query_timeout_seconds: float = Field(
        default=60.0,
        gt=0.0,
        description="Total time one query may take, LLM fallback included, before 504",
    )
    metrics_token: SecretStr | None = Field(
        default=None,
        description=(
            "Bearer token for GET /metrics. In production/staging the endpoint does not "
            "exist (404) until this is set"
        ),
    )
    metrics_backlog_cache_seconds: float = Field(
        default=15.0,
        ge=0.0,
        description="How long the PostgreSQL backlog gauges on /metrics are reused",
    )
    backup_status_file: str | None = Field(
        default=None,
        description="File that deploy/backup writes after every successful backup. /metrics then "
        "reports its age, so that a missing backup raises an alert. Leave it unset with managed "
        "backups",
    )
    allow_insecure_transport: bool = Field(
        default=False,
        description=(
            "Accept unencrypted PostgreSQL, Qdrant and Kafka connections in production/"
            "staging. Only for services on a private network that nothing else can reach"
        ),
    )

    # Distributed Event-Driven Indexing Settings (M1.2)
    kafka_bootstrap_servers: str = Field(
        default="localhost:9092",
        description="Comma-separated Kafka bootstrap broker addresses",
    )
    kafka_indexing_topic: str = Field(
        default="ragforge.indexing.events.v1",
        description="Kafka topic carrying versioned indexing lifecycle events",
    )
    kafka_dlq_topic: str = Field(
        default="ragforge.indexing.dlq.v1",
        description="Kafka dead-letter topic for unrecoverable or exhausted indexing events",
    )
    kafka_consumer_group: str = Field(
        default="ragforge-indexing-workers",
        description="Kafka consumer group identifier for distributed indexing workers",
    )
    kafka_client_id: str = Field(
        default="ragforge",
        description="Kafka client identifier reported to brokers",
    )
    kafka_security_protocol: Literal["PLAINTEXT", "SSL", "SASL_PLAINTEXT", "SASL_SSL"] = Field(
        default="PLAINTEXT",
        description="Kafka transport security; production needs SSL or SASL_SSL",
    )
    kafka_sasl_mechanism: Literal["PLAIN", "SCRAM-SHA-256", "SCRAM-SHA-512"] = Field(
        default="SCRAM-SHA-512",
        description="SASL mechanism used when kafka_security_protocol is SASL_*",
    )
    kafka_sasl_username: str | None = Field(default=None, description="Kafka SASL username")
    kafka_sasl_password: SecretStr | None = Field(default=None, description="Kafka SASL password")
    kafka_ssl_ca_file: str | None = Field(
        default=None, description="CA bundle for Kafka TLS (default: system trust store)"
    )
    kafka_auto_create_topics: bool = Field(
        default=True,
        description=(
            "Create missing topics at worker start. Disable when topics are provisioned "
            "separately (managed clusters, least-privilege credentials)"
        ),
    )
    kafka_replication_factor: int = Field(
        default=1,
        ge=-1,
        le=15,
        description="Replication factor of topics RAGForge creates (-1 = broker default)",
    )
    kafka_topic_partitions: int = Field(
        default=3,
        ge=1,
        le=1024,
        description=(
            "Partitions for the indexing and DLQ topics when RAGForge creates them. Caps "
            "useful indexing workers per consumer group (M1.7: drain rate scaled ~linearly "
            "up to the partition count). Applies only at creation; existing topics are "
            "never altered."
        ),
    )
    outbox_poll_interval_seconds: float = Field(
        default=0.5,
        gt=0.0,
        description="Outbox publisher polling interval in seconds when queue is idle",
    )
    outbox_batch_size: int = Field(
        default=32,
        ge=1,
        description="Maximum outbox events claimed per publisher poll cycle",
    )
    outbox_lease_seconds: float = Field(
        default=30.0,
        gt=0.0,
        description="Lease duration in seconds for claimed outbox events",
    )
    outbox_retry_base_seconds: float = Field(
        default=1.0,
        gt=0.0,
        description="Base exponential backoff delay in seconds for outbox publication retries",
    )
    outbox_retry_max_seconds: float = Field(
        default=60.0,
        gt=0.0,
        description="Maximum exponential backoff delay in seconds for outbox publication retries",
    )
    outbox_fair_scheduling: bool = Field(
        default=True,
        description=(
            "Claim outbox events round-robin across tenants (per-tenant order kept) instead "
            "of global FIFO, so one tenant's backlog cannot monopolize publishing"
        ),
    )
    outbox_max_inflight_events: int = Field(
        default=64,
        ge=0,
        description=(
            "Admission control: publish only while fewer than this many published events "
            "are unprocessed by the indexing consumer group, keeping the backlog in "
            "PostgreSQL where it is scheduled fairly (0 disables). Size it about "
            "2 x indexing workers x worker batch size: smaller starves workers, larger "
            "lets a burst queue in Kafka's FIFO again (M1.8: 512 gave no fairness gain)"
        ),
    )
    outbox_outage_backoff_max_seconds: float = Field(
        default=10.0,
        gt=0.0,
        description=(
            "Maximum publisher backoff while the event transport (Kafka) is unavailable; "
            "bounds the extra delay before the backlog drains once the broker returns"
        ),
    )
    outbox_backlog_probe_interval_seconds: float = Field(
        default=0.5,
        ge=0.0,
        description=(
            "Minimum seconds between consumer-lag probes for admission control; between "
            "probes the publisher admits against the last lag plus what it published since, "
            "so admitted throughput is at most about max_inflight_events / interval"
        ),
    )
    worker_max_retries: int = Field(
        default=3,
        ge=1,
        description="Maximum transient retries per consumed indexing event before DLQ routing",
    )
    worker_retry_base_seconds: float = Field(
        default=0.5,
        gt=0.0,
        description="Base backoff delay in seconds for transient worker processing failures",
    )
    worker_retry_max_seconds: float = Field(
        default=15.0,
        gt=0.0,
        description="Maximum backoff delay in seconds for transient worker processing failures",
    )
    worker_poll_timeout_ms: int = Field(
        default=500,
        ge=10,
        description="Kafka poll timeout in milliseconds per worker iteration",
    )
    worker_batch_size: int = Field(
        default=32,
        ge=1,
        description="Maximum Kafka records polled and committed per worker batch",
    )
    worker_metrics_log_interval_seconds: float = Field(
        default=60.0,
        ge=0.0,
        description=(
            "Seconds between structured metrics snapshot logs from the indexing worker and "
            "outbox publisher (0 disables)"
        ),
    )
    worker_heartbeat_file: str | None = Field(
        default=None,
        description=(
            "File touched on every worker loop iteration; a container health check reports "
            "the process dead when it is too old"
        ),
    )
    reconcile_interval_seconds: float = Field(
        default=60.0,
        gt=0.0,
        description="Interval in seconds between periodic PostgreSQL-Qdrant reconciliations",
    )
    reconcile_batch_size: int = Field(
        default=100,
        ge=1,
        description="Batch size used during Qdrant point identity scrolling and repairs",
    )

    # Tenant API authentication. Managed (database-backed) credentials are the primary
    # mechanism; ``tenant_api_keys`` is the deprecated static mapping kept for transition.
    api_auth_required: bool | None = Field(
        default=None,
        description=(
            "Require an API key on tenant endpoints. Always on in production/staging (an "
            "explicit false is rejected there); in development/test it defaults to on only "
            "when static keys are configured."
        ),
    )
    allow_static_api_keys: bool = Field(
        default=False,
        description=(
            "DEPRECATED transition switch. In production/staging the static tenant_api_keys "
            "mapping is refused at startup unless this is true. Development/test always "
            "accept configured static keys."
        ),
    )
    api_key_last_used_interval_seconds: int = Field(
        default=60,
        ge=0,
        le=86_400,
        description="Minimum seconds between last_used_at writes for one credential.",
    )
    tenant_api_keys: dict[str, SecretStr] = Field(
        default_factory=dict,
        description=(
            "DEPRECATED static mapping tenant UUID -> API key (distinct per tenant). Grants "
            "every scope. Replace with managed keys ('ragforge api-keys create')."
        ),
    )

    @field_validator("tenant_api_keys")
    @classmethod
    def validate_tenant_api_keys(cls, v: dict[str, SecretStr]) -> dict[str, SecretStr]:
        """Normalize tenant UUID keys and reject empty secrets."""
        from uuid import UUID

        normalized: dict[str, SecretStr] = {}
        seen_secrets: set[str] = set()
        for raw_tenant, secret in v.items():
            try:
                tenant_key = str(UUID(str(raw_tenant)))
            except ValueError as exc:
                raise ValueError(
                    f"tenant_api_keys key '{raw_tenant}' is not a valid tenant UUID."
                ) from exc
            if not secret.get_secret_value().strip():
                raise ValueError(f"tenant_api_keys entry for tenant {tenant_key} is empty.")
            if secret.get_secret_value() in seen_secrets:
                # A key is the tenant identity; sharing one would make identity ambiguous.
                raise ValueError("tenant_api_keys must assign a distinct API key to each tenant.")
            if secret.get_secret_value().startswith("rfk_"):
                raise ValueError(
                    "tenant_api_keys entries may not use the managed 'rfk_' key format."
                )
            seen_secrets.add(secret.get_secret_value())
            normalized[tenant_key] = secret
        return normalized

    @field_validator("embedding_provider", mode="before")
    @classmethod
    def normalize_embedding_provider(cls, v: Any) -> Any:
        """Normalize embedding provider string before Literal validation."""
        if isinstance(v, str):
            return v.strip().lower()
        return v

    @field_validator("default_search_strategy", mode="before")
    @classmethod
    def normalize_default_search_strategy(cls, v: Any) -> Any:
        """Normalize default_search_strategy string before Enum validation."""
        if isinstance(v, str):
            return v.strip().lower()
        return v

    @field_validator("fusion_strategy")
    @classmethod
    def validate_fusion_strategy(cls, v: str) -> str:
        """Validate that the configured fusion strategy is currently supported."""
        strategy = v.strip().lower()
        if strategy not in ("rrf", "relative_score"):
            raise ValueError(
                f"Unsupported fusion strategy '{v}'. Supported: 'rrf', 'relative_score'."
            )
        return strategy

    @model_validator(mode="after")
    def validate_structure_chunks(self) -> "Settings":
        if self.structure_chunk_overlap > self.structure_chunk_chars // 2:
            raise ValueError(
                "structure_chunk_overlap must be at most half of structure_chunk_chars."
            )
        return self

    @model_validator(mode="after")
    def validate_search_strategy_configuration(self) -> "Settings":
        """Reject hybrid/sparse default search strategy when hybrid retrieval is disabled."""
        if (
            self.default_search_strategy in (SearchStrategy.HYBRID, SearchStrategy.SPARSE)
            and not self.hybrid_enabled
        ):
            raise ValueError(
                f"default_search_strategy='{self.default_search_strategy.value}' requires "
                "hybrid_enabled=True."
            )
        return self

    @model_validator(mode="after")
    def validate_api_auth_configuration(self) -> "Settings":
        """Production-like environments can never run with authentication weakened."""
        if is_production_like(self.env):
            if self.api_auth_required is False:
                raise ValueError(f"api_auth_required=false is not allowed when env='{self.env}'.")
            if self.tenant_api_keys and not self.allow_static_api_keys:
                raise ValueError(
                    "Static tenant_api_keys are deprecated and refused when "
                    f"env='{self.env}'. Issue managed keys with 'ragforge api-keys create', "
                    "or set RAGFORGE_ALLOW_STATIC_API_KEYS=true for a temporary transition."
                )
        return self

    def llm_models_without_price(self) -> list[str]:
        """Models that would be asked and have no entry in ``llm_prices``."""
        fallback = (self.llm_fallback_provider or "").strip().lower()
        keys = {"openai": self.openai_api_key, "groq": self.groq_api_key}
        used = [f"{self.llm_provider.strip().lower()}/{self.llm_model}"]
        if unwrap_secret(keys.get(fallback)) is not None:
            used.append(f"{fallback}/{self.llm_fallback_model}")
        known = {name.casefold() for name in self.llm_prices}
        return [name for name in used if name.casefold() not in known]


def is_production_like(env: str) -> bool:
    """Environments that must fail closed (no unauthenticated access, ever)."""
    return env in ("production", "staging")


def api_auth_required(settings: Settings) -> bool:
    """Whether a request without an API key must be rejected."""
    if is_production_like(settings.env):
        return True
    if settings.api_auth_required is not None:
        return settings.api_auth_required
    return bool(settings.tenant_api_keys)


def static_api_keys_enabled(settings: Settings) -> bool:
    """Whether the deprecated static key mapping may authenticate requests."""
    if not settings.tenant_api_keys:
        return False
    return settings.allow_static_api_keys or not is_production_like(settings.env)


def resolve_vector_dimension(
    settings: Settings,
    embedding_provider: BaseEmbeddingProvider,
    provider_override: str | None = None,
) -> int:
    """Resolve and validate vector dimensionality across embedding provider and vector store."""
    effective_provider = (
        (provider_override if provider_override is not None else settings.embedding_provider)
        .strip()
        .lower()
    )
    if effective_provider not in ("deterministic", "fastembed"):
        raise ValueError(
            f"Unsupported embedding provider '{effective_provider}'. "
            "Supported providers: 'deterministic', 'fastembed'."
        )

    raw_dim = getattr(embedding_provider, "dimension", None)
    provider_dim = raw_dim if isinstance(raw_dim, int) and not isinstance(raw_dim, bool) else None
    if provider_dim is not None and provider_dim <= 0:
        raise ValueError(
            f"Embedding provider '{effective_provider}' reported invalid dimension: {provider_dim}."
        )

    if effective_provider == "fastembed":
        resolved_dim = (
            provider_dim if provider_dim is not None else settings.qdrant_vector_dimension
        )
        explicit_dim_set = "qdrant_vector_dimension" in settings.model_fields_set
        if (
            explicit_dim_set
            and provider_dim is not None
            and settings.qdrant_vector_dimension != provider_dim
        ):
            raise VectorDimensionMismatchError(
                f"Configured qdrant_vector_dimension ({settings.qdrant_vector_dimension}) "
                f"does not match FastEmbed model '{settings.embedding_model}' dimension "
                f"({provider_dim})."
            )
        return resolved_dim

    if provider_dim is not None and provider_dim != settings.qdrant_vector_dimension:
        raise VectorDimensionMismatchError(
            f"Deterministic embedding provider dimension ({provider_dim}) does not match "
            f"configured qdrant_vector_dimension ({settings.qdrant_vector_dimension})."
        )
    return provider_dim if provider_dim is not None else settings.qdrant_vector_dimension


@lru_cache
def get_settings() -> Settings:
    """Returns a cached Settings instance.

    ``RAGFORGE_SECRETS_DIR`` names a directory with one file per setting (file name =
    environment variable name), as mounted by Docker and Kubernetes secrets. Environment
    variables win over files.
    """
    secrets_dir = os.environ.get("RAGFORGE_SECRETS_DIR")
    if not secrets_dir:
        return Settings()
    if not os.path.isdir(secrets_dir):
        raise ConfigurationError("RAGFORGE_SECRETS_DIR is not a directory.")
    return Settings(_secrets_dir=secrets_dir)  # type: ignore[call-arg]
