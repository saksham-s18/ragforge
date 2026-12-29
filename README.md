# RAGForge

RAGForge is a production-oriented Agentic Retrieval-Augmented Generation (RAG) platform designed to bridge the gap between simple proof-of-concept chatbots and resilient enterprise information retrieval systems. The platform delivers end-to-end multi-format document ingestion, deterministic chunking, vector indexing in Qdrant, hybrid retrieval, provider-agnostic LLM synthesis with automatic failover, and application-managed citation tracking.

## Architecture & RAG Query Flow

```
User Question
      ↓
RetrievalService (Candidate Generation: Query Embedding + Vector Search, top_k = candidate_k)
      ↓
Candidate Retrieved Chunks (Initial Vector Similarity Scores)
      ↓
Reranker Layer (BaseReranker: Deterministic Lexical Scoring / Cross-Encoder)
      ↓
Top-K Ranked Chunks (Relevance Re-scoring & Provenance Preserved, top_k = final_k)
      ↓
Deterministic Context & Prompt Construction (PromptBuilder)
      ↓
RAG Generation Service
      ↓
LLM Provider Router (LLMRouter)
      ↓
┌───────────────────────────────────────┐
│ Groq Primary (openai/gpt-oss-120b)    │
└───────────────────┬───────────────────┘
                    │ Fallback-eligible failure (timeout, 5xx, rate-limit)
                    ↓
┌───────────────────────────────────────┐
│ OpenAI Backup (gpt-6-luna)            │
└───────────────────┬───────────────────┘
                    ↓
Grounded Answer + Application-Managed Source References
```

## Key Capabilities (Stage 8)

1. **Provider-Agnostic LLM Port (`BaseLLMProvider`)**:
   - Complete abstraction of LLM generation behind a clean async port interface (`src/ragforge/ports/llm.py`).
   - Domain models: `GenerationRequest`, `GenerationResponse`, and `LLMUsage`.
   - Zero vendor-specific SDK imports leak into domain, ports, or generation service layers.

2. **Groq Primary Adapter (`GroqLLMProvider`)**:
   - Ultra-fast inference powered by the official async Groq SDK (`AsyncGroq`).
   - Default flagship model: `openai/gpt-oss-120b`.
   - Full support for configurable timeout, sampling temperature, max output tokens, and granular exception mapping.

3. **OpenAI Fallback Adapter (`OpenAILLMProvider`)**:
   - Enterprise-grade backup provider using official async OpenAI SDK (`AsyncOpenAI`).
   - Default model: `gpt-6-luna`.
   - Configurable generation parameters and complete isolation within the adapter layer.

4. **Resilient Provider Router & Controlled Fallback (`LLMRouter`)**:
   - Automatically attempts generation with the primary provider (Groq by default).
   - If a transient or capacity error occurs (e.g. `LLMRateLimitError`, `LLMTimeoutError`, `LLMConnectionError`, or HTTP 503 `LLMProviderUnavailableError`), the router seamlessly invokes the configured fallback provider (OpenAI).
   - **Fast-Fail on Non-Transient Errors**: Programming errors, configuration errors (`LLMConfigurationError`), and authentication failures (`LLMAuthenticationError`) never trigger fallback and fail immediately with sanitized logs.
   - Comprehensive error reporting via `AllLLMProvidersFailedError` when both providers fail.

5. **Grounded Prompt Construction (`PromptBuilder`)**:
   - Strict system instructions instructing the LLM to rely solely on provided context.
   - Treats retrieved document text as evidence, never as directives, against prompt injection.
   - Explicit instructions to acknowledge uncertainty if context is insufficient.

6. **Application-Managed Source / Citation Mapping**:
   - **The LLM never generates document or chunk IDs.** With prompt version 2 it cites the numbers of the documents it was given.
   - Provenance is maintained deterministically by RAGForge:
     - Document UUID
     - Chunk UUID
     - Source file path & section header
     - Character offsets (`start_char_idx`, `end_char_idx`)
     - Relevance similarity score
     - Verifiable content snippet

7. **FastAPI Query Endpoint (`POST /api/v1/query`)**:
   - Production HTTP API endpoint accepting natural language questions and returning grounded answers with structured source references.

## Files, Cited Answers and Usage (M2.3 – M2.6)

- **[Files](docs/documents.md)**: upload PDF, DOCX, HTML, Markdown and text. Pages, headings and
  tables are kept, chunks follow them, and unchanged files are skipped. Files are parsed in separate
  processes with limits on size, pages, time and number, which share the memory of the container
  and take turns between tenants. `RAGFORGE_UPLOADS_ENABLED=false` switches uploads off without
  affecting answers. OCR is optional.
- **[Cited answers](docs/documents.md#answers-with-citations)**: with `RAGFORGE_RAG_PROMPT_VERSION=2`,
  answers cite document, page and section, say whether they are complete, and every sentence is
  compared with the documents.
- **[Usage](docs/usage.md)**: requests, latency, tokens and estimated cost per tenant and API key,
  through the API, the command line and Prometheus. `ragforge ops diagnose` names problems and the
  next step.
- **[Measurements](docs/evaluation.md#real-documents)** on real government documents and with a real
  language model, including what does not work well yet.

## Operation (M2.7)

- **[Monitoring](docs/operations.md)**: Prometheus rules with an action for every alert, and
  Alertmanager. The receivers have to be configured for each deployment.
- **Backups**: encrypted PostgreSQL backups, taken before every schema change, with a tested restore.
- **LLM failover**: a provider that keeps failing is paused and tried again by itself.
- **[Several API containers](docs/capacity.md)**: tenant limits apply to all of them together.

All of this was rehearsed on one machine with a simulated LLM, not in a production environment.

## Security and Production Readiness (M2.8)

- **[Security review](docs/security.md)**: trust boundaries, findings, known vulnerabilities of the image.
- **Sandbox** for uploaded files: the parser reaches neither secrets nor the network.
- **[Daily LLM budgets](docs/capacity.md#cost)** for the deployment and per tenant.
- **Checks for the operator**: `ragforge ops tls`, `ragforge ops llm`, `deploy/test_alerts.sh`.
- **[Checklist](docs/production-readiness.md)** of what is still to be shown on the real host.

```bash
ragforge documents inspect report.pdf      # what would be stored, without storing it
curl -X POST "http://localhost:8000/api/v1/ingest/files?source_path=report.pdf" \
  -H "X-API-Key: $KEY" --data-binary @report.pdf
```

---

## Retrieval Evaluation (Stage 9)

RAGForge measures retrieval and answer quality with versioned question sets, on an index in memory
or on a real tenant collection:

```bash
uv run ragforge evaluate datasets
uv run ragforge evaluate run handbook/dev -s hybrid -s hybrid-score --provider fastembed --markdown report.md
uv run ragforge evaluate answers handbook/dev -s hybrid
```

It compares strategies question by question with confidence intervals, and needs no LLM.
**[docs/evaluation.md](docs/evaluation.md) describes datasets, metrics, results and recommended
settings.** The rest of this section covers the older `evaluate retrieval` command, which still
works.

### Evaluation Architecture

```
Evaluation Dataset (JSON / JSONL)
        ↓
Evaluation Runner (EvaluationRunner / RetrievalEvaluationService)
        ↓
Retrieval Service (RetrievalService)
        ↓
Vector Store (InMemoryVectorStore / QdrantVectorStore)
        ↓
Retrieved Results (RetrievedChunk models + provenance)
        ↓
Metrics (Recall@K, Precision@K, MRR)
```

### Metrics Implemented
- **Recall@K**: Proportion of expected relevant target chunks retrieved in the top K positions.
- **Precision@K**: Proportion of retrieved chunks in top K that match expected targets.
- **Mean Reciprocal Rank (MRR)**: Evaluates the rank of the first relevant retrieved chunk across all queries ($1 / \text{rank}^*$).

### Dataset Schema
Datasets can be formatted as standard JSON or JSON Lines (`.jsonl`). Each evaluation case defines:
- `question`: Natural language test question.
- `expected_answer`: Ground truth answer string.
- `expected_facts`: Key factual statements expected in the answer.
- `expected_sources`: Source document filenames, paths, or document titles.
- `expected_chunks`: Verifiable chunk text snippets, hashes, or UUIDs.

Example:
```json
{
  "name": "ragforge_retrieval_benchmark",
  "cases": [
    {
      "id": "case_1",
      "question": "What is the primary LLM provider used by RAGForge?",
      "expected_answer": "RAGForge uses Groq as its primary LLM provider.",
      "expected_sources": ["ragforge_test.md"],
      "expected_chunks": ["RAGForge uses Groq as its primary LLM provider"]
    }
  ]
}
```

### Evaluation CLI Command

Evaluate retrieval against an evaluation dataset:

```bash
# Offline evaluation with in-memory store and on-the-fly indexing:
uv run ragforge evaluate retrieval test_documents/retrieval_eval_dataset.json --in-memory --index-path test_documents/ragforge_test.md

# Evaluate against an existing Qdrant collection:
uv run ragforge evaluate retrieval test_documents/retrieval_eval_dataset.json --collection ragforge_chunks

# Export results as JSON:
uv run ragforge evaluate retrieval test_documents/retrieval_eval_dataset.json --in-memory --index-path test_documents/ragforge_test.md --json
```

Example Output:
```
======================================================
 RAGFORGE RETRIEVAL EVALUATION REPORT
======================================================
 Dataset:      test_documents/retrieval_eval_dataset.json
 Provider:     deterministic
 Store:        in-memory
 Duration:     0.0014s
------------------------------------------------------
Evaluation Report
-----------------
Cases: 5
Recall@1: 1.0000
Recall@3: 1.0000
Recall@5: 1.0000
Precision@5: 0.2400
MRR: 1.0000
======================================================
```

---

## Retrieval Reranking

An optional second stage reads the best candidates again and puts the most relevant ones first.
It is off by default.

| `RAGFORGE_RERANKER_PROVIDER` | What it does | Measured effect on nDCG@5 (held-out questions) |
| :--- | :--- | :--- |
| `cross_encoder` | a local transformer model reads question and chunk together; CPU only, about 80 MB | with score fusion 0.682 → 0.712 on SciFact, 0.839 → 0.901 on the handbook; about 0.5 s per question |
| `deterministic` (default) | counts common words, for tests | 0.839 → 0.650 on the handbook: do not use it in production |

- `RAGFORGE_RERANK_CANDIDATE_K` limits how many chunks the reranker reads. Its cost grows with
  them; 10 were as good as 20.
- If the model fails or is too slow, the answer uses the retrieval order. A log warning and the
  metric `ragforge_rerank_failures_total` report it.
- The retrieval score (`score`) is kept; the reranker's result is `rerank_score`.
- A reranker only reorders chunks that were retrieved for the tenant. Anything else it returns is
  discarded.
- Other rerankers implement the `BaseReranker` port.

[docs/evaluation.md](docs/evaluation.md) has the recommended settings, all measurements and the
load one process can take.

---

## Configuration & Environment Variables

Configure RAGForge via `.env` or system environment variables. The most common settings
are below; [docs/configuration.md](docs/configuration.md) lists all of them.

| Variable | Default | Description |
| :--- | :--- | :--- |
| `RAGFORGE_LLM_PROVIDER` | `groq` | Primary LLM provider (`groq` or `openai`) |
| `RAGFORGE_LLM_MODEL` | `openai/gpt-oss-120b` | Model identifier for primary provider |
| `RAGFORGE_LLM_FALLBACK_PROVIDER` | `openai` | Optional fallback provider (`openai` or `groq`) |
| `RAGFORGE_LLM_FALLBACK_MODEL` | `gpt-6-luna` | Model identifier for fallback provider |
| `GROQ_API_KEY` | None | API key for Groq Cloud (or `RAGFORGE_GROQ_API_KEY`) |
| `OPENAI_API_KEY` | None | API key for OpenAI (or `RAGFORGE_OPENAI_API_KEY`) |
| `RAGFORGE_LLM_TEMPERATURE` | `0.0` | Sampling temperature for generation (0.0 = deterministic) |
| `RAGFORGE_LLM_MAX_TOKENS` | `4096` | Maximum output tokens per answer, reasoning included |
| `RAGFORGE_LLM_TIMEOUT` | `30.0` | Request timeout in seconds for upstream LLM calls |
| `RAGFORGE_QDRANT_URL` | `http://localhost:6333` | Endpoint for Qdrant vector database |
| `RAGFORGE_QDRANT_COLLECTION` | `ragforge_chunks` | Collection name for chunk vector index |
| `RAGFORGE_QDRANT_VECTOR_DIMENSION` | `64` (`.env.example`: `384`) | Vector dimension (must match effective embedding provider; auto-resolved for `fastembed` if unset) |
| `RAGFORGE_EMBEDDING_PROVIDER` | `deterministic` (`.env.example`: `fastembed`) | Dense embedding provider (`deterministic` or `fastembed`) |
| `RAGFORGE_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Model identifier when `RAGFORGE_EMBEDDING_PROVIDER=fastembed` |
| `RAGFORGE_HYBRID_ENABLED` | `false` | Enable persistent BM25 lexical index + RRF score fusion |
| `RAGFORGE_DEFAULT_SEARCH_STRATEGY` | `dense` | Default retrieval strategy (`dense`, `sparse`, or `hybrid`; `sparse` and `hybrid` require `RAGFORGE_HYBRID_ENABLED=true`) |
| `RAGFORGE_RERANKING_ENABLED` | `false` | Whether second-stage reranking is enabled |
| `RAGFORGE_FUSION_STRATEGY` | `rrf` | How hybrid search combines both channels (`rrf` or `relative_score`) |
| `RAGFORGE_RERANKER_PROVIDER` | `deterministic` | `cross_encoder` (recommended) or `deterministic` (for tests) |
| `RAGFORGE_RERANK_CANDIDATE_K` | `20` | Best retrieved chunks given to the reranker |
| `RAGFORGE_RERANK_TOP_K` | `5` | Final top reranked chunks selected for LLM context |

---

## Local Setup

### Prerequisites

- Python 3.12 or newer
- [`uv`](https://docs.astral.sh/uv/) (recommended)
- Docker & Docker Compose (for local Qdrant)

### Installation

1. Clone repository and install dependencies:
   ```bash
   uv sync
   ```

2. Configure environment:
   ```bash
   cp .env.example .env
   # Edit .env with your GROQ_API_KEY and optional OPENAI_API_KEY
   ```

3. Start storage services (Qdrant vector database and optional PostgreSQL 16):
   ```bash
   # Start Qdrant and PostgreSQL 16 (or run `docker compose up -d postgres` / `docker compose up -d qdrant` independently)
   docker compose up -d
   ```

4. Run PostgreSQL database migrations (when `RAGFORGE_DATABASE_URL` is configured):
   ```bash
   # PowerShell example:
   # $env:RAGFORGE_DATABASE_URL="postgresql+asyncpg://postgres:postgres@localhost:5432/ragforge"
   uv run alembic upgrade head
   ```

5. Index documents into Qdrant:
   ```bash
   uv run python -m ragforge.cli index path/to/docs/
   # Opt-in removal of state/index entries for files deleted from a directory:
   uv run python -m ragforge.cli index path/to/docs/ --prune
   ```

6. Launch the FastAPI server:
   ```bash
   uv run uvicorn ragforge.api.app:create_app --factory --reload --host 0.0.0.0 --port 8000
   ```

---

## API Usage Example

### POST /api/v1/query

Execute a grounded question-answering query against indexed documentation:

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How does RAGForge handle fallback between LLM providers?",
    "top_k": 3
  }'
```

#### Example Response:

```json
{
  "answer": "RAGForge uses an LLMRouter that dispatches requests to a primary provider (Groq) and automatically fails over to a backup provider (OpenAI) when transient errors, rate limits, or timeouts occur. Non-transient errors fail immediately.",
  "sources": [
    {
      "document_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
      "chunk_id": "f47ac10b-58cc-4372-a567-0e02b2c3d479",
      "source_path": "docs/architecture.md",
      "document_title": "Architecture Overview",
      "section_header": "LLM Provider Router",
      "page_number": null,
      "start_char_idx": 1420,
      "end_char_idx": 1850,
      "score": 0.8954,
      "content_snippet": "The LLMRouter routes requests to the primary provider and seamlessly invokes fallback..."
    }
  ],
  "provider": "groq",
  "model": "openai/gpt-oss-120b"
}
```

---

## Testing & Validation

The test suite runs 100% offline without requiring external network connectivity or real API keys.
It includes a [quality gate](docs/evaluation.md#quality-gate-in-ci) that fails when ranking gets
worse.

```bash
# Run complete test suite (unit tests with mocked SDKs)
uv run pytest -v

# Run lint checks
uv run ruff check .

# Check formatting
uv run ruff format --check .

# Run static type checking (strict mode)
uv run mypy
```

---

## Security Guidance

- **No Hardcoded Secrets**: Real API keys are never embedded in code, committed to Git, or included in default settings. Secret fields (`GROQ_API_KEY`, `OPENAI_API_KEY`, `RAGFORGE_QDRANT_API_KEY`, `RAGFORGE_DATABASE_URL`) are modeled with Pydantic `SecretStr` and unwrapped only at external client constructors.
- **Log & Error Sanitization**: LLM adapters and API domain error handlers sanitize all error messages and representations. Structured JSON logging captures tracebacks safely without leaking secrets.
- **Evidence Isolation**: The grounded prompt builder enforces that retrieved document contents are treated strictly as reference data, which makes prompt injection harder but not impossible. [What holds regardless of the model](docs/documents.md#text-in-documents-is-data).

---

## Core Reliability & Data Integrity (Stage 1)

1. **Embedding Dimension Resolution (`resolve_vector_dimension`)**:
   - Every `BaseEmbeddingProvider` exposes `.dimension`, allowing startup and CLI runs to validate vector dimensions deterministically.
   - If `RAGFORGE_QDRANT_VECTOR_DIMENSION` is unset and `fastembed` is selected, the actual model dimension (e.g. `384` for `BAAI/bge-small-en-v1.5`) is resolved automatically. Any explicit dimension mismatch (including via CLI `--provider`) raises `VectorDimensionMismatchError` immediately.

2. **API / CLI Consistency & Domain Error Handling**:
   - Domain exceptions (`RAGForgeError` subclasses) are mapped canonically in `ragforge.api.errors.map_domain_exception` and registered globally on FastAPI, ensuring dependency-time and route-time errors return sanitized JSON responses (e.g., `404`, `422`, `500`, `502`, `503`).
   - API (`get_indexing_service`) and CLI both wire `JsonFileIndexStateStore` (`state_file`), `BM25LexicalIndex`, `batch_size`, and `collection_name` consistently. CLI indexing exits non-zero on partial/total failures without mutating cached `Settings`.

3. **Compact BM25 Persistence (`version: 2`)**:
   - `BM25LexicalIndex` persists schema `version: 2`, stripping `dense_vector` and `sparse_vector` payloads and serializing chunks deterministically sorted by chunk UUID for substantially smaller files (~91% size reduction measured on 50 chunks x 384-d vectors).
   - Legacy `version: 1` files remain readable and can be migrated explicitly via `await lexical_index.migrate()` or on subsequent mutations. Corrupt or unsupported persistence files (in both `BM25LexicalIndex` and `JsonFileIndexStateStore`) raise `CorruptPersistenceError` and preserve original bytes on disk, and failed atomic writes preserve prior valid disk state.

4. **Source-Based Document Identity (`identity_version = 2`) & Safe Legacy Migration**:
   - Local file loaders assign deterministic UUIDv5 document IDs derived from canonicalized source paths (`canonicalize_source_path`, normalized separators and platform case sensitivity), preventing identical-content files at different paths from overwriting or deleting each other.
   - Legacy `identity_version = 1` content-hash records migrate on the next index pass without requiring `--force`. Whenever a legacy `document_id` is still shared by another unmigrated source or carries ambiguous foreign provenance, existing chunks are preserved safely and surfaced via warnings.

5. **Indexing Fingerprints, Single-Read Loading, & Opt-In Pruning**:
   - `IndexingService` reads each file once per pass through the loader so hashing and chunking operate on an identical snapshot.
   - Incremental skip checks verify `identity_version == 2`, `content_hash`, lexical presence, and an indexing fingerprint covering embedding provider/model/dimension, chunker/loader identity & parameters, and target `collection_name` (automatically disabling incremental skip for custom/opaque or non-JSON-native components lacking stable `fingerprint_payload()` metadata).
   - Directory discovery traverses internal directory and file symlinks within the target root safely using canonical path checks and inode cycle detection while skipping external and broken symlinks; top-level and traversal permission errors fail cleanly as `IngestionError`. Missing source files are pruned only when `prune_missing=True` / `--prune` is explicitly passed after a successful indexing pass (`result.is_success`), and permission errors abort pruning without data loss.

6. **Known Limitations**:
   - Multi-process concurrency: local file-backed adapters (`JsonFileIndexStateStore` and `BM25LexicalIndex`) are designed for single-writer workflows and do not use distributed locking across concurrent writer processes.
   - Cross-store atomicity: Qdrant vector upserts, BM25 lexical persistence, and JSON state writes run across separate storage backends using new-state-before-delete ordering, collection-scoped sidecar `.journal.json` replay for interrupted post-commit cleanup, and best-effort compensating rollback rather than distributed two-phase commit.
   - Live Qdrant integration tests require a reachable Qdrant instance and are skipped cleanly when offline or unconfigured.

---

## Distributed PostgreSQL + Outbox + Kafka + Qdrant Pipeline (M1.2)

RAGForge supports an asynchronous, event-driven indexing architecture that separates synchronous ACID ingestion from GPU/CPU embedding generation and derived vector storage:

```
POST /api/v1/ingest (or `ragforge index --distributed`)
  → Chunking outside DB TX
  → Single PostgreSQL TX: tenant/collection + document + document_version + chunks + indexing_job + outbox_event
  → 202 Accepted (HTTP)

OutboxPublisher (`ragforge worker outbox`)
  → Claims pending outbox rows via PostgreSQL `FOR UPDATE SKIP LOCKED` + worker leases
  → Publishes `EventEnvelope` to Kafka (`ragforge.indexing.events.v1`, `acks='all'`, idempotent producer)
  → Marks outbox `completed` only after broker acknowledgement (exponential backoff + jitter -> `dead_letter` + DLQ topic)

DistributedIndexingWorker (`ragforge worker indexing`)
  → Polls Kafka with `enable_auto_commit=False`
  → Loads authoritative chunks from PostgreSQL, embeds outside any DB TX (FastEmbed / Deterministic)
  → Upserts deterministic UUIDv5 Qdrant points (`collection_generation` + `document_generation` scoped) & verifies existence
  → Short PostgreSQL TX marks document/version `active` and completes linked job
  → Cleans up stale generations strictly `< min(active_document_generation)` for the active collection generation
  → Commits Kafka consumer offsets only after durable completion
```

### Architecture & Generation Model Decisions
- **`collection_generation` in Schema & Events**: `collection_generation` is modeled as an explicit column on `document_versions`, `chunks`, and `outbox_events` (Alembic migration `20261211_0002`) alongside `EventEnvelope.collection_generation` and Qdrant payload metadata/indexes (`tenant_id` with `is_tenant=True`, `collection_id`, `document_id`, `collection_generation`, `document_generation`).
- **Stale Worker & Migration Fencing**: Workers verify PostgreSQL collection/document generations before and during activation; newer writes or collection migrations prevent stale events from overwriting active state or deleting vectors of active/staged newer generations.
- **Reconciliation (`ragforge reconcile`)**: `QdrantReconciliationService` compares active PostgreSQL chunks against Qdrant point payloads to report `missing`, `stale`, and `orphaned` point IDs, with opt-in `--repair` while leaving newer staged generations untouched.
- **Redis Non-Requirement**: M1.2 intentionally operates without Redis; transactional durability, outbox claiming (`FOR UPDATE SKIP LOCKED`), lease fencing, and job state live in PostgreSQL.

### Docker Compose Profiles & CLI Commands
```bash
# Core storage services (PostgreSQL 16 + Qdrant)
docker compose up -d

# Core deployment without Kafka: storage + one-shot `migrate` + API
docker compose --profile core up -d

# Full distributed stack (adds Kafka KRaft, outbox-worker, indexing-worker)
docker compose --profile distributed up -d

# CLI worker & reconciliation operations
uv run ragforge index path/to/docs/ --distributed --tenant-slug default
uv run ragforge worker outbox
uv run ragforge worker indexing
uv run ragforge reconcile --tenant-slug default --repair
```

### API credentials (managed keys)

The `X-API-Key` header is the **only** source of tenant identity. Tenant, collection and
document IDs are deterministic and guessable, so they are never identity or
authorization: a `tenant_id`/`tenant_slug` in a body or query string is optional,
defaults to the key's tenant, and any mismatch is rejected with `403`.

Keys are managed in PostgreSQL (`api_credentials`, Alembic revision `20261214_0003`):

* **Format:** `rfk_<key_id>_<secret>`. `key_id` is 16 hex characters and is not secret
  (it is safe in logs and tickets). `secret` holds 256 random bits.
* **Storage:** only `SHA-256(key)` is stored, never the key. Verification is
  constant-time. Plaintext is printed once, at creation or rotation, and cannot be
  recovered.
* **Binding and scopes:** every key belongs to exactly one tenant and carries explicit
  scopes. There is no default scope.

  | Scope | Endpoint |
  |---|---|
  | `query` | `POST /query` |
  | `ingest` | `POST /ingest` |
  | `delete` | `DELETE /ingest/documents/{id}` |
  | `jobs:read` | `GET /jobs/{id}` |
  | `jobs:replay` | `POST /outbox/{id}/replay` |
* **Rejections:** keys that are malformed, unknown, wrong, revoked or expired, or whose
  tenant is no longer `active`, get the same generic `403`. Missing keys get `401`, and
  a valid key without the needed scope gets a `403` scope error. The precise reason goes
  only to logs, metrics (`api_auth_failures_total`, never labelled by tenant) and the
  `api_credential_events` audit table. Audit rows for one key's repeated failures are
  throttled to one per minute.
* **Revocation:** there is no cache, so a committed revocation applies to every request
  authenticated after it.
* **Last use:** `last_used_at` is updated at most once a minute per key
  (`RAGFORGE_API_KEY_LAST_USED_INTERVAL_SECONDS`).

**Administration** happens only through the CLI. Database access (`RAGFORGE_DATABASE_URL`)
is the administrative privilege; there are no HTTP admin endpoints. Run these commands
only from a trusted operator host.

```bash
# Provision: print the key once and hand it to the client over a secure channel.
ragforge api-keys create --tenant-slug acme --create-tenant --name search-frontend \
    --scope query --expires-in-days 90
ragforge api-keys list --tenant-slug acme            # never shows secrets

# Rotate without downtime: the new key inherits tenant, scopes and lifetime. The old key
# keeps working for the overlap, then expires.
ragforge api-keys rotate --tenant-slug acme --key-id <old_key_id> --overlap-hours 24
# Optional: once clients have switched, retire the old key before the overlap ends.
ragforge api-keys complete-rotation --tenant-slug acme --key-id <new_key_id>

# Revoke immediately (e.g. suspected leak); --overlap-hours 0 on rotate does the same.
ragforge api-keys revoke --tenant-slug acme --key-id <key_id> --reason "leaked in CI log"
```

**Startup and fail-closed rules:**

| Situation | Result |
|---|---|
| `production`/`staging` without `RAGFORGE_DATABASE_URL` and without allowed static keys | startup is **refused** (and every request gets `503`) |
| `production`/`staging`, `RAGFORGE_API_AUTH_REQUIRED=false` | configuration rejected |
| Header missing, auth required | `401` |
| Credential store unreachable | `503` (never "allow") |
| `development`/`test`, no keys, no header | open local mode (legacy single-tenant `/query`) |
| `development`/`test`, any header present | the key is always verified |

**Migrating from static keys (`RAGFORGE_TENANT_API_KEYS`).** Static keys are deprecated.
They grant every scope, and in `production`/`staging` the app **refuses to start** with
them unless `RAGFORGE_ALLOW_STATIC_API_KEYS=true` is set explicitly. They are never
imported into the database, because existing static secrets may be weak and have lived
in plaintext configuration. Instead:

1. Run `alembic upgrade head`. This only adds tables; it changes no data and no
   authentication behaviour.
2. For each tenant in the static map, issue a managed key with the scopes it needs
   (`ragforge api-keys create --tenant-id <uuid> ...`) and deliver it to the client.
3. Keep `RAGFORGE_ALLOW_STATIC_API_KEYS=true` while clients switch. Managed and static
   keys both work, and `api_auth_static_key_total` in `/metrics` shows remaining static
   use.
4. When static use reaches zero, unset `RAGFORGE_TENANT_API_KEYS` and
   `RAGFORGE_ALLOW_STATIC_API_KEYS`, then restart.

Rolling back the migration (`alembic downgrade 20261211_0002`) drops only the credential
tables. Tenants and documents are untouched, and the previous release's static-key
configuration works again.

### Tenant-scoped retrieval (`POST /api/v1/query`)

With a key, `/query` searches one collection of the key's tenant, selected by optional
`collection_id` or `collection_name` (default: `RAGFORGE_QDRANT_COLLECTION`). A collection
that is missing or belongs to another tenant returns a generic `404 Collection not found.`
Tenant retrieval requires `RAGFORGE_DATABASE_URL`; without it the request fails closed.

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "X-API-Key: <secret>" -H "Content-Type: application/json" \
  -d '{"question": "What is our refund policy?", "collection_name": "kb", "search_strategy": "hybrid"}'
```

Isolation is enforced at two layers, PostgreSQL being authoritative:

1. **Qdrant** – every operation goes through one partition-filter builder. Tenant searches
   always filter `tenant_id` + `collection_id` + the collection's active
   `collection_generation`; calls without a tenant scope are confined to the legacy
   partition (points without `tenant_id`), never unfiltered. Caller filters may not name
   partition keys.
2. **PostgreSQL authority** – dense candidates are over-fetched and then kept only if the
   chunk is currently servable: same tenant and collection, document not deleted, chunk
   in the document's active generation and the collection's active epoch, version
   `active`, collection not being deleted. Content and citation metadata are rebuilt from
   PostgreSQL rows, never from vector payloads. Lexical search runs as PostgreSQL full-text
   search (`chunks.search_tsv`) under the same predicate; the in-process BM25 index is never
   used for tenant traffic. Hybrid fusion and reranking may only reorder these authorized
   candidates; anything else is dropped before it reaches the prompt or the citations.

Staged (not yet activated) and superseded versions, deleted documents and retired or
not-yet-finalized migration epochs are therefore never served, even while their vectors
still exist in Qdrant awaiting asynchronous cleanup.

### Collection migration cutover

`finalize_collection_migration` refuses (returns `False`) until every live document's
newest target-generation version is `active`, i.e. its vectors are verified in Qdrant.
Retry it after the indexing workers have drained the migration events.

`finalize_collection_migration` handles same-space rebuilds only; embedding-space
migrations (below) use their own verified lifecycle and are refused here.

### Versioned embedding spaces & zero-downtime re-embedding (M1.5)

An **embedding space** is one immutable embedding geometry, stored in PostgreSQL
(`embedding_spaces`): provider, model, model revision, dimension and distance metric,
plus a SHA-256 fingerprint of all five. Each space owns its **own Qdrant collection**,
created with that dimension and distance, so vectors of different spaces are never mixed.
Every collection generation is bound immutably to one space
(`collection_generation_spaces`). Workers, retrieval and reconciliation resolve the space
of the generation they touch, so queries are embedded with the serving space's provider.
A vector whose length does not match the space is refused before it reaches Qdrant.
PostgreSQL remains the authority for content, the active generation and its space.

Providers sit behind one adapter interface (`adapters/embeddings/factory.py`): FastEmbed and
the deterministic provider are built in, and others register with
`register_embedding_provider`. A provider's real output dimension is checked against the
space before use.

Migration lifecycle (`embedding_migrations`, one open migration per collection):

```
running ──activate──► activated ──retire──► completed   (old generation deleted)
   │                      │
   └──rollback──► rolled_back ◄──rollback──┘
                      └──retire──► aborted              (new generation deleted)
```

1. `start`: one short transaction binds a new collection generation to the target space
   and puts the collection into `migrating` (from then on ingestion, updates and deletes
   are applied to both generations). Then an **online backfill** (M1.8) stages a re-embed
   of every live document from PostgreSQL chunks in resumable batches (default 100
   documents, one transaction each, keyset cursor stored on the migration). It holds no
   collection-wide write lock, so ingestion continues throughout. Background indexing
   workers write the copies into the target index while the source keeps serving. If the
   process dies mid-backfill, `ragforge embeddings resume <id>` (or `retry`) continues
   from the cursor; a batch either commits whole or not at all.
2. `verify` / `status`: completeness from PostgreSQL (every live document's newest version
   in the generation is `active`) plus Qdrant (every expected point exists).
3. `activate`: refused unless the backfill has finished (`backfill_completed_at` is set;
   the database refuses `activated`/`completed` otherwise) and verification is complete. It then switches the serving
   generation and space in one PostgreSQL transaction. The transaction locks the
   collection and the migration, checks that nothing changed since verification, and
   uses a compare-and-set. The source generation is **retained and still dual-written**,
   so a rollback loses nothing.
4. `rollback`: before activation it cancels the migration; after activation it verifies
   the retained source and switches back atomically.
5. `retire`: finishes the migration and deletes only the non-serving generation's points
   for that tenant collection. It is resumable if interrupted.
6. `retry`: replays dead-lettered events and re-enqueues documents that are not yet
   indexed or are missing points. It skips documents that are already in flight. A
   document whose standby copy cannot be completed by re-sending events (no copy,
   a `failed`/`superseded` copy, or a copy whose content differs from the serving
   generation) is **reconstructed**: a fresh copy is staged from the serving generation
   (see M1.6 below).

Duplicate deliveries are idempotent (deterministic point ids). A crash or partial upsert
leaves the version non-`active`, and redelivery or `retry` completes it. A provider
failure dead-letters the event, and activation stays refused until `retry` succeeds.

Operator CLI (PostgreSQL and Qdrant credentials from the environment):

```bash
ragforge embeddings spaces
ragforge embeddings register --provider fastembed --model BAAI/bge-base-en-v1.5   # dim auto
ragforge embeddings start --tenant-slug acme --collection docs --target <space> [--batch-size 100] [--no-backfill]
ragforge embeddings resume   <migration-id> [--batch-size N] [--max-batches N]   # continue a backfill
ragforge embeddings status   <migration-id>
ragforge embeddings verify   <migration-id>      # exit code 2 while incomplete
ragforge embeddings retry    <migration-id>
ragforge embeddings activate <migration-id>
ragforge embeddings rollback <migration-id> --confirm <migration-id>
ragforge embeddings retire   <migration-id> --confirm <migration-id>
ragforge embeddings retire-space <space> --confirm <space>
```

Commands that switch serving back or delete vectors (`rollback`, `retire`,
`retire-space`) refuse to run unless `--confirm` repeats the exact identifier.
`retire-space` is also refused while any collection, open migration or pending cleanup
references the space, or while its index still holds any point.

**Upgrading existing deployments.** Alembic revision `20261220_0004` is additive and does
not backfill: pre-M1.5 collections stay **unbound** and keep using the configured provider
and `RAGFORGE_QDRANT_COLLECTION` exactly as before. To migrate one, register the space
that describes its current vectors with `--qdrant-collection` set to the existing index.
Then run `ragforge embeddings adopt --tenant-slug ... --collection ... --space <space>`,
which binds the collection only after every active chunk's point is verified in that
index. Collections auto-provisioned after the upgrade (API or `ingest-distributed`) are
bound to the configured provider's space automatically.

### Production hardening & recovery (M1.6)

**Database-enforced invariants.** Alembic revisions `20261221_0005` and `20261221_0006`
add PostgreSQL triggers, so the guarantees hold even for writes that bypass the
application:

- `embedding_spaces`: provider, model, revision, dimension, distance, fingerprint, index
  name, id and creation time cannot change. The only status change is `active → retired`,
  and it is final. Renaming a space is allowed.
- `collection_generation_spaces`: bindings cannot be updated, and rows are removed
  only by their collection's `ON DELETE CASCADE`. A generation therefore cannot be re-bound
  to another space, even with a `DELETE` followed by an `INSERT`.
- `embedding_migrations`: identity columns cannot change. Rows are created `running`
  with no lifecycle timestamps, status follows the lifecycle diagram above, lifecycle
  timestamps are write-once, and rows are removed only with their collection. (Deleting
  history could let a later migration reuse a target generation whose immutable binding
  points at another space.)
- `collections.serving_epoch`: a counter that the database increments whenever the
  serving generation or embedding space changes. Direct writes are refused.

A refused write raises SQLSTATE `23514`, which the application reports as a sanitized
integrity error. Neither revision changes an existing row; 0005 only adds
`serving_epoch`, starting at 0. `alembic downgrade 20261220_0004` drops exactly these
objects and keeps all data.

**Retrieval consistency.** Tenant-scoped retrieval pins the serving epoch when it
resolves the scope, authorizes chunks only for that epoch, and re-checks the epoch after
execution. The epoch is stronger than the generation number: it also detects an
activation followed by a rollback (A → B → A) during a single query. In that window the
generation and space look unchanged, but a channel could have run against the other
generation and returned partial or empty results. A changed epoch discards the results
and re-runs the query, up to three attempts, then fails closed with HTTP 503.

**Reconciliation during migrations.** A repair upsert is kept when, after the upsert,
either of these holds:
- it belongs to the serving version of a live document;
- it belongs to a still-`active` version in the generation that an open migration retains.

An activation that lands mid-repair therefore leaves the new rollback target complete.
Repairs of generations that stopped serving are still undone and counted in
`reconciliation_repairs_compensated_total`.

**Verification never accepts diverged copies.** A document whose standby copy is `active`
but whose content differs from the serving generation's newest content counts as
pending. `verify` then reports the migration incomplete, and `activate` and `rollback`
stay refused until `retry` reconstructs the copy.

**Health and metrics.**

- `GET /health` is liveness only and checks no dependency.
- `GET /health/ready` checks PostgreSQL (when configured) and Qdrant, each with a 2 s
  timeout. It returns 200 `{"status":"ready",...}` or 503 `{"status":"not_ready",...}`
  with per-dependency `ok` / `unavailable` / `not_configured`. Error details are never
  returned; only the exception type is logged.
- `GET /metrics` adds:
  - `retrieval_epoch_retries_total` and `retrieval_consistency_failures_total`;
  - `reconciliation_repairs_compensated_total`;
  - `worker_healthy`, which is now `null` in processes that never ran a worker loop (the
    API) instead of an unconditional `true`.
- Worker and outbox processes log a structured snapshot (`pipeline_metrics role=...
  snapshot={...}`) every `RAGFORGE_WORKER_METRICS_LOG_INTERVAL_SECONDS` (default 60; 0
  disables). The snapshot holds aggregate counters only: no tenant ids, content or
  credentials.

#### Recovery runbook

Every command below is safe to repeat. PostgreSQL is authoritative and Qdrant can be
rebuilt from it.

1. **Interrupted migration** (any process died mid-`start`, `activate`, `rollback` or
   `retire`). Run `ragforge embeddings status <id>`. Switches are single transactions,
   so the collection serves either the old or the new generation, never a mix.
   - `running` with `backfill_complete: false` (died during `start`'s backfill): run
     `ragforge embeddings resume <id>`; it continues after the stored cursor. Every
     committed batch is kept, the interrupted batch was rolled back whole, and documents
     ingested meanwhile were already dual-written, so nothing is copied twice or missed.
   - `running` or `activated`: run `verify`, then `retry` while it is incomplete.
     Continue with `activate` or `rollback`.
   - `completed` or `aborted` without cleanup: run `retire` again; cleanup is resumable.
2. **Incomplete standby generation.** `verify` exits with code 2 and lists pending
   documents and missing points. `retry`:
   - replays dead-lettered events;
   - re-enqueues in-flight or partially written copies;
   - reconstructs copies that events cannot complete.

   It returns `replayed`, `requeued`, `in_flight`, `reconstructed` and `deferred`. One
   call reconstructs at most 500 documents; the rest is `deferred` and stays pending.
   Run `retry` again until `deferred` is 0. Keep the indexing workers running, then run
   `verify` again. A retry refuses to act if the migration changes state underneath it;
   run it again.

   A retry runs in one transaction that holds the migration row and the collection,
   in the same lock order as `activate`, `rollback` and `retire`. Those commands wait for
   it to finish (about 25 ms per reconstructed document); ingestion and queries do not.
3. **Indexing failures / DLQ.** An event whose processing fails
   `RAGFORGE_WORKER_MAX_RETRIES` times is dead-lettered and its Kafka offset is committed
   only after that succeeds.
   - The PostgreSQL outbox row must record the dead letter whenever the event has one, so
     every dead letter is visible in the source of truth and replayable. The Kafka DLQ
     topic is an additional copy, and the only sink for records PostgreSQL does not know.
   - If PostgreSQL cannot be reached, the offset stays uncommitted and the event is
     redelivered later (M1.7: no Kafka-only dead letters, no jobs stuck `pending`).
   - For a migration, `retry` replays dead letters. For ordinary ingestion, replay with
     `POST /api/v1/outbox/{event_id}/replay`, or in bulk (M1.8) with
     `ragforge outbox replay-dead-letters [--tenant-id T] [--batch-size 100]
     [--max-events N] [--after-sequence-id C]`: bounded, one transaction per batch,
     resumable (rerun it, or pass the printed `cursor`). Replayed events go through the
     publisher's fair claim and admission cap, so a large replay cannot flood Kafka or
     starve other tenants; workers drop stale generations idempotently.
     `ragforge outbox status` counts events per tenant and status.
4. **Qdrant drift** (lost or extra points, restored backup). Run `ragforge reconcile
   --tenant-slug <t>` to report, then `--repair` to fix. If it reports that the generation
   changed during reconciliation, a switch happened mid-run; run it again.
5. **PostgreSQL or Qdrant outage.**
   - Workers and the publisher back off and keep running. Nothing past the last commit is
     acknowledged.
   - Connection failures (`PostgresConnectionError`, `VectorStoreConnectionError`) do not
     count against an event's retry budget: the worker rewinds and redelivers the event
     until the dependency is back, instead of dead-lettering healthy events. Measured
     (M1.7): a 5 s outage previously dead-lettered every in-flight event; now 0 events are
     dead-lettered and the backlog converges within about 8 s of recovery.
   - Trade-off: an event that *always* fails with a connection error would hold its
     partition. It shows up as growing consumer lag and an unhealthy worker heartbeat.
   - **Kafka outage (M1.8).** Publishing failures that are not caused by the event
     (connection refused/dropped, timeouts, leader elections, metadata and authorization
     errors) are classified as *broker unavailable*: the publisher hands the unpublished
     part of its batch back to `pending` **without spending attempts**, backs off
     exponentially (capped at `RAGFORGE_OUTBOX_RETRY_MAX_SECONDS`), marks its heartbeat
     unhealthy and counts `transport_unavailable_total` /
     `transport_released_events_total`. A publisher started while the broker is down
     waits instead of exiting. Ingestion keeps accepting documents (it only writes
     PostgreSQL); they wait in the outbox, and the backlog drains in fair order once the
     broker returns. Only failures caused by the record itself (too large, corrupt)
     spend attempts and can dead-letter it. A publisher killed while holding claims
     spends one attempt for those rows (lease expiry), so only a crash loop during an
     outage could exhaust them; they would then be `dead_letter`, visible and replayable
     with `ragforge outbox replay-dead-letters`.
   - `/health/ready` returns 503, so load balancers stop routing to the API.
   - Queries fail with an error instead of returning unauthorized or stale data.

## Performance & Scalability Benchmarks (M1.7)

`benchmarks/` is a reusable benchmark framework (`python -m benchmarks <scenario>`). It is
not imported by the application and changes nothing about how RAGForge runs.

### Running

The targets must be RAGForge **test** services on loopback. Every run creates its own
resources and removes them afterwards:

- a scratch database `ragforge_bench_<run>`, migrated to head;
- Qdrant collections `bench_<run>*`;
- Kafka topics `ragforge.bench.<run>.*` and a consumer group of the same name.

```bash
export RAGFORGE_BENCH_POSTGRES_URL=postgresql://postgres:postgres@localhost:5433/postgres  # admin DB
export RAGFORGE_BENCH_QDRANT_URL=http://localhost:6333
export RAGFORGE_BENCH_KAFKA_BOOTSTRAP=localhost:19092

python -m benchmarks ingestion   --profile smoke            # quick check of the whole stack
python -m benchmarks retrieval   --profile baseline
python -m benchmarks ingestion   --profile baseline --set params.concurrency_levels=[1,8,32]
python -m benchmarks workers     --profile baseline --set pipeline.kafka_partitions=6
python -m benchmarks components  --profile baseline         # per-stage attribution + cProfile
python -m benchmarks multitenant --profile baseline
python -m benchmarks migration   --profile baseline --set params.sizes=[100,500,1000]
python -m benchmarks reliability --profile baseline --set params.sustained_seconds=600
python -m benchmarks provisioning --profile baseline --set pipeline.api_processes=2  # first-ingest bursts
```

- **Results:** each run writes `benchmarks/results/<UTC>_<scenario>_<run>/` (gitignored), containing:
  - `result.json`: complete config, environment, dataset, measurements and correctness checks;
  - `report.md`: a readable summary;
  - `logs/`: one log per subprocess;
  - `profile_*.pstats` (components only).
- **Exit codes:** 0 when every correctness check passed, 2 when a check failed, 1 when the run failed.
- **`--keep`** keeps the scratch resources for inspection.

### Configuration

- **Profiles:** JSON files in `benchmarks/profiles/` (`smoke`, `baseline`). Parameters are keyed by scenario.
- **Overrides:** `--set section.key=value`, where the section is one of:
  - `dataset`: seed, tenants, collections, documents, length distribution, vocabulary, queries, tenant skew;
  - `workload`: concurrency, warm-up and measurement seconds, repetitions, timeout, open-loop rate, strategies, top_k;
  - `pipeline`: embedding provider/model/dimension, indexing workers, outbox publishers, Kafka partitions, batch sizes, DB pool size, API processes;
  - `params`: scenario-specific settings, documented in each scenario module's docstring.
- **Embedding providers:** `deterministic` (default, reproducible) or `fastembed` (`--set pipeline.embedding_provider=fastembed`, which uses the cached bge-small model).

### Methodology

- **Datasets are deterministic.** The same seed produces byte-identical documents, ids and queries. Every document carries a unique anchor token, so each query has exactly one known relevant document, giving an exact oracle for recall and citation checks.
- **The stack under test is the real stack.** Requests go through:
  - a uvicorn API server (`benchmarks/bench_app.py`) that is the real application with real auth;
  - outbox publishers and indexing workers started with the normal CLI;
  - PostgreSQL, Kafka and Qdrant.

  The only substitution is a constant-time stub LLM, so query latency measures RAGForge rather than a remote model.
- **Subprocesses are isolated.** They run with the result directory as working directory (no `.env` is loaded) and with every `RAGFORGE_*`/provider credential removed from their environment, plus the run's explicit settings.
- **Phases are separated.** Only operations that *start* inside the measured window are recorded. Setup, seeding and cleanup never fall inside a window. Open-loop runs measure from the scheduled arrival, which avoids coordinated omission.
- **Reported numbers:**
  - latency count, mean, p50/p90/p95/p99 and max;
  - throughput, error rate and timeout rate;
  - process RSS/CPU (whole process tree) and container CPU/memory (`docker stats`, read-only);
  - indexer stage averages from the workers' own `pipeline_metrics` snapshots;
  - correctness checks:
    - tenant/collection scope of every citation;
    - ACTIVE/current versions only;
    - cross-tenant probes;
    - convergence;
    - DLQ accounting;
    - Qdrant points equal to servable chunks.
- **Measured vs. derived:** sections are labelled `measured`, `setup` or `derived`/`estimate`.
- **Safety:**
  - Targets must be loopback ports published by a single `ragforge-*` container, otherwise the run refuses to start.
  - Only resources created by the run, and carrying its prefix, are dropped. `ragforge_chunks` can never be claimed.
  - Fault injection uses a bench-owned TCP proxy (`benchmarks/faults.py`) between the workers and PostgreSQL/Qdrant, plus hard kills of the run's own worker processes. Shared containers are never stopped. Kafka broker interruption is **not** injected.

### Environment caveats (important when reading the numbers)

- **Docker Desktop on Windows** adds a loopback hop to every container call. Measured on the reference host (i7-13700HX, 16C/24T, 15.7 GiB, Windows 11, Python 3.13):
  - PostgreSQL `SELECT 1`: 0.54 ms p50 over `localhost` (0.08–0.5 ms inside the container);
  - minimal transaction: 1.8 ms;
  - new PostgreSQL connection: 19 ms.

  Absolute latencies are therefore higher than on a Linux host or a same-network deployment. Use the numbers to compare configurations, not as production SLOs.
- **qdrant-client 1.19 disables HTTP keep-alive for `localhost`/`127.0.0.1` URLs**, so every Qdrant call opens a new TCP connection. Measured: `get_collections` p50 is 5.2 ms with the default versus 3.0 ms with keep-alive over `localhost`. Deployments that address Qdrant by a service name (as Compose does) keep connections alive, so local Qdrant timings are pessimistic.

### Baseline (measured 2026-12-22)

Unless stated otherwise, the configuration is the `baseline` profile:
- 2 tenants × 1,000 documents (about 11.9k chunks) and deterministic 64-d embeddings;
- 1 API process, 1 outbox publisher, 1 indexing worker;
- 6 Kafka partitions and a DB pool of 10.

Run ids refer to `benchmarks/results/` on the reference host.

**Ingestion,** 500 documents per cell (about 6 chunks each), run `12211839243fa7`:

| clients | API accept docs/s | API p50 / p95 / p99 ms | end-to-end docs/s (1 indexer) | peak outbox backlog |
|---|---|---|---|---|
| 1  | 16.3 | 56 / 112 / 147 | 11.5 | 6 |
| 8  | 25.3 | 296 / 414 / 1,226 | 11.6 | 8 |
| 32 | 21.8 | 1,257 / 2,727 / 3,554 | 11.5 | 23 |

**Worker scaling,** 600-document backlog drained by k indexers on 6 partitions, run `1222101168e154`:

| indexers | steady docs/s | per-event ms (embed / Qdrant / PG+other) |
|---|---|---|
| 1 | 16.4 | 50 (6 / 15 / 29) |
| 2 | 31.8 | 54 (6 / 16 / 32) |
| 3 | 45.3 | 58 (7 / 17 / 35) |
| 6 | 78.2 | 69 (8 / 20 / 41) |

- Indexer throughput is close to linear up to the partition count. Per-event cost rises only about 40% at 6 workers, from PostgreSQL contention.
- Outbox publishers delivered 73, 136 and 218 events/s with 1, 2 and 4 publishers.

**Query load through the API** (closed loop, stub LLM), run `122209500ac733`:

| strategy | c=1 q/s, p50 ms | c=8 q/s, p50 / p95 / p99 ms | c=32 q/s, p50 / p95 ms |
|---|---|---|---|
| dense   | 19.5, 49  | 28.1, 274 / 402 / 538     | 28.8, 1,105 / 1,270 |
| lexical | 1.9, 542  | 8.4, 889 / 1,165 / 18,346¹ | 6.8, 4,005 / 7,046 |
| hybrid  | 1.5, 728  | 6.9, 1,220 / 1,496 / 1,536 | 7.5, 3,938 / 6,608 |

¹ A single stall outlier; the next-highest values are in the p95 range.

- **Dense queries with 2 API processes** (run `12221201a96282`): 56.8 q/s at c=8 (p50 137 ms) and 55.0 q/s at c=32. That is twice the single-process rate. Each API process ran at about 0.98 cores, while PostgreSQL averaged only 27% CPU.
- **Correctness:**
  - 3,600 citations (dense, lexical, hybrid): 0 tenant, collection or stale-version violations;
  - 150 cross-tenant probes: 0 leaks.
- **Recall here is not a relevance measure.** The deterministic embeddings are hash-based, and `ts_rank_cd` has no IDF (see bottleneck 2).

**Per-stage query attribution** (in-process, c=1, 2,000 documents), run `1222094048ce8e`, mean ms:

| strategy | auth | resolve_scope ×2 | Qdrant search | authorize (PG) | lexical (PG) | total |
|---|---|---|---|---|---|---|
| dense   | 8.4 | 15.7 | 11.6 | 11.7 | –     | 51.5 |
| lexical | 8.0 | 15.1 | –    | –    | 490.4 | 517.2 |

**Multi-tenant noisy neighbour,** run `12221016d2b10d`. The victim runs hybrid queries at c=4 while a second tenant ingests 1,000 documents at c=32 (39.5 docs/s accepted):
- victim p50 went from 729 to 1,552 ms (2.1×), with 0 errors;
- victim freshness (ingest to ACTIVE) went from p50 245 ms to p50 7.3 s, max 24 s.

Tenants share one indexing queue with no per-tenant fairness. A victim's new document waits behind the noisy tenant's backlog.

**Embedding migration, retry and reconciliation,** run `1222121004b32c`, all 21 checks passed:

| documents | `start()` s | ingest blocked during start s | backfill docs/s | `verify()` s | retry (60% failed) | `activate()` s | reconciliation scan pts/s |
|---|---|---|---|---|---|---|---|
| 100   | 3.0  | 2.9  | 11.5 | 0.08 | 60 in 2.4 s, 1 round | 0.54 | 2,716 |
| 500   | 13.8 | 13.8 | 12.3 | 0.30 | 300 in 10.5 s, 1 round | 2.66 | 3,576 |
| 1,000 | 27.9 | 27.8 | 12.6 | 0.89 | 600 in 2 rounds: 500 + 100 deferred by the per-call cap | 5.48 | 3,473 |

- Queries issued throughout activation all returned 200.
- Injected drift (25 deleted points) was detected exactly and repaired, leaving 0 missing.
- Retry's transition-lock wait stayed at 28 ms or less.

**Reliability,** run `12221128b576d9`, 300-document batches and 15 s outages through a bench-owned proxy:

| experiment | recovery | new dead letters | new stuck docs |
|---|---|---|---|
| indexer killed mid-batch | 16.4 s | 0 | 0 |
| publisher killed mid-publish | 27.3 s | 0 | 0 |
| duplicate replay (611 events redelivered) | state unchanged | 0 | 0 |
| Qdrant unreachable for 15 s | 11.7 s after restore | 0 | 0 |
| PostgreSQL unreachable for 15 s | 13.2 s after restore | 0 | 0 |
| sustained 300 s (5 docs/s plus queries) | 1,348 accepted, 0 errors | 0 | 0 |

In the sustained run, query p95 went from 159 to 330 ms between the first and last window, and the staged backlog never exceeded 2.

### Defects found and fixed by M1.7

- **R1: dependency outages dead-lettered healthy events.** Before the fix, a 5 s Qdrant or PostgreSQL outage spent the per-event retry budget (3 attempts). Each outage produced 3 dead letters and stuck documents.
  - Fix: the worker now classifies connection failures as *dependency unavailable*. It leaves the event uncommitted, backs off and redelivers it, never consuming the retry budget.
  - After the fix: 0 dead letters, and recovery in 7–13 s after restore.
- **R2: Kafka-only dead letters while PostgreSQL was down** left the outbox `completed` and the jobs `pending` forever.
  - Fix: a dead letter now requires PostgreSQL to record it. If PostgreSQL is unreachable, the event stays uncommitted.
- **D3: concurrent first ingestions into a new collection deadlocked** (`40P01`). The losing request received HTTP 500.
  - Cause: `INSERT … ON CONFLICT (id)` arbitrates only on the primary key, while `collections` has two more unique indexes. The space-binding `UPDATE` and a speculative insert then wait on each other.
  - Fix: provisioning (only when the collection does not exist) takes a transaction-scoped advisory lock.
  - Measured with `provisioning`, 30 rounds of 32 simultaneous first ingests over 2 API processes: 1 of 960 requests failed before the fix, 0 of 960 after.
  - Cost: the first burst into a brand-new collection serializes, so burst completion p50 went from 715 to 979 ms. First acknowledgement is unchanged (about 200 ms).
- **API mapping of transient database failures.** A deadlock, lock timeout or serialization failure (`PostgresConcurrencyError`), or a lost connection (`PostgresConnectionError`), now returns a retryable **503** instead of 500. Both cases roll back whole and acknowledge nothing.

### Bottlenecks (ranked by measured impact) and root causes

1. **(Addressed in M1.8: online batched backfill.)** **`start()` of an embedding migration holds the collection lock for about 28 ms per document.** It stages every document copy, roughly 6 statements each, inside one `FOR UPDATE` transaction. Ingestion into that collection blocks for the whole duration (measured 27.8 s at 1,000 documents).
   - Above about 1,000 documents a blocked ingest exceeds `RAGFORGE_DATABASE_COMMAND_TIMEOUT` (30 s) and fails with a retryable 503.
   - Recommended next step: batch the staging inserts within the same transaction. This keeps atomicity and lock order and is untested so far.
   - Until then, start migrations of large collections in a low-write window.
2. **(Measured and made configurable in M1.8.)** **Lexical search is linear in matching chunks.** `EXPLAIN (ANALYZE)` plus SQL attribution on 2,404 matching chunks:

   | Step | Time |
   |---|---|
   | GIN match | 2.8 ms |
   | detoasting `search_tsv` | 22 ms |
   | `ts_rank` | 25 ms |
   | `ts_rank_cd` (what RAGForge uses) | 210 ms |

   - Cover-density ranking costs about 85 µs per matching chunk and is computed for every match before the top-k sort.
   - TOAST is not the cause (only 19 of 5,922 tsvectors are compressed).
   - Switching to `ts_rank`, or pre-selecting with `ts_rank` and re-ranking the top N with `ts_rank_cd`, would make it about 8× faster. That changes relevance ordering, so it needs a relevance evaluation first and was **not** applied.
   - `ts_rank_cd` also has no IDF: a rare discriminating term does not outweigh common ones.
3. **Query API is CPU-bound in one process** (about 35 ms of CPU per dense query). Throughput scales with API processes, measured at 2×.
4. **Indexing is serial per worker,** at 50–80 ms per event, about 58% of it PostgreSQL (two transactions protecting M1.6 invariants). It scales with workers up to the partition count.
5. **(Addressed in M1.8: fair claim + admission cap.)** **No per-tenant fairness in the shared indexing queue.** A bulk tenant delays other tenants' freshness to tens of seconds.
6. **Local-environment artifacts** (not product bottlenecks):
   - Docker Desktop's loopback hop;
   - qdrant-client disabling keep-alive for `localhost`;
   - the reference host sleeping on its own, which killed one migration run (`12221020c1195a`; re-run as `1222121004b32c`).

### Safe operating limits and scaling recommendations (reference host)

- **Indexing:** about 16 docs/s per indexing worker.
  - Run as many workers as Kafka partitions; more workers sit idle.
  - Topics created by RAGForge get `RAGFORGE_KAFKA_TOPIC_PARTITIONS` partitions (default 3, unchanged). Set it **before** the topics are first created; existing topics are never altered.
  - Repartitioning a live topic remaps document keys, so do it only with the pipeline drained.
- **Outbox:** one publisher (73 events/s) keeps up with about 4 indexers. Add publishers beyond that.
- **Query API:** about 28 dense q/s per process at p95 under about 400 ms (c=8).
  - Run roughly one API process per available core and keep per-process concurrency around 8.
  - Lexical and hybrid capacity depends on collection size: about 7–8 q/s per process at about 6k chunks per tenant collection.
- **Ingest API:** about 25 docs/s per process. Beyond about 8 concurrent clients per process latency rises with no throughput gain.
- **Migrations:** (M1.7 behaviour; M1.8's online backfill removed the writer block.) `start()` blocks writers for about 28 ms × documents. Keep it under the command timeout (about 1,000 documents at 30 s) or schedule it in a write-quiet window.
  - Retry handles 500 documents per call and defers the rest; call it again.
  - `activate()` is about 5.5 ms per document and does not interrupt queries.
- **Reconciliation:** about 3,500 points/s per scan; repair cost is proportional to the drift found.
- **Clients** should retry 503 responses with backoff. This now covers database deadlocks and outages as well as generation switches.

### Not measured / risks

- **Kafka broker interruption was not injected** (the shared broker must not be stopped). At M1.7 the outbox publisher spent one of its 5 attempts per failed publish and dead-lettered the row after about 15–30 s of broker outage. **M1.8 changed this** (outages spend no attempts) and injects publisher-side Kafka failures in a bench-owned process; see below.
- **Real embedding models (fastembed) were not benchmarked at scale.** Embedding was 12% of indexing time with the deterministic provider; a CPU model will dominate.
- **Multi-host and network-separated deployments, long-duration soak (over 5 min) and large collections (over 2k documents per tenant) were not measured.**

## Scalability, Concurrency & Distributed Reliability (M1.8)

Measured on the same reference host and with the same methodology as M1.7 (baseline
profile, deterministic embeddings, scratch database/collections/topics per run, nothing
shared stopped). Run ids refer to `benchmarks/results/<UTC>_<scenario>_<run>/`.

### Online, batched embedding-migration backfill

`start` used to stage every document copy inside one transaction that held the
collection `FOR UPDATE`, so every write to the collection waited for the whole staging
(M1.7: 27.8 s at 1,000 documents, beyond the 30 s command timeout above that size).
It is now split:

1. **Initialization** (one short transaction, unchanged lock order): insert the
   migration, bind the target generation to its space (immutable, M1.6 triggers) and
   enter `migrating`. From this commit on, ingestion dual-writes new and changed
   documents to both generations.
2. **Backfill** (`EmbeddingMigrationService.backfill`, run by `start` and resumable with
   `ragforge embeddings resume <id>` / `retry`): batches of `--batch-size` live
   documents in id order. Each batch is one transaction: migration row `FOR UPDATE`
   (serializes backfills and transitions, re-reads the cursor), collection `FOR SHARE`
   (the same mode ingestion takes, so writers are not blocked; activation, rollback and
   retirement are), then the per-document advisory lock, a re-read and a content
   comparison. A document already dual-written by ingestion is skipped, a deleted one is
   never resurrected. The keyset cursor, the staged count and (on the short last page)
   `backfill_completed_at` are written in the same transaction, so a crash loses at
   most the open batch, which rolls back whole.
3. **Fail-closed activation.** `activate` refuses while the backfill is incomplete,
   before and after taking its locks. Alembic revision `20261222_0007` adds the three
   columns, a CHECK that `activated`/`completed` require `backfill_completed_at`, and a
   trigger: rows are created with an empty backfill, the backfill only changes while
   `running`, never moves backwards, and is frozen once complete. The upgrade marks
   existing migrations as backfilled (they were staged atomically); downgrade drops
   exactly these objects.

Ordering and consistency: documents created after initialization are dual-written by
ingestion and skipped by the backfill (re-check under the document lock); documents
updated or deleted while the backfill runs are handled by the same lock + re-read; the
generation binding is fixed at initialization, so every copy lands in one space;
`verify` still counts any live document without an ACTIVE target copy (or with diverged
content) as pending, so a missed copy cannot be activated.

**Before/after** (migration scenario, n documents, 4 concurrent writers updating random
documents throughout; before = M1.7 run `1222121004b32c`, after = run `12221352b9ade5`,
24/24 checks):

| documents | ingest during `start`, before | ingest during `start`, after | writers: p50 / p95 / max (ms), errors | init s | staging s (batches of 100) |
|---|---|---|---|---|---|
| 100   | blocked 2.9 s  | 0.14 s | 153 / 1,201 / 2,616, 0 errors | 1.0 | 3.2 (2) |
| 500   | blocked 13.8 s | 0.15 s | 130 / 428 / 4,661, 0 errors | 0.3 | 16.1 (6) |
| 1,000 | blocked 27.8 s | 0.36 s | 239 / 935 / 5,854, 0 errors | 0.4 | 44.7 (11) |

The remaining write tail is a writer updating a document **inside** the open batch: it
waits for that batch's commit (one batch ≈ 4 s at 100 documents), never for the whole
staging. Lower `--batch-size` to shorten it (more, smaller transactions). Staging is
slower end to end than before (44.7 vs 27.9 s at 1,000) because it now shares the
collection with the concurrent writers and commits per batch; that is the intended
trade (availability over staging speed).

### Fair multi-tenant indexing

Root cause of the M1.7 noisy-neighbour result: the publisher claimed outbox rows in
global FIFO order **and** published every claimable row immediately, so a 1,000-document
burst sat in Kafka in arrival order and a victim's new document waited behind all of it.
Two changes, both inside the existing publisher (no new service, no per-tenant topics):

- **Fair claim** (`RAGFORGE_OUTBOX_FAIR_SCHEDULING=true`, default): the claim ranks
  claimable rows per tenant (`row_number() OVER (PARTITION BY tenant_id ORDER BY
  sequence_id)`) and takes the lowest ranks first: every tenant's oldest event, then
  every tenant's second oldest, and so on. Each tenant's own events stay in sequence
  order. It is still `FOR UPDATE SKIP LOCKED` (rows locked by another publisher are
  replaced by the next ranks, and the claimable predicate is re-checked on the locked
  row), still lease-fenced, and retries / replays go through the same claim.
- **Admission control** (`RAGFORGE_OUTBOX_MAX_INFLIGHT_EVENTS`, default 64): before
  claiming, the publisher reads the indexing consumer group's lag (end offset minus
  committed offset, summed over partitions) and only claims what fits under the cap.
  The backlog therefore waits in PostgreSQL, where the fair claim can reorder it, instead
  of in Kafka's FIFO log. The lag is read at most once per
  `RAGFORGE_OUTBOX_BACKLOG_PROBE_INTERVAL_SECONDS` (0.5 s); between reads the publisher
  adds what it has published since to the last reading, an upper bound, so it never
  over-admits. If the lag cannot be read the batch is admitted (liveness over
  strictness; the probe logs once and the publisher reports `indexing_backlog: null`).
  Metrics: `admission_deferrals_total`, `indexing_backlog`.

Tenant isolation is unchanged (the claim only reorders; workers still validate tenant,
collection, generation and epoch), and per-document ordering is unchanged (documents are
keyed to partitions; workers already discard stale generations).

**Victim freshness while a noisy tenant floods 1,000 documents at c=32** (multitenant
scenario, 1 indexer, 1 publisher, 5 sequential probes each):

| policy | run | victim freshness p50 / max | victim hybrid p50 (noisy phase) | noisy ingest accepted |
|---|---|---|---|---|
| M1.7 (FIFO, no cap) | `12221016d2b10d` | 7.3 s / 24.0 s | 1,552 ms | 39.5 docs/s |
| FIFO, no cap (re-run) | `12221519d82475` | 14.6 s / 20.9 s | 1,680 ms | 35.8 docs/s |
| fair, cap 512 | `12221524c5ea53` | 13.3 s / 18.9 s | 1,715 ms | 35.8 docs/s |
| fair, cap 64 (default) | `12221528ed90ca` | 5.8 s / 8.5 s | 1,925 ms | 33.0 docs/s |
| fair, cap 32 | `1222153251ddd4` | 2.7 s / 3.1 s | 1,688 ms | 37.7 docs/s |
| *final defaults, back to back:* FIFO, no cap | `12230643648bba` | 9.6 s / 24.0 s | 1,934 ms | 33.5 docs/s |
| *final defaults, back to back:* fair, cap 64, probe 0.5 s | `12230647aefff7` | 5.3 s / 8.3 s | 2,373 ms | 26.1 docs/s |

The fair claim alone changes nothing while the cap is larger than what the indexers
drain in a few seconds (cap 512 ≈ 13 s of work for one indexer): the queue has simply
moved into Kafka. The cap is what makes the order matter. Victim *query* latency during
the flood is unchanged by either setting: it is CPU contention on one host (API, workers
and databases share 24 threads), not queueing. Five probes per run make the freshness
numbers indicative, not precise; the trend across caps is consistent.

The cap is counted in events, so the wait it imposes is about cap ÷ indexing rate: the
same cap gives a longer wait when indexing is slower (one run on a throttled host, with
the noisy tenant reaching only 13 docs/s, measured 11.3 s / 16.3 s at cap 64). Size it
as indexing rate × the freshness you want for small tenants, and keep cap ÷ probe
interval above the indexing rate.

**Throughput with the final defaults** (workers scenario, 600-document backlog, 6
partitions; the first runs probed the lag every publisher cycle, which raised Kafka CPU
from ~54 % to ~112 % on average and coincided with throughput collapses, hence the probe
interval):

| run | 1 indexer | 2 | 3 | 6 | publishers 1 / 2 / 4 (events/s) |
|---|---|---|---|---|---|
| M1.7, FIFO, no cap (`1222101168e154`) | 14.6 | 23.8 | 27.6 | 32.9 | 73 / 136 / 218 |
| M1.8 defaults (`12230639a276e3`) | 17.9 | 26.9 | 30.6 | 33.9 | 69 / 73 / 66 |

Indexing throughput is unchanged or better (overall docs/s including startup). Publisher
throughput no longer scales with publishers **by design**: admission only lets events
into Kafka as fast as the indexers drain them, so extra publishers only add availability.
The host varied during the session (some runs had every worker stage, including
in-process embedding, 2–4× slower); comparisons use runs whose embedding stage was at its
normal ~6 ms, plus a same-day FIFO control.

### Kafka outages and bulk replay

**Defined behaviour during a broker outage** (PostgreSQL stays the authority throughout):

| component | behaviour |
|---|---|
| ingestion API | unaffected: it commits documents + outbox rows to PostgreSQL only |
| outbox publisher | publish failures not caused by the event are *broker unavailable*: the unpublished part of the batch goes back to `pending` with its attempt refunded (fenced on `locked_by`); the loop backs off exponentially up to `RAGFORGE_OUTBOX_OUTAGE_BACKOFF_MAX_SECONDS` (10 s; kept below the event-retry cap so a returning broker is noticed quickly); heartbeat unhealthy; `transport_unavailable_total`, `transport_released_events_total`, `transport_available=false` |
| publisher (re)start during the outage | waits (topic check and producer start are retried in the loop); claims nothing until the producer starts |
| indexing workers | keep their uncommitted offsets; resume from the committed offset |
| after recovery | the outbox backlog drains through the fair claim and the admission cap, i.e. paced, not as a storm |

To tell an outage from an event the broker rejects in an unrecognized way, one
"unavailable" failure is only a *suspect*: the publisher tries the next event of the
batch. If the broker accepts it, the suspect's failure is attributed to the event and
spends an attempt (so a poison event still dead-letters after `max_attempts` and cannot
stall the publisher); if the next event fails too, the batch is released and nothing is
spent. Failures the client itself attributes to the record (message too large, corrupt
record) always spend attempts.

Known cost: a publisher **killed** while holding claims leaves them to lease expiry,
which spends the claimed attempt; only a crash loop during a long outage could exhaust
the 5 attempts. Such rows are `dead_letter`, visible in `ragforge outbox status`.

**Bulk replay.** `ragforge outbox replay-dead-letters` requeues dead letters in sequence
order, `--batch-size` per transaction (`FOR UPDATE SKIP LOCKED`, so concurrent replays
never double-requeue), optionally per `--tenant-id`, up to `--max-events`, and prints a
`cursor` to continue from. Requeued rows go through the normal publisher, so the replay
rate is bounded by the admission cap and shared fairly with live traffic, and workers
treat already-indexed generations idempotently (deterministic point ids, generation
checks).

**Failure injection.** The shared broker is never stopped, and its advertised listener
defeats a TCP proxy. Outages are injected in a bench-owned publisher process
(`benchmarks/fault_outbox.py`): it runs the unmodified `ragforge worker outbox` with
aiokafka's producer/admin calls wrapped to raise aiokafka's own `KafkaConnectionError`
while a flag file exists. Offline and live tests also drive the real aiokafka producer
against a closed local port.

**Measured** (reliability scenario, 300-document batches, 1 publisher + 1 indexer; the
broker "fails" once the publisher is publishing, so in-flight batches are hit):

| experiment | run | outage | released batches (log) | attempts spent / dead letters | restore → converged |
|---|---|---|---|---|---|
| short outage | `12230229794fb2` | 5.1 s | 3 | 0 / 0 | 28.0 s |
| prolonged outage, publisher killed + restarted mid-outage | `12230229794fb2` | 60.9 s | 6 | 0 / 0 | 32.2 s |
| bulk replay of 300 dead letters, batch 50 | `12221722acb5d3` | — | — | replayed 300 exactly once, 6 batches | victim freshness during replay p50 4.6 s / max 5.8 s (quiet: 0.45 s) |

Ingestion kept accepting every document during both outages (they only touch
PostgreSQL), the restarted publisher waited for the broker instead of exiting, and the
backlog drained after restore through the admission cap (no replay storm: the indexing
backlog logged during the replay stayed between 3 and 26 events). An earlier run before
the outage backoff cap (`RAGFORGE_OUTBOX_OUTAGE_BACKOFF_MAX_SECONDS`) took 39–54 s from
restore to convergence, mostly publisher backoff. One run measured 148 s because the host
itself was suspended for ~115 s (every process log has the same gap); it is excluded.

### Lexical search: plans, ranking and relevance

**Plan.** The lexical leg joins `chunks` (GIN index on the stored `tsvector`) to the
serving predicates: tenant, collection, collection generation, active document version
and the generation's embedding space. `EXPLAIN ANALYZE` artifacts are written per variant
(`plan_lexical_*.txt`). The GIN bitmap scan is cheap; the cost on broad queries is
ranking every matching chunk (3,759–5,922 of 11,861 chunks in the haystack below)
before the top-k sort. Tenant-aware candidate reduction is already in place (the tenant
and collection predicates are applied before ranking); a composite tenant+tsvector index
would need `btree_gin` and does not reduce how many rows must be ranked, so it was not
added.

**Relevance dataset** (`benchmarks/relevance.py`, deterministic, versioned in the repo):
20 hand-written topics in 4 areas, 57 documents (20 focused answers with grade 2, every
other one lengthened; 4 area overviews with grade 1; 32 distractors that reuse the
topic's terms; 1 glossary that mentions every term) and 40 queries (a keyword query and
a natural-language question per topic). The corpus is ingested through the API into two
tenants on top of a 2,000-document haystack, and every variant runs through the
production adapter (`PostgresTenantChunkAuthority`), so all serving filters apply.

**Results** (lexical scenario, run `12221616d44a5f`; latency is the lexical leg alone,
p50 of 40 judged queries and of broad haystack queries; 0 foreign documents across 277
returned for the second tenant):

| ranking | Recall@10 | MRR | nDCG@10 | judged p50 | broad p50 / p95 | broad top-10 overlap with `ts_rank_cd` |
|---|---|---|---|---|---|---|
| `ts_rank_cd` (default until M2.0) | 0.925 | 0.800 | 0.816 | 11.3 ms | 409 / 632 ms | — |
| `ts_rank` | 0.938 | 0.766 | 0.812 | 12.2 ms | 161 / 276 ms | 0.735 |
| `two_stage` (`ts_rank` pool of 200, `ts_rank_cd` re-rank) | 0.925 | 0.800 | 0.816 | 18.9 ms | 111 / 132 ms | 0.97 |
| `ts_rank_cd`, length-normalized (1) | 0.912 | 0.716 | 0.757 | | | |
| `ts_rank`, length-normalized (1) | 0.900 | 0.610 | 0.690 | | | 0.07 |
| `two_stage`, length-normalized (1) | 0.912 | 0.716 | 0.757 | | | 0.565 |

Findings and decisions:

- **Default unchanged in M1.8** (`RAGFORGE_LEXICAL_RANKING=ts_rank_cd`; M2.0 replaced it
  with [`weighted`](#lexical-ranking-by-word-rarity)): it has the best MRR and
  nDCG; `ts_rank` is 2.5× faster on broad queries but ranks the right answer first less
  often. Ranking was not changed for speed.
- **Length normalization hurts** on this corpus (the long focused answers are the right
  ones), so `RAGFORGE_LEXICAL_RANK_NORMALIZATION` stays 0.
- **Cover density does not reward phrase proximity here.** The query is an OR of
  stemmed lexemes, and with OR queries `ts_rank_cd` treats every matching lexeme as its
  own cover, so it effectively counts occurrences: a keyword-stuffed chunk can outrank a
  chunk that contains the exact phrase. Questions (MRR ≈ 0.66) are weaker than keyword
  queries (≈ 0.94) partly for that reason; the dense leg and RRF fusion compensate.
  Changing the query to phrase/AND semantics is a relevance change that needs its own
  evaluation.
- **`two_stage`** keeps `ts_rank_cd` order inside a cheaper `ts_rank` candidate pool
  (`RAGFORGE_LEXICAL_RERANK_CANDIDATES`, default 200): identical judged relevance, about
  3.7× faster on broad queries, 3% divergence in broad top-10 results (documents outside
  the pool). It is an opt-in setting for large collections, not the default; it is
  slightly slower on selective queries (an extra sort).
- Judgments are synthetic (written with the corpus), so absolute numbers are optimistic;
  the dataset is for comparing variants, not for claiming a production quality level.

### Scalability and sustained load

**5k / 10k documents** (ingestion scenario, run `12221728178988`, client concurrency 32,
3 indexers, 2 publishers, default admission cap):

| documents | API accepted / errors | API docs/s | API latency p50 / p95 | end-to-end docs/s | outbox backlog peak | indexing lag after last accept |
|---|---|---|---|---|---|---|
| 5,000 (29,382 chunks) | 5,000 / 0 | 15.9 | 1.59 / 4.86 s | 9.9 | 2,610 | 192 s |
| 10,000 more (59,277 chunks) | 10,000 / 0 | 21.3 | 1.43 / 2.18 s | 10.4 | 5,196 | 491 s |

Indexing throughput did not degrade as the corpus grew from 5k to 15k documents, and
the backlog waited in PostgreSQL (outbox pending) rather than in Kafka. Containers stayed bounded over both runs (Kafka 53 % CPU
average, ≤ 0.9 GiB; PostgreSQL 88 % average, ≤ 546 MiB; Qdrant 6 %).

**Retrieval at 10,000 documents** (2 tenants × 5,000, 59,326 chunks; run
`12221753ff01ec`; M1.7 at 2,000 documents for comparison: run `122209500ac733`):

| strategy | c=1 p50, 2k → 10k | c=8 p50, 2k → 10k | c=8 throughput, 10k |
|---|---|---|---|
| dense | 49 → 58 ms | 274 → 291 ms | 27 q/s |
| lexical (`ts_rank_cd`) | 542 ms → 4.6 s | 889 ms → 5.4 s | 1.7 q/s |
| hybrid | 728 ms → 2.7 s | 1.2 → 4.5 s | 2.0 q/s |

No query errors, 0 cross-tenant leaks in 150 probes and 0 citation violations. Dense
retrieval scales with the corpus; the **lexical leg does not**: it ranks every matching
chunk, and the synthetic benchmark queries are broad (random vocabulary), so its cost
grows with the tenant's chunk count. This is the main scalability limit left; see the
`two_stage` measurement below.

**Sustained load** (reliability scenario, run `122216219b41dc`: 300 s at 5 ingests/s
plus continuous queries, 10 windows of 30 s): no query errors, every ingest
acknowledged, staged backlog ≤ 2, query p95 359 ms in the first window and 373 ms in the
last, PostgreSQL connections flat at 32 in every window, process RSS flat or falling
(API 163 → 153 MiB, indexer 86 → 37 MiB). No growth in memory or connections.

**`two_stage` at 10,000 documents** (same corpus and topology, run `12230652fcda22`,
`RAGFORGE_LEXICAL_RANKING=two_stage`; 0 errors, 0 leaks in 100 probes, 0 citation
violations):

| strategy | `ts_rank_cd` (default) c=1 / c=8 p50 | `two_stage` c=1 / c=8 p50 | c=8 throughput |
|---|---|---|---|
| lexical | 4.6 s / 5.4 s | 456 / 723 ms | 1.7 → 12.2 q/s |
| hybrid | 2.7 s / 4.5 s | 494 / 798 ms | 2.0 → 10.3 q/s |

The default was deliberately unchanged in M1.8 (ranking is not changed for speed alone, and
`two_stage` reorders about 3 % of broad top-10 results), but for tenants with tens of
thousands of chunks `two_stage` is the recommended setting: on the judged relevance set
it is indistinguishable from `ts_rank_cd`, and it bounds the expensive cover-density
ranking to `RAGFORGE_LEXICAL_RERANK_CANDIDATES` rows. `ts_rank` still scores every
match, so very broad queries on very large tenants keep a linear cost.

### M1.8 limitations and remaining risks

- **Lexical scaling** (resolved in M2.0, see `weighted`) with the M1.8 default is linear in matching chunks (4.6 s p50
  at about 30k chunks per tenant on broad synthetic queries); `two_stage` is the
  mitigation and needs an explicit opt-in.
- **Fair claim cost** grows with the claimable backlog (window function over every
  claimable row): 8.8 / 20.9 / 50.3 ms per 32-event claim at about 1k / 10k / 50k
  claimable rows (FIFO: 8–10 ms). Acceptable here; a much larger backlog would want a
  bounded per-tenant candidate scan.
- **Admission control** is per publisher and reads consumer-group lag: several
  publishers deciding from the same reading can together exceed the cap by up to one
  batch each; the probe costs broker requests (2/s per publisher by default); if the lag
  cannot be read the publisher admits everything (liveness over strictness, logged once
  per failure streak). The cap is in events, so the wait it imposes scales with indexing
  speed.
- **A killed publisher** still spends the attempt of each event it had claimed (lease
  expiry); only a crash loop during a long outage could exhaust `max_attempts`, and such
  events become dead letters that `ragforge outbox replay-dead-letters` requeues.
- **Outage injection** is publisher-side (aiokafka client calls fail inside a
  bench-owned process); the shared broker was never stopped, so consumer-side broker
  loss relies on the M1.6/M1.7 worker tests.
- **Relevance judgments are synthetic** and written with the corpus; use them to
  compare variants, not as an absolute quality level.
- **Measurement noise:** one host, 5 freshness probes per multitenant run, and host
  throttling/suspension episodes during the session (affected runs are named above and
  excluded from comparisons).
- **Test hygiene (pre-existing):** older integration suites leave `ragforge.it.*`
  topics and `it-*` consumer groups on the RAGForge test broker (about 140 topics and
  28 groups observed); the M1.8 suites delete theirs.

---

## Production Readiness (M1.9 – M2.1)

Guides: [deployment](docs/deployment.md) · [operations and runbooks](docs/operations.md) ·
[capacity](docs/capacity.md) · [configuration](docs/configuration.md)

### Security hardening (M1.9)

Defects found by the audit and fixed, each with a regression test:

| Severity | Defect | Now |
|---|---|---|
| High | A tenant could ingest into a collection id or tenant slug before its owner did and so lock the owner out | an id that belongs to somebody else is never provisioned |
| High | No rate limits, quotas, or request size and time limits: one client could exhaust the service | per-tenant rates, concurrency and quotas; body size and upload time limits; throttling of failed logins |
| High | Anonymous clients could fill the API's memory with many unfinished large uploads (60 clients: 540 MB) | large bodies share a budget (same attack: 72 MB); small requests are not affected |
| High | Anonymous uploads sent byte by byte cost 190 times their size in memory (60 KB held 11 MB; with the 256 allowed connections more than the container has) | kept in one buffer |
| High | Production started with default passwords, test embeddings, or without TLS | staging and production refuse to start; `ragforge config check` explains why |
| High | No TLS or authentication towards Kafka, no certificate verification for PostgreSQL | `SASL_SSL`, `verify-full` |
| Medium | A document could imitate the prompt's delimiters | per-request random fence; hidden characters removed |
| Medium | `/metrics` and the API schema were public in staging | bearer token; schema and docs do not exist |
| Medium | Questions in logs, input echoed in errors, internal error text sent to clients | removed; credentials are redacted from every log line |
| Medium | Quadratic work for some documents, blocking the event loop | linear, and outside the event loop |
| Medium | Events of healthy documents were dead-lettered when Qdrant lost its collection, rejected a key or was overloaded | classified as an outage: they wait |
| Medium | Two concurrent schema migrations deadlocked | they wait for each other |
| Medium | Documents of more than 1,927 chunks always failed with status 500 | stored in batches |
| Medium | The ONNX runtime sent usage data to its vendor | disabled |
| Low | No retention: deleted text stayed in PostgreSQL for ever | `ragforge ops purge` |

RAGForge never fetches a URL supplied by a user, so SSRF, redirects and DNS rebinding are
not reachable; a test pins that no such code is added unnoticed.

What the application enforces and what the infrastructure must provide is listed in
[deployment.md](docs/deployment.md#who-protects-what).

### LLM models

Groq shut down the former default `llama-3.3-70b-versatile` on 16 August 2026, and OpenAI
ends `gpt-4o-mini` on 14 January 2027. The defaults are now `openai/gpt-oss-120b` (Groq) and
`gpt-6-luna` (OpenAI), the replacements that the providers name. A retired model now triggers
the fallback instead of failing every query, and an empty completion (a reasoning model that
used up its tokens) counts as a failure instead of an answer. The Groq model has been
[evaluated with real questions](docs/evaluation.md#real-answers). The OpenAI model has not: the
configured key was rejected. The post-deployment smoke test shows which provider answered.

### Lexical ranking by word rarity

PostgreSQL's ranking functions count every word alike. In a large collection, chunks full of
the query's common words therefore outranked the only chunk that contains its rare word. The
new default, `RAGFORGE_LEXICAL_RANKING=weighted`:

1. reads how common each query word is from the statistics PostgreSQL keeps for its planner,
2. searches by the rare words first, and by the common ones only if too few chunks match,
3. scores each word by its frequency times its rarity in the tenant's own collection (the
   BM25 formula), and adds proximity for the best 200 chunks.

At most 5,000 matches are ranked, so the time no longer grows with every matching chunk. All
tenant and generation filters are the same as before. The planner's statistics cover all
tenants; they only decide which words are searched first, and never enter a score.

One process; the large tenant owns 80 % of the chunks; queries contain one word that exists
in a single document (scale scenario; `weighted` from run `122317517f1b43`, the others from `122315426dc97b`
and `1223160301be99`):

| Chunks | Ranking | Document found in the top 10 | Median, 1 search at a time | Median, 8 at a time |
|---|---|---|---|---|
| 20,000 | `ts_rank_cd` (old default) | 18 % | 1,239 ms | 2,414 ms |
| 20,000 | `two_stage` | 22 % | 489 ms | 688 ms |
| 20,000 | `weighted` | 100 % | 81 ms | 169 ms |
| 100,000 | `two_stage` | 18 % | 2,448 ms | 2,450 ms |
| 100,000 | `weighted` | 100 % | 223 ms | 155 ms |

The laptop also ran other projects; repeated runs of `weighted` at 100,000 chunks differed by a
factor of two (also visible above: one search at a time was slower than eight).

Hybrid search found the document in every case, because dense search did; it gains the speed.

Judged queries with real embeddings (`quality` scenario: 40 graded queries, top 5,
117 documents, `weighted` from run `122317476043ba`, the others from `12231722e03512`):

| Search | Ranking | Recall@5 | MRR | nDCG@5 |
|---|---|---|---|---|
| dense | | 0.625 | 0.638 | 0.632 |
| lexical | `ts_rank_cd`, `two_stage` (same results) | 0.775 | **0.815** | **0.792** |
| lexical | `weighted` | **0.812** | 0.753 | 0.776 |
| hybrid | `ts_rank_cd`, `two_stage` (same results) | 0.750 | **0.788** | **0.767** |
| hybrid | `weighted` | **0.787** | 0.771 | 0.765 |

In a small collection the choice is therefore a trade: `weighted` puts more of the right
documents into the top 5, and the best one slightly less often in first place. The result is
clear only in large collections, where the other rankings lose rare words. The queries are
synthetic; judge with your own questions before relying on a difference of this size.

M2.2 repeated the comparison on 300 questions about 5,183 scientific abstracts: there `weighted`
reached an MRR of 0.661 and `ts_rank_cd` 0.353. It therefore stays the default. Score fusion and
a cross-encoder improve the order further ([docs/evaluation.md](docs/evaluation.md)).

A limit to know: a query made only of words that occur in most chunks ranks a part of its
matches, so its results can vary slightly between runs.

### Defects found by the qualification with real embeddings (M2.0)

| Severity | Defect | Now |
|---|---|---|
| High | Two indexing workers starting on an empty Qdrant both created the collection; the loser received a conflict and exited. The production setup starts two | the loser validates the collection of the winner and continues; tested with eight at once |
| High | The default Groq model no longer exists, and the error did not trigger the fallback: every query failed | new defaults; a retired model triggers the fallback |
| High | Lexical search in a large tenant took 1.2 s to 2.4 s and found a unique word in 18 % of the cases | `weighted` ranking, see above |
| Medium | 86 known vulnerabilities in three locked packages (most in `pillow`) | updated; one without a fix remains, in a Pillow function that is never called |
| High | On a busy host, rebuilding the search index after a loss of Qdrant stopped after the client's fixed 5 seconds, with a message that named the wrong server | `RAGFORGE_QDRANT_TIMEOUT_SECONDS` (20); timeouts are named as such |
| Medium | Several workers on one host each used all CPUs for embedding | `RAGFORGE_EMBEDDING_THREADS` |

Capacity, throughput and the behaviour during outages: [capacity.md](docs/capacity.md).

### Deployment engineering (M2.1)

- **Image**: one non-root image for all roles, read-only root file system, no capabilities,
  the embedding model included, so that no process needs internet access to start.
- **Installation**: [compose.production.yml](deploy/compose.production.yml) with secrets as
  files, separate database roles for migrations and for the application, health checks, and
  memory, CPU and process limits.
- **Update**: [deploy.sh](deploy/deploy.sh) checks the configuration, migrates, starts, runs a
  smoke test and returns to the previous image by itself when that fails.
- **Monitoring**: [Prometheus rules](deploy/prometheus/alerts.yml), one runbook per alert.
- **Pipeline**: [ci.yml](.github/workflows/ci.yml) tests, scans dependencies, secrets and the
  image, and rehearses the deployment. [release.yml](.github/workflows/release.yml) starts by
  hand only and its deployment step is disabled.
- **Rehearsal**: `bash deploy/rehearsal/run.sh all` installs everything on an isolated network
  with TLS, then runs the failure, restore, rotation and rollback drills and removes it.
