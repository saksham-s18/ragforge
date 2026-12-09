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
│ Groq Primary (llama-3.3-70b-versatile)│
└───────────────────┬───────────────────┘
                    │ Fallback-eligible failure (timeout, 5xx, rate-limit)
                    ↓
┌───────────────────────────────────────┐
│ OpenAI Backup (gpt-4o-mini)           │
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
   - Default flagship model: `llama-3.3-70b-versatile`.
   - Full support for configurable timeout, sampling temperature, max output tokens, and granular exception mapping.

3. **OpenAI Fallback Adapter (`OpenAILLMProvider`)**:
   - Enterprise-grade backup provider using official async OpenAI SDK (`AsyncOpenAI`).
   - Default model: `gpt-4o-mini`.
   - Configurable generation parameters and complete isolation within the adapter layer.

4. **Resilient Provider Router & Controlled Fallback (`LLMRouter`)**:
   - Automatically attempts generation with the primary provider (Groq by default).
   - If a transient or capacity error occurs (e.g. `LLMRateLimitError`, `LLMTimeoutError`, `LLMConnectionError`, or HTTP 503 `LLMProviderUnavailableError`), the router seamlessly invokes the configured fallback provider (OpenAI).
   - **Fast-Fail on Non-Transient Errors**: Programming errors, configuration errors (`LLMConfigurationError`), and authentication failures (`LLMAuthenticationError`) never trigger fallback and fail immediately with sanitized logs.
   - Comprehensive error reporting via `AllLLMProvidersFailedError` when both providers fail.

5. **Grounded Prompt Construction (`PromptBuilder`)**:
   - Strict system instructions instructing the LLM to rely solely on provided context.
   - Prevents prompt injection by treating retrieved document text strictly as evidence, never directives.
   - Explicit instructions to acknowledge uncertainty if context is insufficient.

6. **Application-Managed Source / Citation Mapping**:
   - **The LLM never generates citation IDs.**
   - Provenance is maintained deterministically by RAGForge:
     - Document UUID
     - Chunk UUID
     - Source file path & section header
     - Character offsets (`start_char_idx`, `end_char_idx`)
     - Relevance similarity score
     - Verifiable content snippet

7. **FastAPI Query Endpoint (`POST /api/v1/query`)**:
   - Production HTTP API endpoint accepting natural language questions and returning grounded answers with structured source references.

## Retrieval Evaluation (Stage 9)

RAGForge features an independent, deterministic evaluation framework designed to benchmark retrieval quality without relying on nondeterministic LLM judges.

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

## Retrieval Reranking (Stage 10)

RAGForge implements a two-stage retrieval architecture decoupling initial candidate generation from final context selection:

1. **Why Reranking Exists**:
   - Initial vector search (bi-encoder dense retrieval) is fast and effective at identifying a broad candidate pool ($K = 20$). However, dense vector embeddings can exhibit semantic blindness toward exact keyword matches, domain codes, or subtle query phrasing.
   - Second-stage reranking evaluates candidate chunks with higher precision, placing the most relevant evidence at the top ranks ($K = 5$) before prompt assembly.

2. **Candidate Retrieval vs. Final Selection**:
   - **Candidate Retrieval (`candidate_k`)**: `RetrievalService` retrieves an expanded candidate pool (default: 20) from the vector store.
   - **Reranker Scoring**: `BaseReranker` scores each candidate against the query.
   - **Final Context Selection (`top_k`)**: The top $K$ reranked chunks (default: 5) are selected for `PromptBuilder` and LLM answer synthesis.

3. **Deterministic Lexical Reranker (`DeterministicReranker`)**:
   - Built-in, reproducible reranker operating completely offline with zero network or external API requirements.
   - Calculates lexical relevance using:
     - **Query Term Overlap**: Fraction of unique query tokens present in chunk text.
     - **Term Frequency**: Capped term frequency score reflecting keyword salience.
     - **Exact Phrase Matching**: Bonus for matching the contiguous query phrase.
     - **Deterministic Tie-Breaking**: Breaks ties deterministically via initial vector score, original rank, and chunk UUID.

4. **Provenance Preservation**:
   - Original vector retrieval scores (`score`) and all chunk metadata (document IDs, section headers, character offsets) are strictly preserved.
   - Second-stage relevance score is stored separately as `rerank_score`.

5. **Production Extension Points**:
   - The clean `BaseReranker` port abstraction enables drop-in neural cross-encoders (such as BGE Reranker, Cohere, or ColBERT) without modifying core retrieval services.

---

## Configuration & Environment Variables

Configure RAGForge via `.env` or system environment variables:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `RAGFORGE_LLM_PROVIDER` | `groq` | Primary LLM provider (`groq` or `openai`) |
| `RAGFORGE_LLM_MODEL` | `llama-3.3-70b-versatile` | Model identifier for primary provider |
| `RAGFORGE_LLM_FALLBACK_PROVIDER` | `openai` | Optional fallback provider (`openai` or `groq`) |
| `RAGFORGE_LLM_FALLBACK_MODEL` | `gpt-4o-mini` | Model identifier for fallback provider |
| `GROQ_API_KEY` | None | API key for Groq Cloud (or `RAGFORGE_GROQ_API_KEY`) |
| `OPENAI_API_KEY` | None | API key for OpenAI (or `RAGFORGE_OPENAI_API_KEY`) |
| `RAGFORGE_LLM_TEMPERATURE` | `0.0` | Sampling temperature for generation (0.0 = deterministic) |
| `RAGFORGE_LLM_MAX_TOKENS` | `1024` | Maximum output tokens generated per answer |
| `RAGFORGE_LLM_TIMEOUT` | `30.0` | Request timeout in seconds for upstream LLM calls |
| `RAGFORGE_QDRANT_URL` | `http://localhost:6333` | Endpoint for Qdrant vector database |
| `RAGFORGE_QDRANT_COLLECTION` | `ragforge_chunks` | Collection name for chunk vector index |
| `RAGFORGE_QDRANT_VECTOR_DIMENSION` | `64` (`.env.example`: `384`) | Vector dimension (must match effective embedding provider; auto-resolved for `fastembed` if unset) |
| `RAGFORGE_EMBEDDING_PROVIDER` | `deterministic` (`.env.example`: `fastembed`) | Dense embedding provider (`deterministic` or `fastembed`) |
| `RAGFORGE_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Model identifier when `RAGFORGE_EMBEDDING_PROVIDER=fastembed` |
| `RAGFORGE_HYBRID_ENABLED` | `false` | Enable persistent BM25 lexical index + RRF score fusion |
| `RAGFORGE_DEFAULT_SEARCH_STRATEGY` | `dense` | Default retrieval strategy (`dense`, `sparse`, or `hybrid`; `sparse` and `hybrid` require `RAGFORGE_HYBRID_ENABLED=true`) |
| `RAGFORGE_RERANKING_ENABLED` | `false` | Whether second-stage reranking is enabled |
| `RAGFORGE_RERANKER_PROVIDER` | `deterministic` | Reranker provider identifier (`deterministic`) |
| `RAGFORGE_RERANK_CANDIDATE_K` | `20` | Candidate chunk retrieval depth before reranking |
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

3. Start Qdrant vector database:
   ```bash
   docker compose up -d
   ```

4. Index documents into Qdrant:
   ```bash
   uv run python -m ragforge.cli index path/to/docs/
   # Opt-in removal of state/index entries for files deleted from a directory:
   uv run python -m ragforge.cli index path/to/docs/ --prune
   ```

5. Launch the FastAPI server:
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
  "model": "llama-3.3-70b-versatile"
}
```

---

## Testing & Validation

The test suite runs 100% offline without requiring external network connectivity or real API keys.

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
- **Evidence Isolation**: The grounded prompt builder enforces that retrieved document contents are treated strictly as reference data, preventing prompt injection attacks from overriding system guidelines.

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
