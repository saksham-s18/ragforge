import copy
import hashlib
import json
import math
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    SecretStr,
    field_validator,
    model_validator,
)

from ragforge.domain.enums import (
    AnswerStatus,
    ApiCredentialStatus,
    ApiScope,
    ClaimStatus,
    DocumentLifecycleStatus,
    DocumentStatus,
    DocumentVersionStatus,
    EmbeddingDistance,
    EmbeddingMigrationStatus,
    EmbeddingSpaceStatus,
    IndexingJobStatus,
    IndexingJobType,
    IndexingStatus,
    MimeType,
    OutboxEventStatus,
    SearchStrategy,
)
from ragforge.domain.layout import DocumentLayout


class Document(BaseModel):
    """Represents an ingested document entity."""

    id: UUID = Field(default_factory=uuid4)
    title: str
    source_type: MimeType
    content_hash: str
    raw_content: str | None = None
    # Structure of ``raw_content``, known for documents extracted from files.
    layout: DocumentLayout | None = None
    file_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    status: DocumentStatus = DocumentStatus.PENDING
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ChunkMetadata(BaseModel):
    """Granular positional and structural metadata for a chunk."""

    page_number: int | None = None
    section_header: str | None = None
    start_char_idx: int | None = None
    end_char_idx: int | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """Represents a discrete text chunk extracted from a Document."""

    id: UUID = Field(default_factory=uuid4)
    document_id: UUID
    chunk_index: int
    content: str
    token_count: int
    content_hash: str
    metadata: ChunkMetadata = Field(default_factory=ChunkMetadata)
    dense_vector: list[float] | None = None
    sparse_vector: dict[int, float] | None = None


class Query(BaseModel):
    """Represents an incoming retrieval query with execution parameters."""

    id: UUID = Field(default_factory=uuid4)
    raw_query: str
    transformed_queries: list[str] = Field(default_factory=list)
    filters: dict[str, Any] | None = None
    top_k: int = 10
    score_threshold: float | None = None
    search_strategy: SearchStrategy = SearchStrategy.HYBRID


class RetrievedChunk(BaseModel):
    """Represents a chunk retrieved from a vector store or ranking service."""

    chunk: Chunk
    score: float
    retrieval_type: str = "dense"
    rank: int
    dense_score: float | None = None
    lexical_score: float | None = None
    rerank_score: float | None = None


# Version of the canonical fingerprint encoding below. Bump only together with a data
# migration: stored fingerprints of existing embedding spaces are compared against it.
EMBEDDING_SPACE_FINGERPRINT_VERSION = 1
_PROVIDER_RE = re.compile(r"^[a-z0-9_.-]{1,64}$")
_QDRANT_COLLECTION_RE = re.compile(r"^[A-Za-z0-9_.-]{1,255}$")
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


def compute_embedding_space_fingerprint(
    *,
    provider: str,
    model: str,
    model_revision: str,
    dimension: int,
    distance: str,
) -> str:
    """Stable SHA-256 identity of an embedding function and its vector geometry.

    Two spaces with equal fingerprints produce interchangeable vectors; any change of
    provider, model, revision, dimension or distance yields a different fingerprint.
    """
    canonical = json.dumps(
        {
            "v": EMBEDDING_SPACE_FINGERPRINT_VERSION,
            "provider": provider,
            "model": model,
            "model_revision": model_revision,
            "dimension": dimension,
            "distance": distance,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def is_valid_qdrant_collection_name(name: str) -> bool:
    """Whether ``name`` is an acceptable Qdrant collection name for an embedding space."""
    return bool(_QDRANT_COLLECTION_RE.fullmatch(name))


class EmbeddingSpaceSpec(BaseModel):
    """What determines an embedding space's vectors: provider, model and geometry."""

    model_config = ConfigDict(frozen=True)

    provider: str
    model: str
    model_revision: str = ""
    dimension: int = Field(ge=1, le=65536)
    distance: EmbeddingDistance = EmbeddingDistance.COSINE

    @field_validator("provider", mode="before")
    @classmethod
    def _normalize_provider(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip().lower()
            if not _PROVIDER_RE.fullmatch(value):
                raise ValueError("provider must match [a-z0-9_.-]{1,64}.")
        return value

    @field_validator("model", "model_revision", mode="before")
    @classmethod
    def _strip_text(cls, value: Any, info: Any) -> Any:
        if isinstance(value, str):
            value = value.strip()
            if info.field_name == "model" and not 1 <= len(value) <= 512:
                raise ValueError("model must be 1-512 characters.")
            if info.field_name == "model_revision" and len(value) > 128:
                raise ValueError("model_revision must be at most 128 characters.")
        return value

    @property
    def fingerprint(self) -> str:
        return compute_embedding_space_fingerprint(
            provider=self.provider,
            model=self.model,
            model_revision=self.model_revision,
            dimension=self.dimension,
            distance=self.distance.value,
        )


class EmbeddingSpaceRecord(BaseModel):
    """A registered, immutable embedding space and the vector index that holds it."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    name: str = Field(min_length=1, max_length=255)
    spec: EmbeddingSpaceSpec
    fingerprint: str
    qdrant_collection: str
    status: EmbeddingSpaceStatus = EmbeddingSpaceStatus.ACTIVE
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    retired_at: datetime | None = None

    @field_validator("fingerprint")
    @classmethod
    def _validate_fingerprint(cls, value: str) -> str:
        if not _FINGERPRINT_RE.fullmatch(value):
            raise ValueError("fingerprint must be 64 lowercase hex characters.")
        return value

    @field_validator("qdrant_collection")
    @classmethod
    def _validate_qdrant_collection(cls, value: str) -> str:
        if not is_valid_qdrant_collection_name(value):
            raise ValueError("qdrant_collection must match [A-Za-z0-9_.-]{1,255}.")
        return value

    @property
    def dimension(self) -> int:
        return self.spec.dimension

    @property
    def fingerprint_matches_spec(self) -> bool:
        """False when the stored fingerprint does not describe the stored spec."""
        return self.fingerprint == self.spec.fingerprint


class EmbeddingMigrationRecord(BaseModel):
    """Durable state of one collection's move from a source to a target embedding space."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    tenant_id: UUID
    collection_id: UUID
    source_space_id: UUID
    target_space_id: UUID
    source_generation: int = Field(ge=1)
    target_generation: int = Field(ge=1)
    status: EmbeddingMigrationStatus
    requested_by: str
    last_error: str | None = None
    verification: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime
    activated_at: datetime | None = None
    rolled_back_at: datetime | None = None
    finished_at: datetime | None = None
    cleanup_completed_at: datetime | None = None
    last_verified_at: datetime | None = None
    # M1.8 online backfill: last document id covered by a committed batch, copies staged
    # by the backfill, and when every document existing at initialization was covered.
    backfill_cursor: UUID | None = None
    backfill_staged: int = Field(default=0, ge=0)
    backfill_completed_at: datetime | None = None

    @property
    def backfill_complete(self) -> bool:
        return self.backfill_completed_at is not None

    @property
    def serving_generation(self) -> int:
        """Collection generation that serves queries in this state."""
        if self.status in (EmbeddingMigrationStatus.ACTIVATED, EmbeddingMigrationStatus.COMPLETED):
            return self.target_generation
        return self.source_generation

    @property
    def standby_generation(self) -> int:
        """The other generation: being built, retained for rollback, or retired."""
        if self.serving_generation == self.target_generation:
            return self.source_generation
        return self.target_generation

    @property
    def is_open(self) -> bool:
        return self.status in (
            EmbeddingMigrationStatus.RUNNING,
            EmbeddingMigrationStatus.ACTIVATED,
            EmbeddingMigrationStatus.ROLLED_BACK,
        )


class TenantContext(BaseModel):
    """Authenticated tenant identity plus the collection it wants to retrieve from.

    ``tenant_id`` must originate from API authentication, never from request input.
    ``collection_id`` is request-selectable but only ever resolved *within* that tenant.
    """

    model_config = ConfigDict(frozen=True)

    tenant_id: UUID
    collection_id: UUID


class TenantScope(BaseModel):
    """Fully resolved, PostgreSQL-authoritative retrieval boundary for one request.

    Produced only by a ``BaseTenantChunkAuthority``; carries the collection generation
    that was active at resolution time so every channel searches the same epoch.
    """

    model_config = ConfigDict(frozen=True)

    tenant_id: UUID
    collection_id: UUID
    collection_generation: int = Field(ge=1)
    vector_dimension: int = Field(ge=1)
    # Embedding space bound to ``collection_generation``; ``None`` for collections that
    # predate embedding spaces (served by the deployment's configured provider/index).
    embedding_space: EmbeddingSpaceRecord | None = None
    # Serving epoch observed at resolution. Unlike the generation number it never
    # repeats, so an activation followed by a rollback (A -> B -> A) is still a change.
    serving_epoch: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_space_dimension(self) -> "TenantScope":
        if (
            self.embedding_space is not None
            and self.embedding_space.dimension != self.vector_dimension
        ):
            raise ValueError("vector_dimension must equal the embedding space dimension.")
        return self


class ApiCredentialRecord(BaseModel):
    """A stored API credential. Never contains the plaintext secret.

    ``secret_hash`` is populated only when loaded for verification and is excluded from
    ``repr`` and serialization so it cannot leak through logs or API responses.
    """

    model_config = ConfigDict(frozen=True)

    id: UUID
    tenant_id: UUID
    key_id: str
    name: str
    scopes: frozenset[ApiScope]
    status: ApiCredentialStatus
    created_at: datetime
    created_by: str
    expires_at: datetime | None = None
    revoked_at: datetime | None = None
    revoked_reason: str | None = None
    last_used_at: datetime | None = None
    rotated_from_id: UUID | None = None
    hash_algorithm: str = "sha256"
    secret_hash: str | None = Field(default=None, repr=False, exclude=True)
    tenant_status: str | None = Field(default=None, repr=False, exclude=True)

    def effective_status(self, now: datetime) -> str:
        """``revoked``, ``expired`` or ``active`` as of ``now``."""
        if self.status == ApiCredentialStatus.REVOKED:
            return "revoked"
        if self.expires_at is not None and self.expires_at <= now:
            return "expired"
        return "active"


class IssuedApiKey(BaseModel):
    """A newly created credential plus its plaintext key, available exactly once."""

    model_config = ConfigDict(frozen=True)

    credential: ApiCredentialRecord
    api_key: SecretStr


class AuthenticatedPrincipal(BaseModel):
    """The verified caller of one request: always exactly one tenant."""

    model_config = ConfigDict(frozen=True)

    tenant_id: UUID
    scopes: frozenset[ApiScope]
    source: Literal["managed", "static"]
    credential_id: UUID | None = None
    key_id: str | None = None


class Citation(BaseModel):
    """Direct attribution mapping from an answer back to a source chunk."""

    chunk_id: UUID
    document_id: UUID
    document_title: str
    page_number: int | None = None
    matched_text_snippet: str


class DocumentIndexRecord(BaseModel):
    """Record tracking the indexed state of a document for incremental indexing."""

    file_path: str
    document_id: UUID
    content_hash: str
    chunk_count: int = 0
    identity_version: int = 1
    indexing_fingerprint: str | None = None
    collection_name: str | None = None
    indexed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentIndexingResult(BaseModel):
    """Outcome for an individual document during an indexing run."""

    file_path: str
    status: IndexingStatus
    document_id: UUID | None = None
    chunk_count: int = 0
    content_hash: str | None = None
    error: str | None = None


class IndexingResult(BaseModel):
    """Aggregate statistics and document outcomes for an indexing execution."""

    discovered_documents: int = 0
    indexed_documents: int = 0
    updated_documents: int = 0
    skipped_documents: int = 0
    failed_documents: int = 0
    pruned_documents: int = 0
    chunks_created: int = 0
    vectors_upserted: int = 0
    duration_seconds: float = 0.0
    documents: list[DocumentIndexingResult] = Field(default_factory=list)
    stale_documents: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @property
    def total_processed(self) -> int:
        """Total number of documents evaluated during the run."""
        return (
            self.indexed_documents
            + self.updated_documents
            + self.skipped_documents
            + self.failed_documents
        )

    @property
    def is_success(self) -> bool:
        """True if no document-level failures occurred during indexing."""
        return self.failed_documents == 0


class LLMUsage(BaseModel):
    """Token consumption metadata for an LLM generation call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class GenerationRequest(BaseModel):
    """Provider-agnostic request parameters for text generation."""

    prompt: str
    system_prompt: str | None = None
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def __init__(
        self,
        prompt: str | None = None,
        system_prompt: str | None = None,
        user_prompt: str | None = None,
        system_instruction: str | None = None,
        **kwargs: Any,
    ) -> None:
        effective_prompt = prompt if prompt is not None else user_prompt
        if effective_prompt is None:
            effective_prompt = kwargs.pop("prompt", None) or kwargs.pop("user_prompt", "")
        effective_system = system_prompt if system_prompt is not None else system_instruction
        if effective_system is None:
            effective_system = kwargs.pop("system_prompt", None) or kwargs.pop(
                "system_instruction", None
            )
        super().__init__(
            prompt=effective_prompt,
            system_prompt=effective_system,
            **kwargs,
        )

    @property
    def user_prompt(self) -> str:
        """Alias for prompt."""
        return self.prompt

    @property
    def system_instruction(self) -> str | None:
        """Alias for system_prompt."""
        return self.system_prompt


class GenerationResponse(BaseModel):
    """Provider-agnostic response payload containing generated text and execution provenance."""

    text: str
    provider: str
    model: str
    usage: LLMUsage | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def content(self) -> str:
        """Convenience alias for generated text."""
        return self.text


class SourceReference(BaseModel):
    """Granular provenance attribution linking a generated answer back to a source chunk."""

    document_id: UUID | str
    chunk_id: UUID | str
    source_path: str | None = None
    document_title: str | None = None
    section_header: str | None = None
    page_number: int | None = None
    start_char_idx: int | None = None
    end_char_idx: int | None = None
    score: float = 0.0
    rerank_score: float | None = None
    content_snippet: str = ""

    def __init__(
        self,
        start_char: int | None = None,
        end_char: int | None = None,
        **kwargs: Any,
    ) -> None:
        if start_char is not None and "start_char_idx" not in kwargs:
            kwargs["start_char_idx"] = start_char
        if end_char is not None and "end_char_idx" not in kwargs:
            kwargs["end_char_idx"] = end_char
        super().__init__(**kwargs)

    @property
    def start_char(self) -> int | None:
        """Alias for start_char_idx."""
        return self.start_char_idx

    @property
    def end_char(self) -> int | None:
        """Alias for end_char_idx."""
        return self.end_char_idx


class AnswerCitation(BaseModel):
    """Place in a document that an answer cites as ``[number]``."""

    number: int
    document_id: UUID | str
    chunk_id: UUID | str
    document_title: str | None = None
    source_path: str | None = None
    page_number: int | None = None
    # Last page, if the cited passage goes over a page break.
    page_end: int | None = None
    section_path: list[str] = Field(default_factory=list)


class AnswerClaim(BaseModel):
    """One sentence of an answer and what the documents say about it.

    The status is the result of an automatic check, not a proof of truth.
    """

    text: str
    status: ClaimStatus
    # Documents the answer cites for it, and those that were found to support or deny it.
    citations: list[int] = Field(default_factory=list)
    evidence: list[int] = Field(default_factory=list)


class RAGResponse(BaseModel):
    """End-to-end grounded response produced by RAGGenerationService."""

    question: str = ""
    answer: str
    sources: list[SourceReference] = Field(default_factory=list)
    provider: str
    model: str
    # The following are set by the grounded prompt only (see services/prompt.py).
    status: AnswerStatus | None = None
    citations: list[AnswerCitation] = Field(default_factory=list)
    claims: list[AnswerClaim] = Field(default_factory=list)
    usage: LLMUsage | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RAGQueryRequest(BaseModel):
    """User query payload for RAG retrieval and answer synthesis."""

    question: str
    top_k: int = 5
    filters: dict[str, Any] | None = None
    score_threshold: float | None = None
    temperature: float = 0.0
    max_tokens: int | None = None
    search_strategy: SearchStrategy | None = None


class EvidencePassage(BaseModel):
    """Where a document states a fact."""

    document: str = Field(description="Source path of the document.")
    text: str = Field(min_length=1, description="Verbatim excerpt of the document.")
    pages: list[int] = Field(
        default_factory=list, description="Pages with the excerpt, found independently."
    )


class EvidenceFact(BaseModel):
    """A fact that an answer needs; any one of the passages is enough to know it."""

    any_of: list[EvidencePassage] = Field(min_length=1)


class EvaluationCase(BaseModel):
    """A single evaluation query and its ground-truth relevance criteria."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    question: str
    expected_answer: str | None = None
    expected_facts: list[str] = Field(default_factory=list)
    expected_sources: list[str] = Field(default_factory=list)
    expected_chunks: list[str] = Field(default_factory=list)
    relevance: dict[str, int] = Field(
        default_factory=dict,
        description="Graded judgments: document source path -> 0 (irrelevant) to 3 (best).",
    )
    relevant_passages: list[str] = Field(
        default_factory=list, description="Verbatim excerpts of the corpus that answer it."
    )
    evidence: list[EvidenceFact] = Field(
        default_factory=list,
        description="Facts a complete answer needs, each with the passages that state it.",
    )
    answerable: bool = Field(
        default=True, description="False when the corpus deliberately holds no answer."
    )
    category: str | None = None
    difficulty: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def judgments(self) -> dict[str, int]:
        """Graded judgments; plain ``expected_sources`` count as grade 1."""
        return dict(self.relevance) or dict.fromkeys(self.expected_sources, 1)

    @model_validator(mode="before")
    @classmethod
    def _normalize_case_input(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)  # the caller's object stays as it is
            # Normalize sources/documents (supports expected_source, expected_document)
            raw_sources = data.get("expected_sources") or data.get("expected_documents") or []
            if isinstance(raw_sources, str):
                raw_sources = [raw_sources]
            elif isinstance(raw_sources, (list, tuple)):
                raw_sources = list(raw_sources)
            else:
                raw_sources = []

            single_source = data.get("expected_source") or data.get("expected_document")
            if single_source and single_source not in raw_sources:
                raw_sources.append(single_source)
            data["expected_sources"] = raw_sources

            # Normalize chunks (supports expected_chunk, expected_chunks)
            raw_chunks = data.get("expected_chunks") or []
            if isinstance(raw_chunks, str):
                raw_chunks = [raw_chunks]
            elif isinstance(raw_chunks, (list, tuple)):
                raw_chunks = list(raw_chunks)
            else:
                raw_chunks = []

            single_chunk = data.get("expected_chunk")
            if single_chunk and single_chunk not in raw_chunks:
                raw_chunks.append(single_chunk)
            data["expected_chunks"] = raw_chunks

            # Normalize facts (supports expected_fact, expected_facts)
            raw_facts = data.get("expected_facts") or []
            if isinstance(raw_facts, str):
                raw_facts = [raw_facts]
            elif isinstance(raw_facts, (list, tuple)):
                raw_facts = list(raw_facts)
            else:
                raw_facts = []

            single_fact = data.get("expected_fact")
            if single_fact and single_fact not in raw_facts:
                raw_facts.append(single_fact)
            data["expected_facts"] = raw_facts

            # Normalize expected_answer (supports expected_answers)
            if not data.get("expected_answer") and data.get("expected_answers"):
                ans = data.get("expected_answers")
                data["expected_answer"] = ans[0] if isinstance(ans, list) and ans else str(ans)
        return data


class EvaluationDataset(BaseModel):
    """Collection of evaluation cases for benchmark execution."""

    name: str = "default"
    version: str = "0"
    split: str | None = Field(
        default=None, description="'dev' for tuning, 'test' for held-out confirmation."
    )
    description: str | None = None
    corpus: str | None = Field(
        default=None, description="Corpus file (JSON Lines), relative to the dataset file."
    )
    cases: list[EvaluationCase] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int) -> EvaluationCase:
        return self.cases[index]


class CaseEvaluationResult(BaseModel):
    """Evaluation metrics and details for a single evaluation case."""

    case_id: str
    question: str
    retrieved_count: int
    relevant_retrieved_count: int
    total_expected_relevant: int
    first_relevant_rank: int | None = None
    reciprocal_rank: float = 0.0
    recall_at_k: dict[int, float] = Field(default_factory=dict)
    precision_at_k: dict[int, float] = Field(default_factory=dict)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    relevant_chunk_ids: list[str] = Field(default_factory=list)


class RetrievalEvaluationReport(BaseModel):
    """Aggregated retrieval evaluation report across a benchmark dataset."""

    dataset_name: str = "default"
    total_cases: int = 0
    k_values: list[int] = Field(default_factory=lambda: [1, 3, 5])
    mean_recall_at_k: dict[int, float] = Field(default_factory=dict)
    mean_precision_at_k: dict[int, float] = Field(default_factory=dict)
    mean_reciprocal_rank: float = 0.0
    duration_seconds: float = 0.0
    case_results: list[CaseEvaluationResult] = Field(default_factory=list)

    @property
    def mrr(self) -> float:
        """Convenience alias for mean_reciprocal_rank."""
        return self.mean_reciprocal_rank

    def recall_at(self, k: int) -> float:
        """Return Mean Recall@K for the specified K."""
        return self.mean_recall_at_k.get(k, 0.0)

    def precision_at(self, k: int) -> float:
        """Return Mean Precision@K for the specified K."""
        return self.mean_precision_at_k.get(k, 0.0)

    def format_text_report(self) -> str:
        """Format a human-readable evaluation summary matching the CLI specification."""
        lines = [
            "Evaluation Report",
            "-----------------",
            f"Cases: {self.total_cases}",
        ]
        for k in self.k_values:
            lines.append(f"Recall@{k}: {self.recall_at(k):.4f}")
        for k in self.k_values:
            lines.append(f"Precision@{k}: {self.precision_at(k):.4f}")
        lines.append(f"MRR: {self.mean_reciprocal_rank:.4f}")
        return "\n".join(lines)


def _require_non_empty_str(value: str, field_name: str) -> str:
    """Validate that a string field is non-empty after trimming whitespace."""
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty or whitespace-only.")
    return normalized


def _require_tz_aware(value: datetime, field_name: str) -> datetime:
    """Validate that a timestamp includes timezone information for PostgreSQL TIMESTAMPTZ parity."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware.")
    return value


def _validate_json_native_value(value: Any, path: str) -> None:
    """Recursively ensure values are strict finite JSON-native primitives."""
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains non-finite float value {value!r}.")
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _validate_json_native_value(item, f"{path}[{idx}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} dict key {key!r} must be a string for JSON encoding.")
            _validate_json_native_value(item, f"{path}.{key}")
        return
    raise ValueError(f"{path} contains unsupported non-JSON-native type '{type(value).__name__}'.")


def _freeze_json_value(value: Any) -> Any:
    """Deep-freeze mappings and sequences inside EventEnvelope payloads."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_json_value(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json_value(item) for item in value)
    return value


def _unfreeze_json_value(value: Any) -> Any:
    """Convert frozen payload structures back into standard JSON-serializable containers."""
    if isinstance(value, Mapping):
        return {key: _unfreeze_json_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_unfreeze_json_value(item) for item in value]
    return value


FrozenEventPayload = Annotated[
    Mapping[str, Any],
    PlainSerializer(_unfreeze_json_value, return_type=dict[str, Any]),
]


class StoredDocumentRecord(BaseModel):
    """Authoritative stored document aggregate record scoped by tenant and collection."""

    id: UUID = Field(default_factory=uuid4)
    tenant_id: UUID
    collection_id: UUID
    canonical_source_path: str
    title: str
    mime_type: MimeType
    status: DocumentLifecycleStatus = DocumentLifecycleStatus.ACTIVE
    current_version_id: UUID | None = None
    active_generation: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    deleted_at: datetime | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("canonical_source_path", "title")
    @classmethod
    def _validate_non_blank_strings(cls, value: str, info: Any) -> str:
        return _require_non_empty_str(value, info.field_name)

    @field_validator("created_at", "updated_at")
    @classmethod
    def _validate_timestamps(cls, value: datetime, info: Any) -> datetime:
        return _require_tz_aware(value, info.field_name)

    @field_validator("deleted_at")
    @classmethod
    def _validate_deleted_at(cls, value: datetime | None) -> datetime | None:
        if value is not None:
            return _require_tz_aware(value, "deleted_at")
        return None

    @model_validator(mode="after")
    def _validate_deleted_status_consistency(self) -> "StoredDocumentRecord":
        if self.status == DocumentLifecycleStatus.DELETED and self.deleted_at is None:
            raise ValueError("deleted_at must be set when status is 'deleted'.")
        if self.deleted_at is not None and self.status != DocumentLifecycleStatus.DELETED:
            raise ValueError("status must be 'deleted' when deleted_at is set.")
        return self


class CollectionRecord(BaseModel):
    """Authoritative collection configuration and embedding epoch metadata."""

    id: UUID
    tenant_id: UUID
    name: str
    qdrant_collection: str
    embedding_provider: str
    embedding_model: str
    vector_dimension: int = Field(..., gt=0)
    active_generation: int = Field(default=1, ge=1)
    status: str = "active"
    metadata: dict[str, Any] = Field(default_factory=dict)
    # Embedding space serving ``active_generation``; None for legacy (unbound) collections.
    embedding_space_id: UUID | None = None
    # Database-maintained counter of serving switches (generation or space changes).
    serving_epoch: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("created_at", "updated_at")
    @classmethod
    def _validate_col_timestamps(cls, value: datetime, info: Any) -> datetime:
        return _require_tz_aware(value, info.field_name)


class DocumentVersionRecord(BaseModel):
    """Immutable version snapshot for a stored document generation."""

    id: UUID = Field(default_factory=uuid4)
    tenant_id: UUID
    collection_id: UUID
    document_id: UUID
    collection_generation: int = Field(default=1, ge=1)
    generation: int = Field(..., ge=1)
    content_hash: str
    indexing_fingerprint: str
    identity_version: int = Field(default=2, ge=1)
    chunk_count: int = Field(default=0, ge=0)
    status: DocumentVersionStatus = DocumentVersionStatus.STAGED
    source_size_bytes: int | None = Field(default=None, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    activated_at: datetime | None = None

    @field_validator("content_hash", "indexing_fingerprint")
    @classmethod
    def _validate_hashes(cls, value: str, info: Any) -> str:
        return _require_non_empty_str(value, info.field_name)

    @field_validator("created_at", "activated_at")
    @classmethod
    def _validate_version_timestamps(cls, value: datetime | None, info: Any) -> datetime | None:
        if value is not None:
            return _require_tz_aware(value, info.field_name)
        return None


class StoredChunkRecord(BaseModel):
    """Authoritative stored chunk record linked to a specific document version and generation."""

    id: UUID = Field(default_factory=uuid4)
    tenant_id: UUID
    collection_id: UUID
    document_id: UUID
    version_id: UUID
    collection_generation: int = Field(default=1, ge=1)
    generation: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    content: str
    content_hash: str
    token_count: int = Field(default=0, ge=0)
    metadata: ChunkMetadata = Field(default_factory=ChunkMetadata)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("content_hash")
    @classmethod
    def _validate_content_hash(cls, value: str) -> str:
        return _require_non_empty_str(value, "content_hash")

    @field_validator("created_at")
    @classmethod
    def _validate_created_at(cls, value: datetime) -> datetime:
        return _require_tz_aware(value, "created_at")


class IndexingJobRecord(BaseModel):
    """Persistent state of an indexing, pruning, deletion, or migration job."""

    id: UUID = Field(default_factory=uuid4)
    tenant_id: UUID
    collection_id: UUID
    job_type: IndexingJobType
    status: IndexingJobStatus = IndexingJobStatus.PENDING
    target_path: str | None = None
    idempotency_key: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)
    stats: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None
    attempts: int = Field(default=0, ge=0)
    max_attempts: int = Field(default=3, ge=1)
    next_attempt_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    locked_by: str | None = None
    locked_until: datetime | None = None
    correlation_id: UUID | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    started_at: datetime | None = None
    completed_at: datetime | None = None

    @field_validator("idempotency_key")
    @classmethod
    def _validate_idempotency_key(cls, value: str | None) -> str | None:
        if value is not None:
            return _require_non_empty_str(value, "idempotency_key")
        return None

    @field_validator("next_attempt_at", "locked_until", "created_at", "started_at", "completed_at")
    @classmethod
    def _validate_job_timestamps(cls, value: datetime | None, info: Any) -> datetime | None:
        if value is not None:
            return _require_tz_aware(value, info.field_name)
        return None


class EventEnvelope(BaseModel):
    """Immutable, versioned domain event envelope for outbox and stream delivery."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    schema_version: int = Field(default=1, ge=1)
    event_id: UUID = Field(default_factory=uuid4)
    event_type: str
    aggregate_type: str
    aggregate_id: UUID
    tenant_id: UUID
    collection_id: UUID
    collection_generation: int = Field(default=1, ge=1)
    generation: int = Field(default=0, ge=0)
    idempotency_key: str
    correlation_id: UUID | None = None
    causation_id: UUID | None = None
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    payload: FrozenEventPayload = Field(default_factory=lambda: MappingProxyType({}))

    @field_validator("event_type", "aggregate_type", "idempotency_key")
    @classmethod
    def _validate_required_identifiers(cls, value: str, info: Any) -> str:
        return _require_non_empty_str(value, info.field_name)

    @field_validator("occurred_at")
    @classmethod
    def _validate_occurred_at(cls, value: datetime) -> datetime:
        return _require_tz_aware(value, "occurred_at")

    @field_validator("payload", mode="before")
    @classmethod
    def _validate_and_freeze_payload(cls, value: Any) -> Mapping[str, Any]:
        if not isinstance(value, Mapping):
            raise ValueError("payload must be a mapping with string keys.")
        _validate_json_native_value(value, "payload")
        return MappingProxyType(
            {key: _freeze_json_value(copy.deepcopy(item)) for key, item in value.items()}
        )

    @property
    def partition_key(self) -> str:
        """Deterministic partition key preserving aggregate ordering within tenant/collection."""
        return f"{self.tenant_id}:{self.collection_id}:{self.aggregate_id}"


class OutboxEventRecord(BaseModel):
    """Transactional outbox record tracking delivery attempts and leasing metadata."""

    sequence_id: int | None = Field(default=None, ge=1)
    envelope: EventEnvelope
    status: OutboxEventStatus = OutboxEventStatus.PENDING
    attempts: int = Field(default=0, ge=0)
    max_attempts: int = Field(default=5, ge=1)
    next_attempt_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    locked_by: str | None = None
    locked_until: datetime | None = None
    last_error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    processed_at: datetime | None = None

    @field_validator("next_attempt_at", "locked_until", "created_at", "processed_at")
    @classmethod
    def _validate_outbox_timestamps(cls, value: datetime | None, info: Any) -> datetime | None:
        if value is not None:
            return _require_tz_aware(value, info.field_name)
        return None
