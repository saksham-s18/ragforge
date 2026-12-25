from enum import StrEnum


class DocumentStatus(StrEnum):
    """Lifecycle status of a document during ingestion and indexing."""

    PENDING = "pending"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


class MimeType(StrEnum):
    """Supported document MIME types."""

    PDF = "application/pdf"
    TXT = "text/plain"
    MARKDOWN = "text/markdown"
    DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    HTML = "text/html"


class SearchStrategy(StrEnum):
    """Retrieval search strategies."""

    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"


class IndexingStatus(StrEnum):
    """Status of an individual document in an indexing run."""

    INDEXED = "indexed"
    UPDATED = "updated"
    SKIPPED = "skipped"
    FAILED = "failed"
    PRUNED = "pruned"


class DocumentLifecycleStatus(StrEnum):
    """Authoritative persistence lifecycle status of a stored document."""

    ACTIVE = "active"
    UPDATING = "updating"
    DELETING = "deleting"
    DELETED = "deleted"


class DocumentVersionStatus(StrEnum):
    """Lifecycle status of an immutable document ingestion version."""

    STAGED = "staged"
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    FAILED = "failed"


class IndexingJobType(StrEnum):
    """Supported asynchronous indexing job types."""

    INDEX_PATH = "index_path"
    PRUNE = "prune"
    DELETE_DOC = "delete_doc"
    MIGRATE_COLLECTION = "migrate_collection"


class IndexingJobStatus(StrEnum):
    """Execution status of a tracked indexing job."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class OutboxEventStatus(StrEnum):
    """Delivery lifecycle status of a transactional outbox record."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    DEAD_LETTER = "dead_letter"


class AnswerStatus(StrEnum):
    """How far the documents answer a question."""

    ANSWERED = "answered"
    PARTIAL = "partial"
    # The documents contradict each other; the answer says how.
    CONFLICTING = "conflicting"
    INSUFFICIENT = "insufficient"


class ClaimStatus(StrEnum):
    """What the documents say about one sentence of an answer."""

    SUPPORTED = "supported"
    # Similar words but not the same statement, or no citation that a reader could check.
    WEAK = "weak"
    UNSUPPORTED = "unsupported"
    CONTRADICTORY = "contradictory"


class ApiScope(StrEnum):
    """Least-privilege permissions grantable to an API credential."""

    QUERY = "query"
    INGEST = "ingest"
    DELETE = "delete"
    JOBS_READ = "jobs:read"
    JOBS_REPLAY = "jobs:replay"
    USAGE_READ = "usage:read"


class ApiCredentialStatus(StrEnum):
    """Stored credential status (expiry is evaluated at use time, not stored)."""

    ACTIVE = "active"
    REVOKED = "revoked"


class ApiCredentialEventType(StrEnum):
    """Audit event kinds recorded for API credentials (never contain secrets)."""

    CREATED = "created"
    REVOKED = "revoked"
    ROTATED = "rotated"
    ROTATION_COMPLETED = "rotation_completed"
    AUTH_REJECTED_INVALID_SECRET = "auth_rejected_invalid_secret"
    AUTH_REJECTED_REVOKED = "auth_rejected_revoked"
    AUTH_REJECTED_EXPIRED = "auth_rejected_expired"
    AUTH_REJECTED_TENANT_INACTIVE = "auth_rejected_tenant_inactive"
    AUTH_REJECTED_SCOPE = "auth_rejected_scope"
    AUTH_REJECTED_TENANT_MISMATCH = "auth_rejected_tenant_mismatch"


class EmbeddingDistance(StrEnum):
    """Vector similarity metric of an embedding space (fixed for the space's index)."""

    COSINE = "cosine"
    DOT = "dot"
    EUCLID = "euclid"


class EmbeddingSpaceStatus(StrEnum):
    """Lifecycle of a registered embedding space."""

    ACTIVE = "active"
    RETIRED = "retired"


class EmbeddingMigrationStatus(StrEnum):
    """Durable lifecycle of a collection's migration between embedding spaces.

    ``running``: target generation is being built; the source serves queries.
    ``activated``: the target serves queries; the source is kept current for rollback.
    ``rolled_back``: the source serves again; the abandoned target awaits retirement.
    ``completed`` / ``aborted``: terminal; the non-serving generation was retired.
    """

    RUNNING = "running"
    ACTIVATED = "activated"
    ROLLED_BACK = "rolled_back"
    COMPLETED = "completed"
    ABORTED = "aborted"


class OutboxEventType(StrEnum):
    """Canonical outbox event types coordinating derived index synchronization."""

    UPSERT_VERSION_CHUNKS = "upsert_version_chunks"
    DELETE_DOCUMENT = "delete_document"
    DELETE_STALE_GENERATION = "delete_stale_generation"
    MIGRATE_COLLECTION = "migrate_collection"
