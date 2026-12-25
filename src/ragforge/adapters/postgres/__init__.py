"""PostgreSQL 16 storage adapter package (SQLAlchemy 2.x asyncpg + Alembic)."""

from ragforge.adapters.postgres.catalog import PostgresDocumentCatalog
from ragforge.adapters.postgres.credentials import PostgresApiCredentialRepository
from ragforge.adapters.postgres.engine import create_postgres_engine, normalize_postgres_url
from ragforge.adapters.postgres.exceptions import (
    PostgresConcurrencyError,
    PostgresConnectionError,
    PostgresIntegrityError,
    PostgresPersistenceError,
    translate_postgres_error,
)
from ragforge.adapters.postgres.operations import PostgresOperations, TenantUsage
from ragforge.adapters.postgres.repositories import (
    PostgresChunkRepository,
    PostgresDocumentRepository,
    PostgresDocumentVersionRepository,
    PostgresIndexingJobRepository,
    PostgresOutboxRepository,
    acquire_collection_provisioning_lock,
    acquire_document_lock,
    begin_collection_migration,
    claim_job_by_id,
    complete_collection_migration,
    ensure_tenant,
    ensure_tenant_and_collection,
    get_collection,
    get_latest_version_for_collection_generation,
    get_next_document_generation,
    get_version_statuses,
    list_collection_active_chunks,
    refresh_after_lock,
)
from ragforge.adapters.postgres.retrieval import PostgresTenantChunkAuthority
from ragforge.adapters.postgres.session import check_postgres_health, create_session_factory
from ragforge.adapters.postgres.unit_of_work import PostgresUnitOfWork
from ragforge.adapters.postgres.usage import PostgresUsageStore

__all__ = [
    "PostgresApiCredentialRepository",
    "PostgresChunkRepository",
    "PostgresConcurrencyError",
    "PostgresConnectionError",
    "PostgresDocumentCatalog",
    "PostgresDocumentRepository",
    "PostgresDocumentVersionRepository",
    "PostgresIndexingJobRepository",
    "PostgresIntegrityError",
    "PostgresOperations",
    "PostgresOutboxRepository",
    "PostgresPersistenceError",
    "PostgresTenantChunkAuthority",
    "PostgresUnitOfWork",
    "PostgresUsageStore",
    "TenantUsage",
    "acquire_collection_provisioning_lock",
    "acquire_document_lock",
    "begin_collection_migration",
    "check_postgres_health",
    "claim_job_by_id",
    "complete_collection_migration",
    "create_postgres_engine",
    "create_session_factory",
    "ensure_tenant",
    "ensure_tenant_and_collection",
    "get_collection",
    "get_latest_version_for_collection_generation",
    "get_next_document_generation",
    "get_version_statuses",
    "list_collection_active_chunks",
    "normalize_postgres_url",
    "refresh_after_lock",
    "translate_postgres_error",
]
