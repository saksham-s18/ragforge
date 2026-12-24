from types import TracebackType

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ragforge.adapters.postgres.credentials import PostgresApiCredentialRepository
from ragforge.adapters.postgres.embedding_spaces import (
    PostgresEmbeddingMigrationRepository,
    PostgresEmbeddingSpaceRepository,
)
from ragforge.adapters.postgres.exceptions import translate_postgres_error
from ragforge.adapters.postgres.repositories import (
    PostgresChunkRepository,
    PostgresDocumentRepository,
    PostgresDocumentVersionRepository,
    PostgresIndexingJobRepository,
    PostgresOutboxRepository,
)
from ragforge.ports.credentials import BaseApiCredentialRepository
from ragforge.ports.embedding_spaces import (
    BaseEmbeddingMigrationRepository,
    BaseEmbeddingSpaceRepository,
)
from ragforge.ports.persistence import (
    BaseChunkRepository,
    BaseDocumentRepository,
    BaseDocumentVersionRepository,
    BaseIndexingJobRepository,
    BaseOutboxRepository,
    BaseUnitOfWork,
)


class PostgresUnitOfWork(BaseUnitOfWork):
    """SQLAlchemy AsyncSession-backed Unit of Work sharing one transaction across repositories."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory
        self._session: AsyncSession | None = None
        self._committed = False
        self._documents: PostgresDocumentRepository | None = None
        self._versions: PostgresDocumentVersionRepository | None = None
        self._chunks: PostgresChunkRepository | None = None
        self._jobs: PostgresIndexingJobRepository | None = None
        self._outbox: PostgresOutboxRepository | None = None
        self._credentials: PostgresApiCredentialRepository | None = None
        self._embedding_spaces: PostgresEmbeddingSpaceRepository | None = None
        self._embedding_migrations: PostgresEmbeddingMigrationRepository | None = None

    @property
    def session(self) -> AsyncSession:
        """Expose active session strictly within adapter infrastructure helpers."""
        if self._session is None:
            raise RuntimeError("PostgresUnitOfWork is not entered; use 'async with uow:'.")
        return self._session

    @property
    def documents(self) -> BaseDocumentRepository:
        if self._documents is None:
            raise RuntimeError("PostgresUnitOfWork is not entered; use 'async with uow:'.")
        return self._documents

    @property
    def versions(self) -> BaseDocumentVersionRepository:
        if self._versions is None:
            raise RuntimeError("PostgresUnitOfWork is not entered; use 'async with uow:'.")
        return self._versions

    @property
    def chunks(self) -> BaseChunkRepository:
        if self._chunks is None:
            raise RuntimeError("PostgresUnitOfWork is not entered; use 'async with uow:'.")
        return self._chunks

    @property
    def jobs(self) -> BaseIndexingJobRepository:
        if self._jobs is None:
            raise RuntimeError("PostgresUnitOfWork is not entered; use 'async with uow:'.")
        return self._jobs

    @property
    def outbox(self) -> BaseOutboxRepository:
        if self._outbox is None:
            raise RuntimeError("PostgresUnitOfWork is not entered; use 'async with uow:'.")
        return self._outbox

    @property
    def credentials(self) -> BaseApiCredentialRepository:
        if self._credentials is None:
            raise RuntimeError("PostgresUnitOfWork is not entered; use 'async with uow:'.")
        return self._credentials

    @property
    def embedding_spaces(self) -> BaseEmbeddingSpaceRepository:
        if self._embedding_spaces is None:
            raise RuntimeError("PostgresUnitOfWork is not entered; use 'async with uow:'.")
        return self._embedding_spaces

    @property
    def embedding_migrations(self) -> BaseEmbeddingMigrationRepository:
        if self._embedding_migrations is None:
            raise RuntimeError("PostgresUnitOfWork is not entered; use 'async with uow:'.")
        return self._embedding_migrations

    async def __aenter__(self) -> "PostgresUnitOfWork":
        if self._session is not None:
            raise RuntimeError("PostgresUnitOfWork does not support re-entrant context entry.")
        try:
            session = self._session_factory()
            self._session = session
            self._committed = False
            self._documents = PostgresDocumentRepository(session)
            self._versions = PostgresDocumentVersionRepository(session)
            self._chunks = PostgresChunkRepository(session)
            self._jobs = PostgresIndexingJobRepository(session)
            self._outbox = PostgresOutboxRepository(session)
            self._credentials = PostgresApiCredentialRepository(session)
            self._embedding_spaces = PostgresEmbeddingSpaceRepository(session)
            self._embedding_migrations = PostgresEmbeddingMigrationRepository(session)
            return self
        except Exception as exc:
            raise translate_postgres_error(exc, operation="uow.enter") from exc

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._session is None:
            return
        try:
            if exc_type is not None or not self._committed:
                await self.rollback()
        finally:
            session = self._session
            self._session = None
            self._documents = None
            self._versions = None
            self._chunks = None
            self._jobs = None
            self._outbox = None
            self._credentials = None
            self._embedding_spaces = None
            self._embedding_migrations = None
            await session.close()

    async def commit(self) -> None:
        session = self.session
        try:
            await session.commit()
            self._committed = True
        except Exception as exc:
            try:
                await session.rollback()
            finally:
                raise translate_postgres_error(exc, operation="uow.commit") from exc

    async def rollback(self) -> None:
        session = self.session
        try:
            await session.rollback()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="uow.rollback") from exc
