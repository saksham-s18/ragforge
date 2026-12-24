from typing import Any

from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeoutError

from ragforge.domain.exceptions import PersistenceError


class PostgresPersistenceError(PersistenceError):
    """Base exception for PostgreSQL storage adapter errors."""


class PostgresConnectionError(PostgresPersistenceError):
    """Raised when connecting to or communicating with PostgreSQL fails or times out."""


class PostgresIntegrityError(PostgresPersistenceError):
    """Raised when a PostgreSQL unique, foreign-key, or check constraint is violated."""


class PostgresConcurrencyError(PostgresPersistenceError):
    """Raised on PostgreSQL deadlock, lock timeout, or serialization conflict."""


_INTEGRITY_SQLSTATES = frozenset({"23000", "23502", "23503", "23505", "23514"})
_CONCURRENCY_SQLSTATES = frozenset({"40001", "40P01", "55P03"})
_CONNECTION_SQLSTATES = frozenset({"08000", "08001", "08003", "08004", "08006", "57P01"})


def _extract_sqlstate(exc: BaseException) -> str | None:
    """Extract SQLSTATE from SQLAlchemy DBAPI wrappers or underlying asyncpg errors."""
    candidates: list[Any] = [exc, getattr(exc, "orig", None), getattr(exc, "__cause__", None)]
    for candidate in candidates:
        if candidate is None:
            continue
        state = getattr(candidate, "sqlstate", None) or getattr(candidate, "pgcode", None)
        if isinstance(state, str) and state:
            return state
    return None


def translate_postgres_error(exc: Exception, *, operation: str) -> PersistenceError:
    """Map SQLAlchemy/asyncpg errors to sanitized domain-safe PersistenceError types."""
    if isinstance(exc, PersistenceError):
        return exc

    sqlstate = _extract_sqlstate(exc)
    if sqlstate in _CONCURRENCY_SQLSTATES:
        return PostgresConcurrencyError(
            f"PostgreSQL concurrency conflict during {operation} (sqlstate={sqlstate})."
        )
    if sqlstate in _INTEGRITY_SQLSTATES or isinstance(exc, IntegrityError):
        detail = f" (sqlstate={sqlstate})" if sqlstate else ""
        return PostgresIntegrityError(
            f"PostgreSQL integrity constraint violated during {operation}{detail}."
        )
    if sqlstate in _CONNECTION_SQLSTATES or isinstance(
        exc, (OperationalError, SQLAlchemyTimeoutError, ConnectionError, OSError, TimeoutError)
    ):
        detail = f" (sqlstate={sqlstate})" if sqlstate else ""
        return PostgresConnectionError(
            f"PostgreSQL connection or timeout error during {operation}{detail}."
        )
    if isinstance(exc, SQLAlchemyError):
        return PostgresPersistenceError(
            f"PostgreSQL operation failed during {operation} ({type(exc).__name__})."
        )
    return PostgresPersistenceError(
        f"Unexpected persistence error during {operation} ({type(exc).__name__})."
    )
