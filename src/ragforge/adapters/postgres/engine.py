import ssl
from typing import Any

from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from ragforge.core.config import Settings, unwrap_secret
from ragforge.domain.exceptions import ConfigurationError


def normalize_postgres_url(raw_url: str) -> str:
    """Validate and normalize a PostgreSQL connection string for asyncpg execution.

    Rejects blank URLs, non-PostgreSQL backends, and SQLite URLs without exposing credentials.
    """
    stripped = raw_url.strip()
    if not stripped:
        raise ConfigurationError("RAGFORGE_DATABASE_URL must not be empty or whitespace.")

    try:
        parsed = make_url(stripped)
    except Exception as exc:
        raise ConfigurationError("RAGFORGE_DATABASE_URL is not a valid database URL.") from exc

    driver = parsed.drivername.lower()
    if driver.startswith("sqlite"):
        raise ConfigurationError(
            "SQLite is not supported for RAGForge persistence; use PostgreSQL (postgresql+asyncpg://...)."
        )
    if driver in {"postgres", "postgresql", "postgresql+psycopg2", "postgresql+psycopg"}:
        parsed = parsed.set(drivername="postgresql+asyncpg")
    elif driver != "postgresql+asyncpg":
        raise ConfigurationError(
            f"Unsupported database driver '{parsed.drivername}'. Expected 'postgresql+asyncpg'."
        )

    return parsed.render_as_string(hide_password=False)


def split_ssl_mode(async_url: str) -> tuple[str, str | None]:
    """Remove a libpq-style ``sslmode``/``ssl`` query parameter and return it separately.

    Managed providers hand out URLs ending in ``?sslmode=require``, which asyncpg rejects.
    """
    parsed = make_url(async_url)
    mode = parsed.query.get("sslmode") or parsed.query.get("ssl")
    stripped = parsed.difference_update_query(["sslmode", "ssl"])
    return (
        stripped.render_as_string(hide_password=False),
        mode if isinstance(mode, str) else None,
    )


def postgres_ssl(mode: str | None, root_cert: str | None) -> ssl.SSLContext | bool | None:
    """asyncpg ``ssl`` argument for a libpq ssl mode (None: driver default)."""
    if mode in (None, "", "prefer", "allow"):
        return None
    if mode == "disable":
        return False
    if mode not in ("require", "verify-ca", "verify-full"):
        raise ConfigurationError("Unsupported PostgreSQL sslmode.")
    try:
        context = ssl.create_default_context(cafile=root_cert or None)
    except OSError as exc:
        raise ConfigurationError("RAGFORGE_DATABASE_SSL_ROOT_CERT could not be loaded.") from exc
    context.check_hostname = mode == "verify-full"
    if mode == "require":
        context.verify_mode = ssl.CERT_NONE  # encryption only, as in libpq
    return context


def postgres_connection_options(
    settings: Settings | None, raw_url: str
) -> tuple[str, dict[str, Any]]:
    """asyncpg URL and TLS connect arguments; the settings win over URL parameters."""
    url, url_mode = split_ssl_mode(normalize_postgres_url(raw_url))
    mode = settings.database_ssl_mode if settings is not None else None
    root_cert = settings.database_ssl_root_cert if settings is not None else None
    tls = postgres_ssl(mode or url_mode, root_cert)
    return url, {} if tls is None else {"ssl": tls}


def create_postgres_engine(
    settings: Settings | None = None,
    *,
    database_url: str | None = None,
    pool_size: int | None = None,
    max_overflow: int | None = None,
    pool_timeout: float | None = None,
    pool_recycle: int | None = None,
    command_timeout: float | None = None,
    echo: bool | None = None,
) -> AsyncEngine:
    """Build a configured SQLAlchemy AsyncEngine without opening connections at import time."""
    raw_url = (
        database_url
        if database_url is not None
        else (unwrap_secret(settings.database_url) if settings is not None else None)
    )
    if raw_url is None:
        raise ConfigurationError(
            "RAGFORGE_DATABASE_URL is required to initialize the PostgreSQL engine."
        )

    async_url, tls_args = postgres_connection_options(settings, raw_url)

    effective_pool_size = (
        pool_size
        if pool_size is not None
        else (settings.database_pool_size if settings is not None else 10)
    )
    effective_max_overflow = (
        max_overflow
        if max_overflow is not None
        else (settings.database_max_overflow if settings is not None else 20)
    )
    effective_pool_timeout = (
        pool_timeout
        if pool_timeout is not None
        else (settings.database_pool_timeout if settings is not None else 30.0)
    )
    effective_pool_recycle = (
        pool_recycle
        if pool_recycle is not None
        else (settings.database_pool_recycle if settings is not None else 1800)
    )
    effective_command_timeout = (
        command_timeout
        if command_timeout is not None
        else (settings.database_command_timeout if settings is not None else 30.0)
    )
    effective_echo = (
        echo if echo is not None else (settings.database_echo if settings is not None else False)
    )
    app_name = settings.app_name if settings is not None else "ragforge"

    return create_async_engine(
        async_url,
        echo=effective_echo,
        pool_size=effective_pool_size,
        max_overflow=effective_max_overflow,
        pool_timeout=effective_pool_timeout,
        pool_recycle=effective_pool_recycle,
        pool_pre_ping=True,
        connect_args={
            "command_timeout": effective_command_timeout,
            "server_settings": {"application_name": app_name},
            **tls_args,
        },
    )
