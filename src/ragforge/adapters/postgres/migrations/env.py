import asyncio
import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool, text
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from ragforge.adapters.postgres.engine import (
    normalize_postgres_url,
    postgres_connection_options,
)
from ragforge.adapters.postgres.models import Base
from ragforge.core.config import get_settings, unwrap_secret

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata

_MIGRATION_LOCK_KEY = 7_265_102_019  # arbitrary, only used by this file


def _resolve_database_url() -> str:
    """Resolve async PostgreSQL URL from Alembic config or RAGFORGE_DATABASE_URL."""
    configured = config.get_main_option("sqlalchemy.url")
    if configured:
        return normalize_postgres_url(configured)

    env_url = os.environ.get("RAGFORGE_DATABASE_URL")
    if env_url:
        return normalize_postgres_url(env_url)

    settings = get_settings()
    raw = unwrap_secret(settings.database_url)
    if raw:
        return normalize_postgres_url(raw)

    raise RuntimeError(
        "Database URL is not configured for Alembic. Set RAGFORGE_DATABASE_URL or sqlalchemy.url."
    )


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode without a live database connection."""
    url = _resolve_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    """Configure Alembic context for a live SQLAlchemy connection and run migrations."""
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=True,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Run online migrations using an AsyncEngine (or caller-supplied connection)."""
    supplied_connection = config.attributes.get("connection")
    if supplied_connection is not None:
        await supplied_connection.run_sync(do_run_migrations)
        return

    url, tls_args = postgres_connection_options(get_settings(), _resolve_database_url())
    connectable = create_async_engine(url, poolclass=pool.NullPool, connect_args=tls_args)
    try:
        async with connectable.connect() as connection:
            # Two deployments migrating at once would interleave; the second one waits here
            # and then finds nothing to do. Session-level: it survives the commits inside
            # the migrations and is released with the connection, also after a crash.
            # Polled, not pg_advisory_lock(): a blocked statement holds a snapshot, which
            # CREATE INDEX CONCURRENTLY in the running migration would wait for (deadlock).
            while not await connection.scalar(
                text("SELECT pg_try_advisory_lock(:key)"), {"key": _MIGRATION_LOCK_KEY}
            ):
                await connection.commit()
                await asyncio.sleep(0.5)
            await connection.commit()
            await connection.run_sync(do_run_migrations)
    finally:
        await connectable.dispose()


def run_migrations_online() -> None:
    """Entry point for online Alembic migration execution."""
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
