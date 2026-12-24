from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from ragforge.adapters.postgres.exceptions import translate_postgres_error


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an async session factory bound to the provided PostgreSQL engine."""
    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


async def check_postgres_health(engine: AsyncEngine) -> bool:
    """Verify PostgreSQL connectivity by executing a lightweight SELECT 1 probe."""
    try:
        async with engine.connect() as conn:
            result = await conn.execute(text("SELECT 1"))
            return result.scalar_one() == 1
    except Exception as exc:
        raise translate_postgres_error(exc, operation="health_check") from exc
