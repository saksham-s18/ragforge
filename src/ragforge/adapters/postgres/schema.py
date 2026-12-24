"""Schema version gate: application code never serves from a schema older than it needs."""

from functools import lru_cache
from pathlib import Path

from alembic.script import ScriptDirectory
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from ragforge.adapters.postgres.exceptions import _extract_sqlstate, translate_postgres_error
from ragforge.domain.exceptions import ConfigurationError

_UNDEFINED_TABLE = "42P01"


class SchemaBehindError(ConfigurationError):
    """The database has not been migrated to the revision this release needs."""


@lru_cache
def _revisions_behind_head() -> tuple[str, frozenset[str]]:
    """The packaged head, and every packaged revision older than it."""
    scripts = ScriptDirectory(str(Path(__file__).parent / "migrations"))
    head = scripts.get_current_head()
    if head is None:
        raise ConfigurationError("The packaged migrations have no head revision.")
    known = frozenset(script.revision for script in scripts.walk_revisions())
    return head, known - {head}


async def require_current_schema(session: AsyncSession) -> None:
    """Raise ``SchemaBehindError`` unless the schema is at this release's head or newer.

    A revision this release does not know is accepted: migrations run before the new
    application version is rolled out, so the previous version meets it on every deploy
    and after an application rollback.
    """
    try:
        revision = (
            await session.execute(text("SELECT version_num FROM alembic_version"))
        ).scalar_one_or_none()
    except Exception as exc:
        if _extract_sqlstate(exc) != _UNDEFINED_TABLE:
            raise translate_postgres_error(exc, operation="schema.version") from exc
        revision = None
    head, older = _revisions_behind_head()
    if revision is None or revision in older:
        raise SchemaBehindError(
            f"Database schema is at {revision or 'no revision'}, this release needs {head}: "
            "run 'alembic upgrade head' first."
        )


__all__ = ["SchemaBehindError", "require_current_schema"]
