"""``ragforge embeddings`` operator commands: embedding spaces and space migrations.

Like ``api-keys``, these commands act with the operator's own PostgreSQL and Qdrant
credentials; there is no HTTP management surface. Commands that delete data or switch
what a live collection serves require ``--confirm`` repeating the exact identifier.
"""

import argparse
import asyncio
import getpass
import json
import logging
import sys
from collections.abc import Callable
from typing import Any
from uuid import UUID

from qdrant_client import AsyncQdrantClient

from ragforge.adapters.embedding_space_registry import QdrantEmbeddingSpaceRegistry
from ragforge.adapters.embeddings.factory import (
    EmbeddingProviderOptions,
    supported_embedding_providers,
)
from ragforge.adapters.embeddings.fastembed import KNOWN_MODEL_DIMENSIONS
from ragforge.adapters.postgres import (
    PostgresUnitOfWork,
    create_postgres_engine,
    create_session_factory,
)
from ragforge.adapters.vector_stores.qdrant import CONNECTION_LIMITS
from ragforge.core.config import Settings, get_settings, unwrap_secret
from ragforge.core.logging import setup_logging
from ragforge.domain.enums import EmbeddingDistance
from ragforge.domain.exceptions import (
    EmbeddingMigrationError,
    EmbeddingSpaceError,
    RAGForgeError,
)
from ragforge.domain.models import (
    EmbeddingMigrationRecord,
    EmbeddingSpaceRecord,
    EmbeddingSpaceSpec,
)
from ragforge.ports.embedding_spaces import BaseEmbeddingSpaceRegistry
from ragforge.services.distributed_ingestion import derive_collection_uuid, derive_tenant_uuid
from ragforge.services.embedding_migration import (
    BACKFILL_BATCH_SIZE,
    EmbeddingMigrationService,
)

logger = logging.getLogger("ragforge.cli.embeddings")

# Commands that delete vectors or change what a live collection serves.
CONFIRMED_COMMANDS = frozenset({"rollback", "retire", "retire-space"})


def register_parser(subparsers: Any) -> None:
    """Attach the ``embeddings`` command tree to the root CLI parser."""
    parser = subparsers.add_parser(
        "embeddings",
        help="Manage embedding spaces and zero-downtime embedding migrations.",
    )
    sub = parser.add_subparsers(dest="embeddings_command")

    def out(p: argparse.ArgumentParser) -> None:
        p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")

    def collection_args(p: argparse.ArgumentParser) -> None:
        tenant = p.add_mutually_exclusive_group(required=True)
        tenant.add_argument("--tenant-id", type=UUID, help="Tenant UUID.")
        tenant.add_argument("--tenant-slug", help="Tenant slug (deterministic tenant UUID).")
        col = p.add_mutually_exclusive_group(required=True)
        col.add_argument("--collection-id", type=UUID, help="Collection UUID.")
        col.add_argument("--collection", help="Collection name within the tenant.")

    def migration_arg(p: argparse.ArgumentParser) -> None:
        p.add_argument("migration_id", type=UUID, help="Embedding migration id.")

    def confirm_arg(p: argparse.ArgumentParser, what: str) -> None:
        p.add_argument(
            "--confirm",
            default=None,
            help=f"Required: repeat the {what} exactly to confirm this operation.",
        )

    spaces = sub.add_parser("spaces", help="List registered embedding spaces.")
    out(spaces)

    register = sub.add_parser(
        "register", help="Register an embedding space (creates and verifies its index)."
    )
    register.add_argument(
        "--provider", required=True, help=f"One of: {', '.join(supported_embedding_providers())}."
    )
    register.add_argument("--model", required=True, help="Provider model identifier.")
    register.add_argument("--revision", default="", help="Model revision label (optional).")
    register.add_argument(
        "--dimension", type=int, default=None, help="Vector dimension (verified)."
    )
    register.add_argument(
        "--distance",
        choices=[d.value for d in EmbeddingDistance],
        default=EmbeddingDistance.COSINE.value,
    )
    register.add_argument("--name", default=None, help="Unique space name.")
    register.add_argument(
        "--qdrant-collection",
        default=None,
        help="Index name (default derived from the fingerprint). Use the existing index "
        "name to register the space of pre-M1.5 collections before 'adopt'.",
    )
    out(register)

    retire_space = sub.add_parser(
        "retire-space", help="Retire an unused space and DELETE its index."
    )
    retire_space.add_argument("space", help="Space name or id.")
    confirm_arg(retire_space, "space name or id")
    out(retire_space)

    adopt = sub.add_parser(
        "adopt", help="Bind a pre-M1.5 collection to the space whose index holds its vectors."
    )
    collection_args(adopt)
    adopt.add_argument("--space", required=True, help="Space name or id.")
    out(adopt)

    start = sub.add_parser("start", help="Start migrating a collection to another space.")
    collection_args(start)
    start.add_argument("--target", required=True, help="Target space name or id.")
    start.add_argument("--actor", default=None, help="Operator name recorded on the migration.")
    start.add_argument(
        "--batch-size",
        type=int,
        default=BACKFILL_BATCH_SIZE,
        help="Documents per online-backfill transaction (default %(default)s).",
    )
    start.add_argument(
        "--no-backfill",
        action="store_true",
        help="Only initialize; run the backfill later with 'resume'.",
    )
    out(start)

    resume = sub.add_parser(
        "resume",
        help="Continue (or finish) a migration's online backfill from its durable cursor.",
    )
    migration_arg(resume)
    resume.add_argument(
        "--batch-size",
        type=int,
        default=BACKFILL_BATCH_SIZE,
        help="Documents per backfill transaction (default %(default)s).",
    )
    resume.add_argument(
        "--max-batches", type=int, default=None, help="Stop after this many batches."
    )
    out(resume)

    migrations = sub.add_parser("migrations", help="List embedding migrations.")
    migrations.add_argument("--tenant-id", type=UUID, default=None)
    migrations.add_argument("--collection-id", type=UUID, default=None)
    out(migrations)

    for name, help_text in (
        ("status", "Show migration state and indexing progress."),
        ("verify", "Verify the next-to-serve generation is completely indexed."),
        ("retry", "Replay failed events and re-enqueue unindexed documents."),
        ("activate", "Verify, then atomically switch serving to the target space."),
    ):
        p = sub.add_parser(name, help=help_text)
        migration_arg(p)
        out(p)

    rollback = sub.add_parser(
        "rollback", help="Cancel a running migration or switch serving back to the source."
    )
    migration_arg(rollback)
    confirm_arg(rollback, "migration id")
    out(rollback)

    retire = sub.add_parser(
        "retire", help="Finish a migration and DELETE the non-serving generation's vectors."
    )
    migration_arg(retire)
    confirm_arg(retire, "migration id")
    out(retire)


def require_confirmation(args: argparse.Namespace) -> None:
    """Refuse destructive commands unless ``--confirm`` repeats the exact identifier."""
    command = getattr(args, "embeddings_command", None)
    if command not in CONFIRMED_COMMANDS:
        return
    expected = str(args.space if command == "retire-space" else args.migration_id)
    if (getattr(args, "confirm", None) or "") != expected:
        raise ValueError(
            f"'{command}' changes or deletes live data; re-run with --confirm {expected}"
        )


def space_view(space: EmbeddingSpaceRecord) -> dict[str, Any]:
    return {
        "id": str(space.id),
        "name": space.name,
        "provider": space.spec.provider,
        "model": space.spec.model,
        "model_revision": space.spec.model_revision,
        "dimension": space.dimension,
        "distance": space.spec.distance.value,
        "fingerprint": space.fingerprint,
        "qdrant_collection": space.qdrant_collection,
        "status": space.status.value,
        "created_at": space.created_at.isoformat(),
        "retired_at": space.retired_at.isoformat() if space.retired_at else None,
    }


def migration_view(migration: EmbeddingMigrationRecord) -> dict[str, Any]:
    def _ts(value: Any) -> str | None:
        return value.isoformat() if value is not None else None

    return {
        "id": str(migration.id),
        "tenant_id": str(migration.tenant_id),
        "collection_id": str(migration.collection_id),
        "status": migration.status.value,
        "source_space_id": str(migration.source_space_id),
        "target_space_id": str(migration.target_space_id),
        "source_generation": migration.source_generation,
        "target_generation": migration.target_generation,
        "serving_generation": migration.serving_generation,
        "requested_by": migration.requested_by,
        "last_error": migration.last_error,
        "created_at": _ts(migration.created_at),
        "activated_at": _ts(migration.activated_at),
        "rolled_back_at": _ts(migration.rolled_back_at),
        "finished_at": _ts(migration.finished_at),
        "cleanup_completed_at": _ts(migration.cleanup_completed_at),
        "backfill_complete": migration.backfill_complete,
        "backfill_staged": migration.backfill_staged,
        "backfill_completed_at": _ts(migration.backfill_completed_at),
    }


def _emit(payload: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, default=str))
        return
    rows = payload if isinstance(payload, list) else [payload]
    if not rows:
        print("Nothing to show.")
    for row in rows:
        for key, value in row.items():
            print(f" {key:<24} {value}")
        print()


def _tenant_and_collection(args: argparse.Namespace) -> tuple[UUID, UUID]:
    tenant_id = args.tenant_id or derive_tenant_uuid(args.tenant_slug)
    collection_id = args.collection_id or derive_collection_uuid(tenant_id, args.collection)
    return tenant_id, collection_id


def _spec_from_args(args: argparse.Namespace) -> EmbeddingSpaceSpec:
    dimension = args.dimension
    if dimension is None and args.provider.strip().lower() == "fastembed":
        dimension = KNOWN_MODEL_DIMENSIONS.get(args.model)
    if dimension is None:
        raise ValueError("--dimension is required for this provider/model.")
    return EmbeddingSpaceSpec(
        provider=args.provider,
        model=args.model,
        model_revision=args.revision,
        dimension=dimension,
        distance=EmbeddingDistance(args.distance),
    )


async def execute_embeddings_command(
    args: argparse.Namespace,
    settings: Settings,
    *,
    uow_factory: Callable[[], PostgresUnitOfWork] | None = None,
    registry: BaseEmbeddingSpaceRegistry | None = None,
) -> int:
    """Run one ``embeddings`` command (injectable PostgreSQL/registry for tests)."""
    command = getattr(args, "embeddings_command", None)
    if command is None:
        raise ValueError("Missing embeddings subcommand.")
    require_confirmation(args)  # before touching any database or index

    engine = None
    owned_registry: BaseEmbeddingSpaceRegistry | None = None
    if uow_factory is None:
        if settings.database_url is None:
            raise ValueError("RAGFORGE_DATABASE_URL must be configured.")
        engine = create_postgres_engine(settings)
        session_factory = create_session_factory(engine)

        def uow_factory() -> PostgresUnitOfWork:
            return PostgresUnitOfWork(session_factory)

    if registry is None:
        owned_registry = registry = QdrantEmbeddingSpaceRegistry(
            AsyncQdrantClient(
                url=settings.qdrant_url,
                api_key=unwrap_secret(settings.qdrant_api_key),
                check_compatibility=False,
                limits=CONNECTION_LIMITS,
                timeout=settings.qdrant_timeout_seconds,
            ),
            provider_options=EmbeddingProviderOptions(
                cache_dir=settings.embedding_cache_dir,
                threads=settings.embedding_threads,
            ),
            owns_client=True,
        )
    service = EmbeddingMigrationService(uow_factory, registry)
    as_json = bool(getattr(args, "json", False))
    try:
        if command == "spaces":
            _emit([space_view(s) for s in await service.list_spaces()], as_json)
        elif command == "register":
            space = await service.register_space(
                _spec_from_args(args), name=args.name, qdrant_collection=args.qdrant_collection
            )
            _emit(space_view(space), as_json)
        elif command == "retire-space":
            _emit(space_view(await service.retire_space(args.space)), as_json)
        elif command == "adopt":
            tenant_id, collection_id = _tenant_and_collection(args)
            verification = await service.adopt_collection(
                tenant_id=tenant_id, collection_id=collection_id, space_ref=args.space
            )
            _emit(verification.summary(), as_json)
        elif command == "start":
            tenant_id, collection_id = _tenant_and_collection(args)
            migration = await service.start(
                tenant_id=tenant_id,
                collection_id=collection_id,
                target_space_ref=args.target,
                requested_by=args.actor or f"cli:{getpass.getuser()}",
                backfill=not getattr(args, "no_backfill", False),
                backfill_batch_size=getattr(args, "batch_size", BACKFILL_BATCH_SIZE),
            )
            _emit(migration_view(migration), as_json)
        elif command == "resume":
            _emit(
                await service.backfill(
                    args.migration_id,
                    batch_size=args.batch_size,
                    max_batches=args.max_batches,
                ),
                as_json,
            )
        elif command == "migrations":
            items = await service.list_migrations(
                tenant_id=args.tenant_id, collection_id=args.collection_id
            )
            _emit([migration_view(m) for m in items], as_json)
        elif command == "status":
            _emit(await service.progress(args.migration_id), as_json)
        elif command == "verify":
            verification = await service.verify(args.migration_id)
            _emit(verification.summary(), as_json)
            return 0 if verification.complete else 2
        elif command == "retry":
            _emit(await service.retry(args.migration_id), as_json)
        elif command == "activate":
            _emit(migration_view(await service.activate(args.migration_id)), as_json)
        elif command == "rollback":
            _emit(migration_view(await service.rollback(args.migration_id)), as_json)
        elif command == "retire":
            _emit(migration_view(await service.retire(args.migration_id)), as_json)
        else:
            raise ValueError(f"Unknown embeddings subcommand '{command}'.")
        return 0
    finally:
        if owned_registry is not None:
            await owned_registry.close()
        if engine is not None:
            await engine.dispose()


def run_embeddings_command(args: argparse.Namespace) -> int:
    """Synchronous CLI entry for ``ragforge embeddings``."""
    settings = get_settings()
    setup_logging(settings)
    try:
        return asyncio.run(execute_embeddings_command(args, settings))
    except (ValueError, EmbeddingSpaceError, EmbeddingMigrationError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except RAGForgeError as exc:
        logger.error("embeddings command failed: %s: %s", type(exc).__name__, exc)
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


__all__ = [
    "CONFIRMED_COMMANDS",
    "execute_embeddings_command",
    "migration_view",
    "register_parser",
    "require_confirmation",
    "run_embeddings_command",
    "space_view",
]
