"""``ragforge api-keys`` administrative commands.

Administrator authentication model: these commands talk to PostgreSQL directly with the
operator's ``RAGFORGE_DATABASE_URL`` credentials. Database access *is* the administrative
privilege; there is deliberately no HTTP management endpoint.

Plaintext keys are printed exactly once (by ``create`` and ``rotate``) to stdout and
are never logged; every other command shows only the non-secret key id.
"""

import argparse
import asyncio
import getpass
import json
import logging
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from ragforge.adapters.postgres import (
    PostgresUnitOfWork,
    create_postgres_engine,
    create_session_factory,
    ensure_tenant,
)
from ragforge.core.config import Settings, get_settings
from ragforge.core.logging import setup_logging
from ragforge.domain.enums import ApiScope
from ragforge.domain.exceptions import ApiCredentialError, RAGForgeError
from ragforge.domain.models import ApiCredentialRecord, IssuedApiKey
from ragforge.services.api_credentials import ApiCredentialService
from ragforge.services.distributed_ingestion import derive_tenant_uuid

logger = logging.getLogger("ragforge.cli.api_keys")

_SCOPE_CHOICES = [s.value for s in ApiScope]


def register_parser(subparsers: Any) -> None:
    """Attach the ``api-keys`` command tree to the root CLI parser."""
    parser = subparsers.add_parser(
        "api-keys",
        help="Manage tenant API credentials (create, list, rotate, revoke).",
    )
    sub = parser.add_subparsers(dest="api_keys_command")

    def tenant_args(p: argparse.ArgumentParser) -> None:
        group = p.add_mutually_exclusive_group(required=True)
        group.add_argument("--tenant-id", type=UUID, help="Owning tenant UUID.")
        group.add_argument("--tenant-slug", help="Tenant slug (deterministic tenant UUID).")
        p.add_argument("--actor", default=None, help="Operator name for the audit trail.")
        p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")

    create = sub.add_parser("create", help="Issue a new key (secret shown once).")
    tenant_args(create)
    create.add_argument("--name", required=True, help="Human label, e.g. 'billing-service'.")
    create.add_argument(
        "--scope",
        dest="scopes",
        action="append",
        required=True,
        choices=_SCOPE_CHOICES,
        help="Grant one scope; repeat for more (least privilege: no default).",
    )
    expiry = create.add_mutually_exclusive_group()
    expiry.add_argument("--expires-in-days", type=int, default=None)
    expiry.add_argument("--expires-at", default=None, help="ISO-8601 timestamp with offset.")
    create.add_argument(
        "--create-tenant",
        action="store_true",
        help="Provision the tenant (by --tenant-slug) if it does not exist yet.",
    )

    list_p = sub.add_parser("list", help="List credentials (never shows secrets).")
    tenant_args(list_p)
    list_p.add_argument("--include-revoked", action="store_true")

    revoke = sub.add_parser("revoke", help="Revoke a key immediately.")
    tenant_args(revoke)
    revoke.add_argument("--key-id", required=True)
    revoke.add_argument("--reason", default=None)

    rotate = sub.add_parser("rotate", help="Issue a successor key; old key overlaps.")
    tenant_args(rotate)
    rotate.add_argument("--key-id", required=True, help="Key id of the key to replace.")
    rotate.add_argument(
        "--overlap-hours",
        type=float,
        default=24.0,
        help="Hours the old key keeps working (0 = revoke immediately; max 720).",
    )
    rotate.add_argument("--expires-in-days", type=int, default=None)

    complete = sub.add_parser(
        "complete-rotation", help="Revoke the predecessor of a rotated (new) key now."
    )
    tenant_args(complete)
    complete.add_argument("--key-id", required=True, help="Key id of the NEW key.")


def _tenant_id(args: argparse.Namespace) -> UUID:
    return args.tenant_id if args.tenant_id is not None else derive_tenant_uuid(args.tenant_slug)


def _actor(args: argparse.Namespace) -> str:
    if args.actor:
        return str(args.actor)
    try:
        return f"cli:{getpass.getuser()}"
    except Exception:
        return "cli:unknown"


def _expiry(args: argparse.Namespace) -> datetime | None:
    days = getattr(args, "expires_in_days", None)
    if days is not None:
        if days <= 0:
            raise ValueError("--expires-in-days must be positive.")
        return datetime.now(UTC) + timedelta(days=days)
    raw = getattr(args, "expires_at", None)
    if raw:
        parsed = datetime.fromisoformat(raw)
        if parsed.tzinfo is None:
            raise ValueError("--expires-at must include a UTC offset.")
        return parsed
    return None


def credential_view(record: ApiCredentialRecord, now: datetime) -> dict[str, Any]:
    """Public, secret-free representation of a credential."""
    return {
        "key_id": record.key_id,
        "tenant_id": str(record.tenant_id),
        "name": record.name,
        "scopes": sorted(s.value for s in record.scopes),
        "status": record.effective_status(now),
        "created_at": record.created_at.isoformat(),
        "created_by": record.created_by,
        "expires_at": record.expires_at.isoformat() if record.expires_at else None,
        "revoked_at": record.revoked_at.isoformat() if record.revoked_at else None,
        "last_used_at": record.last_used_at.isoformat() if record.last_used_at else None,
        "rotated_from_id": str(record.rotated_from_id) if record.rotated_from_id else None,
    }


def _print_issued(issued: IssuedApiKey, as_json: bool) -> None:
    view = credential_view(issued.credential, datetime.now(UTC))
    secret = issued.api_key.get_secret_value()
    if as_json:
        print(json.dumps({**view, "api_key": secret}, indent=2))
    else:
        for key, value in view.items():
            print(f" {key:<16} {value}")
        print(f"\n API key: {secret}")
    print(
        "\n[WARNING] Store this API key now; it is shown once and cannot be recovered.",
        file=sys.stderr,
    )


def _print_records(records: list[ApiCredentialRecord], as_json: bool) -> None:
    now = datetime.now(UTC)
    views = [credential_view(r, now) for r in records]
    if as_json:
        print(json.dumps(views, indent=2))
        return
    if not views:
        print("No credentials.")
    for view in views:
        print(
            f" {view['key_id']}  {view['status']:<8} {','.join(view['scopes']):<36} "
            f"expires={view['expires_at'] or '-'}  last_used={view['last_used_at'] or '-'}  "
            f"name={view['name']}"
        )


async def execute_api_keys_command(
    args: argparse.Namespace,
    settings: Settings,
    *,
    uow_factory: Callable[[], PostgresUnitOfWork] | None = None,
) -> int:
    """Run one ``api-keys`` subcommand. ``uow_factory`` is injectable for tests."""
    engine = None
    if uow_factory is None:
        if settings.database_url is None:
            raise ValueError("RAGFORGE_DATABASE_URL must be set to manage API credentials.")
        engine = create_postgres_engine(settings)
        session_factory = create_session_factory(engine)

        def _factory() -> PostgresUnitOfWork:
            return PostgresUnitOfWork(session_factory)

        uow_factory = _factory
    service = ApiCredentialService(uow_factory)
    tenant_id = _tenant_id(args)
    actor = _actor(args)
    try:
        command = args.api_keys_command
        if command == "create":
            if args.create_tenant:
                if not args.tenant_slug:
                    raise ValueError("--create-tenant requires --tenant-slug.")
                async with uow_factory() as uow:
                    await ensure_tenant(
                        uow.session,
                        tenant_id=tenant_id,
                        slug=args.tenant_slug.strip().lower(),
                        name=args.tenant_slug.strip(),
                    )
                    await uow.commit()
            issued = await service.create(
                tenant_id=tenant_id,
                name=args.name,
                scopes=args.scopes,
                actor=actor,
                expires_at=_expiry(args),
            )
            _print_issued(issued, args.json)
        elif command == "list":
            _print_records(
                await service.list(tenant_id, include_revoked=args.include_revoked), args.json
            )
        elif command == "revoke":
            record = await service.revoke(
                tenant_id=tenant_id, key_id=args.key_id, actor=actor, reason=args.reason
            )
            _print_records([record], args.json)
        elif command == "rotate":
            if not 0 <= args.overlap_hours <= 720:
                raise ValueError("--overlap-hours must be between 0 and 720.")
            issued = await service.rotate(
                tenant_id=tenant_id,
                key_id=args.key_id,
                actor=actor,
                overlap=timedelta(hours=args.overlap_hours),
                expires_at=_expiry(args),
            )
            _print_issued(issued, args.json)
        elif command == "complete-rotation":
            record = await service.complete_rotation(
                tenant_id=tenant_id, key_id=args.key_id, actor=actor
            )
            _print_records([record], args.json)
        else:
            raise ValueError("Missing api-keys subcommand.")
        return 0
    finally:
        if engine is not None:
            await engine.dispose()


def run_api_keys_command(args: argparse.Namespace) -> int:
    """Synchronous CLI entry for ``ragforge api-keys``."""
    settings = get_settings()
    setup_logging(settings)
    try:
        return asyncio.run(execute_api_keys_command(args, settings))
    except (ValueError, ApiCredentialError) as exc:
        # Domain/validation messages never contain key material.
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except RAGForgeError as exc:
        logger.error("api-keys command failed: %s", type(exc).__name__)
        print(f"[ERROR] {type(exc).__name__}: credential store operation failed.", file=sys.stderr)
        return 1


__all__ = ["credential_view", "execute_api_keys_command", "register_parser", "run_api_keys_command"]
