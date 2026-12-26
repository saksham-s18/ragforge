"""``ragforge ops`` and ``ragforge config check``.

``ops`` acts with the operator's own PostgreSQL credentials; there is no HTTP surface.
"""

import argparse
import asyncio
import json
import logging
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import AliasChoices, ValidationError
from pydantic_core import to_jsonable_python
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncEngine

from ragforge.adapters.postgres import (
    PostgresOperations,
    create_postgres_engine,
    create_session_factory,
)
from ragforge.adapters.postgres.operations import PipelineBacklog
from ragforge.adapters.postgres.schema import SchemaBehindError, require_current_schema
from ragforge.adapters.vector_stores.qdrant import CONNECTION_LIMITS
from ragforge.core.config import Settings, get_settings, unwrap_secret
from ragforge.core.logging import setup_logging
from ragforge.core.production import ROLES, production_config_issues
from ragforge.core.resources import required_memory_mb
from ragforge.domain.exceptions import RAGForgeError
from ragforge.services.diagnostics import Finding, diagnose_backlog

logger = logging.getLogger(__name__)

_PROBE_SECONDS = 5.0


def register_parsers(subparsers: Any) -> None:
    ops = subparsers.add_parser("ops", help="Pipeline backlog and data retention.")
    sub = ops.add_subparsers(dest="ops_command")

    status = sub.add_parser(
        "status", help="Unfinished work: outbox, dead letters, expired leases, stuck jobs."
    )
    status.add_argument("--json", action="store_true", help="Emit JSON.")
    status.add_argument(
        "--max-age-seconds",
        type=float,
        default=None,
        help="Exit 2 when the oldest unindexed document is older than this.",
    )
    status.add_argument(
        "--fail-on-dead-letters",
        action="store_true",
        help="Exit 2 when dead-lettered events exist.",
    )

    requeue = sub.add_parser(
        "requeue-unfinished",
        help=(
            "Publish again the events of jobs that never finished although their event was "
            "handed to Kafka (recovery after Kafka lost data)."
        ),
    )
    requeue.add_argument(
        "--older-than-seconds",
        type=float,
        default=900.0,
        help="Only events published longer ago than this (default 900).",
    )
    requeue.add_argument("--json", action="store_true", help="Emit JSON.")

    purge = sub.add_parser(
        "purge",
        help=(
            "Remove history nothing can read any more: text of superseded versions and "
            "deleted documents, published outbox events, finished jobs."
        ),
    )
    purge.add_argument(
        "--older-than-days", type=float, required=True, help="Keep anything newer than this."
    )
    purge.add_argument(
        "--execute", action="store_true", help="Delete. Without it, only count what would go."
    )
    purge.add_argument(
        "--batch-size", type=int, default=1_000, help="Rows per transaction (default 1000)."
    )
    purge.add_argument("--json", action="store_true", help="Emit JSON.")

    diagnose = sub.add_parser(
        "diagnose",
        help="Check PostgreSQL, schema, Qdrant and the pipeline, and say what to do.",
    )
    diagnose.add_argument("--json", action="store_true", help="Emit JSON.")
    diagnose.add_argument(
        "--max-age-seconds",
        type=float,
        default=900.0,
        help="Unfinished work older than this is a problem (default 900).",
    )

    config = subparsers.add_parser("config", help="Validate configuration.")
    config_sub = config.add_subparsers(dest="config_command")
    check = config_sub.add_parser(
        "check",
        help="Report what production would refuse to start with (never prints values).",
    )
    check.add_argument(
        "--role", choices=ROLES, action="append", help="Process role; repeatable (default all)."
    )
    config_sub.add_parser(
        "reference",
        help="Print every setting with its default as Markdown (docs/configuration.md).",
    )


def settings_reference() -> str:
    """Markdown table of every setting, from the code that reads them."""
    rows = ["| Variable | Default | Meaning |", "|---|---|---|"]
    for name, field in Settings.model_fields.items():
        alias = field.validation_alias
        variable = (
            str(alias.choices[0]) if isinstance(alias, AliasChoices) else f"RAGFORGE_{name}".upper()
        )
        default = field.get_default(call_default_factory=True)
        if isinstance(default, dict) and default:
            default = json.dumps(to_jsonable_python(default))
        shown = "(unset)" if default in (None, {}) else f"`{getattr(default, 'value', default)}`"
        meaning = " ".join((field.description or "").split()).replace("|", "\\|")
        rows.append(f"| `{variable}` | {shown} | {meaning} |")
    return "\n".join(rows)


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, default=str))
        return
    for key, value in payload.items():
        print(f"{key:<34} {value}")


async def _status(args: argparse.Namespace, operations: PostgresOperations) -> int:
    backlog = await operations.pipeline_backlog()
    _emit(backlog.to_dict(), args.json)
    stuck = (
        args.max_age_seconds is not None
        and backlog.jobs_oldest_unfinished_seconds > args.max_age_seconds
    )
    dead = args.fail_on_dead_letters and backlog.outbox_dead_letter > 0
    return 2 if stuck or dead else 0


async def _purge(args: argparse.Namespace, operations: PostgresOperations) -> int:
    if args.older_than_days < 1:
        raise ValueError("--older-than-days must be at least 1")
    cutoff = datetime.now(UTC) - timedelta(days=args.older_than_days)
    result = await operations.apply_retention(
        cutoff,
        dry_run=not args.execute,
        batch_size=args.batch_size,
        on_batch=lambda step, total: logger.info("Retention %s removed=%d", step, total),
    )
    _emit(
        {"mode": "deleted" if args.execute else "dry-run", "cutoff": cutoff, **result.to_dict()},
        args.json,
    )
    return 0


async def _requeue(args: argparse.Namespace, operations: PostgresOperations) -> int:
    if args.older_than_seconds < 0:
        raise ValueError("--older-than-seconds must not be negative")
    older_than = datetime.now(UTC) - timedelta(seconds=args.older_than_seconds)
    _emit({"requeued_events": await operations.requeue_unfinished(older_than)}, args.json)
    return 0


async def _probe_postgres(engine: AsyncEngine) -> tuple[list[Finding], PipelineBacklog | None]:
    session_factory = create_session_factory(engine)
    started = time.perf_counter()
    try:
        async with asyncio.timeout(_PROBE_SECONDS), session_factory() as session:
            await require_current_schema(session)
    except SchemaBehindError as exc:
        return [Finding("error", "schema", str(exc))], None
    except (RAGForgeError, OSError, TimeoutError) as exc:
        advice = "check RAGFORGE_DATABASE_URL, the server and the network"
        return [Finding("error", "postgres", f"unreachable ({type(exc).__name__}): {advice}")], None
    milliseconds = (time.perf_counter() - started) * 1000
    backlog = await PostgresOperations(session_factory).pipeline_backlog()
    return [Finding("ok", "postgres", f"schema is current, answered in {milliseconds:.0f} ms")], (
        backlog
    )


async def _probe_qdrant(settings: Settings) -> Finding:
    client = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=unwrap_secret(settings.qdrant_api_key),
        check_compatibility=False,
        limits=CONNECTION_LIMITS,
        timeout=int(_PROBE_SECONDS),
    )
    started = time.perf_counter()
    try:
        async with asyncio.timeout(_PROBE_SECONDS):
            names = {c.name for c in (await client.get_collections()).collections}
    except Exception as exc:  # the client raises errors of several libraries
        advice = (
            "dense retrieval and indexing stand still; check RAGFORGE_QDRANT_URL and the server"
        )
        return Finding("error", "qdrant", f"unreachable ({type(exc).__name__}): {advice}")
    finally:
        await client.close()
    if settings.qdrant_collection not in names:
        return Finding(
            "warning",
            "qdrant",
            f"collection '{settings.qdrant_collection}' does not exist: start an indexing worker, "
            "or restore it with 'ragforge reconcile --repair'",
        )
    milliseconds = (time.perf_counter() - started) * 1000
    return Finding("ok", "qdrant", f"answered in {milliseconds:.0f} ms")


async def _diagnose(args: argparse.Namespace, settings: Settings) -> int:
    engine = create_postgres_engine(settings)
    try:
        (findings, backlog), qdrant = await asyncio.gather(
            _probe_postgres(engine), _probe_qdrant(settings)
        )
    finally:
        await engine.dispose()
    findings.append(qdrant)
    if backlog is not None:
        findings += diagnose_backlog(backlog.to_dict(), args.max_age_seconds)
    if args.json:
        print(json.dumps([asdict(finding) for finding in findings], indent=2))
    else:
        for finding in findings:
            print(f"{finding.level:<8} {finding.check:<12} {finding.message}")
    return 2 if any(finding.level == "error" for finding in findings) else 0


async def execute_ops_command(args: argparse.Namespace, settings: Settings) -> int:
    if args.ops_command == "diagnose":
        return await _diagnose(args, settings)
    engine = create_postgres_engine(settings)
    try:
        operations = PostgresOperations(create_session_factory(engine))
        if args.ops_command == "status":
            return await _status(args, operations)
        if args.ops_command == "requeue-unfinished":
            return await _requeue(args, operations)
        return await _purge(args, operations)
    finally:
        await engine.dispose()


def _memory_needed(settings: Settings) -> str:
    files, each = settings.extraction_max_concurrent, settings.extraction_max_memory_mb
    reserved = settings.extraction_reserved_memory_mb
    needed = required_memory_mb(concurrent=files, memory_mb=each, reserved_mb=reserved)
    return (
        f"uploads need a container memory limit of {needed} MB: {reserved} for the service and "
        f"{files} x {each} for extractions; with less, fewer files are processed at once"
    )


def _check_config(args: argparse.Namespace) -> int:
    try:
        settings = get_settings()
    except ValidationError as exc:
        # str(exc) would print the rejected values, which may be secrets.
        for error in exc.errors(include_input=False, include_url=False, include_context=False):
            print(f"error    all        {'.'.join(map(str, error['loc']))}: {error['msg']}")
        return 1
    failed = False
    for role in args.role or ROLES:
        for issue in production_config_issues(settings, role):
            failed = failed or issue.severity == "error"
            print(f"{issue.severity:<8} {role:<10} {issue}")
        if role == "api" and settings.uploads_enabled:
            # Not checked here: this command may run in another container than the API.
            print(f"{'info':<8} {role:<10} {_memory_needed(settings)}")
    print("configuration " + ("REJECTED" if failed else "accepted") + " for production")
    return 1 if failed else 0


def run_ops_command(args: argparse.Namespace) -> int:
    if args.command == "config":
        if args.config_command == "reference":
            print(settings_reference())
            return 0
        return _check_config(args)
    settings = get_settings()
    setup_logging(settings)
    try:
        return asyncio.run(execute_ops_command(args, settings))
    except (ValueError, RAGForgeError) as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


__all__ = [
    "execute_ops_command",
    "register_parsers",
    "run_ops_command",
]
