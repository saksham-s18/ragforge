"""``ragforge outbox`` operator commands: outbox status and bounded dead-letter replay.

These act with the operator's own PostgreSQL credentials; there is no HTTP surface.
Replay only moves dead-lettered rows back to pending: the running outbox publisher then
paces them through its fair claim and admission cap, so a replay of any size is safe to
start, and running the same command again resumes an interrupted replay.
"""

import argparse
import asyncio
import json
import logging
import sys
from typing import Any
from uuid import UUID

from sqlalchemy import func, select

from ragforge.adapters.postgres import (
    PostgresUnitOfWork,
    create_postgres_engine,
    create_session_factory,
)
from ragforge.adapters.postgres.models import OutboxEventORM
from ragforge.core.config import Settings, get_settings
from ragforge.core.logging import setup_logging
from ragforge.domain.exceptions import RAGForgeError
from ragforge.services.distributed_ingestion import DistributedIngestionService

logger = logging.getLogger(__name__)


def register_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "outbox",
        help="Inspect the transactional outbox and replay dead-lettered events.",
    )
    sub = parser.add_subparsers(dest="outbox_command")

    status = sub.add_parser("status", help="Count outbox events by status (and tenant).")
    status.add_argument("--tenant-id", type=UUID, default=None, help="Only this tenant.")
    status.add_argument("--json", action="store_true", help="Emit JSON.")

    replay = sub.add_parser(
        "replay-dead-letters",
        help="Requeue dead-lettered events in bounded, resumable batches.",
    )
    replay.add_argument("--tenant-id", type=UUID, default=None, help="Only this tenant.")
    replay.add_argument(
        "--batch-size", type=int, default=100, help="Events per transaction (default 100)."
    )
    replay.add_argument(
        "--max-events", type=int, default=None, help="Stop after this many (default: all)."
    )
    replay.add_argument(
        "--after-sequence-id",
        type=int,
        default=0,
        help="Resume after this outbox sequence id (the 'cursor' of an earlier run).",
    )
    replay.add_argument("--json", action="store_true", help="Emit JSON.")


async def _status(session_factory: Any, tenant_id: UUID | None) -> list[dict[str, Any]]:
    stmt = select(
        OutboxEventORM.tenant_id, OutboxEventORM.status, func.count().label("events")
    ).group_by(OutboxEventORM.tenant_id, OutboxEventORM.status)
    if tenant_id is not None:
        stmt = stmt.where(OutboxEventORM.tenant_id == tenant_id)
    async with session_factory() as session:
        rows = (await session.execute(stmt.order_by(OutboxEventORM.tenant_id))).all()
    return [{"tenant_id": str(t), "status": s, "events": int(n)} for t, s, n in rows]


async def execute_outbox_command(args: argparse.Namespace, settings: Settings) -> int:
    engine = create_postgres_engine(settings)
    try:
        session_factory = create_session_factory(engine)
        if args.outbox_command == "status":
            payload: Any = await _status(session_factory, args.tenant_id)
        elif args.outbox_command == "replay-dead-letters":
            service = DistributedIngestionService(lambda: PostgresUnitOfWork(session_factory))
            payload = await service.replay_dead_letters(
                tenant_id=args.tenant_id,
                batch_size=args.batch_size,
                max_events=args.max_events,
                after_sequence_id=args.after_sequence_id,
            )
        else:
            return 0
        if args.json:
            print(json.dumps(payload, indent=2, default=str))
        else:
            for row in payload if isinstance(payload, list) else [payload]:
                print("  ".join(f"{k}={v}" for k, v in row.items()))
        return 0
    finally:
        await engine.dispose()


def run_outbox_command(args: argparse.Namespace) -> int:
    """Synchronous CLI entry for ``ragforge outbox``."""
    settings = get_settings()
    setup_logging(settings)
    try:
        return asyncio.run(execute_outbox_command(args, settings))
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except RAGForgeError as exc:
        logger.error("outbox command failed: %s: %s", type(exc).__name__, exc)
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


__all__ = ["execute_outbox_command", "register_parser", "run_outbox_command"]
