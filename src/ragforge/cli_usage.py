"""``ragforge usage``: usage statistics for operators.

Acts with the operator's own PostgreSQL credentials and may therefore read any tenant; tenants
themselves use ``GET /api/v1/usage``.
"""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from ragforge.adapters.postgres import (
    PostgresUsageStore,
    create_postgres_engine,
    create_session_factory,
)
from ragforge.core.config import Settings, get_settings
from ragforge.core.logging import setup_logging
from ragforge.domain.exceptions import RAGForgeError
from ragforge.domain.usage import OPERATIONS
from ragforge.ports.usage import GROUPINGS


def register_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser("usage", help="Requests, tokens, cost and latency by tenant.")
    sub = parser.add_subparsers(dest="usage_command", required=True)

    tenants = sub.add_parser("tenants", help="Tenants with the highest cost and most requests.")
    report = sub.add_parser("report", help="Statistics of one tenant.")
    pipeline = sub.add_parser("pipeline", help="Documents, queue and freshness of one tenant.")
    for command in (report, pipeline):
        command.add_argument("--tenant-id", type=UUID, required=True)
    for command in (tenants, report):
        command.add_argument(
            "--days", type=int, default=7, help="Today (UTC) and the days before (default 7)."
        )
        command.add_argument("--limit", type=int, default=100, help="Most rows (default 100).")
    report.add_argument(
        "--by", nargs="+", choices=GROUPINGS, default=["operation", "outcome"], help="Group by."
    )
    report.add_argument("--interval", choices=("hour", "day"), help="Time series.")
    report.add_argument("--operation", choices=OPERATIONS, help="Only this operation.")
    for command in (tenants, report, pipeline):
        command.add_argument("--json", action="store_true", help="Emit JSON.")


def _print_table(rows: list[dict[str, Any]]) -> None:
    if not rows:
        print("no usage recorded")
        return
    flat = []
    for row in rows:
        latency = row.pop("latency_ms", None)
        if latency is not None:
            row |= {f"{name}_ms": latency[name] for name in ("p50", "p95", "max")}
        flat.append({name: "" if value is None else str(value) for name, value in row.items()})
    widths = {name: max(len(name), *(len(row[name]) for row in flat)) for name in flat[0]}
    print("  ".join(name.ljust(width) for name, width in widths.items()))
    for row in flat:
        print("  ".join(row[name].ljust(width) for name, width in widths.items()))


async def execute_usage_command(args: argparse.Namespace, settings: Settings) -> int:
    engine = create_postgres_engine(settings)
    try:
        store = PostgresUsageStore(create_session_factory(engine))
        if args.usage_command == "pipeline":
            state = asdict(await store.pipeline(args.tenant_id))
            if args.json:
                print(json.dumps(state, indent=2, default=str))
            else:
                for name, value in state.items():
                    print(f"{name:<28} {value}")
            return 0
        if args.days < 1 or args.limit < 1:
            raise ValueError("--days and --limit must be positive")
        end = datetime.now(UTC)
        start = (end - timedelta(days=args.days - 1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        if args.usage_command == "tenants":
            rows = await store.top_tenants(start, end, limit=args.limit)
        else:
            report = await store.report(
                args.tenant_id,
                start,
                end,
                group_by=args.by,
                interval=args.interval,
                operation=args.operation,
                limit=args.limit,
            )
            rows = [row.to_dict() for row in report]
        if args.json:
            print(json.dumps(rows, indent=2, default=str))
        else:
            _print_table(rows)
        return 0
    finally:
        await engine.dispose()


def run_usage_command(args: argparse.Namespace) -> int:
    settings = get_settings()
    setup_logging(settings)
    try:
        return asyncio.run(execute_usage_command(args, settings))
    except (ValueError, RAGForgeError) as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


__all__ = ["execute_usage_command", "register_parser", "run_usage_command"]
