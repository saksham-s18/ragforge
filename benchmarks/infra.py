"""Disposable, run-scoped benchmark resources with strict safety guards.

Every run gets its own scratch PostgreSQL database (``ragforge_bench_<run>``, migrated to
head), its own Qdrant collection(s) (``bench_<run>...``) and its own Kafka topics and
consumer group (``ragforge.bench.<run>.*``). Only resources this process created are ever
dropped, and only names carrying the run's prefix. Targets must be loopback services
published by a ``ragforge-*`` container (checked read-only through ``docker ps``);
anything else is refused unless ``allow_remote`` is explicitly set.
"""

from __future__ import annotations

import asyncio
import re
import secrets
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from benchmarks.config import TargetConfig
from benchmarks.environment import REPO_ROOT

LOOPBACK = {"localhost", "127.0.0.1", "::1"}
DB_PREFIX = "ragforge_bench_"
QDRANT_PREFIX = "bench_"
TOPIC_PREFIX = "ragforge.bench."
_RUN_ID = re.compile(r"^[a-z0-9]{6,24}$")
PROTECTED_QDRANT = {"ragforge_chunks"}


class SafetyError(RuntimeError):
    """A benchmark target failed a safety check; nothing was touched."""


def new_run_id() -> str:
    return datetime.now(UTC).strftime("%m%d%H%M") + secrets.token_hex(3)


def _host_port(url: str, default_port: int) -> tuple[str, int]:
    if "://" not in url:
        url = "tcp://" + url
    parts = urlsplit(url)
    return (parts.hostname or "", parts.port or default_port)


def _container_for_port(port: int) -> str | None:
    try:
        done = subprocess.run(
            ["docker", "ps", "--filter", f"publish={port}", "--format", "{{.Names}}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    names = [n.strip() for n in done.stdout.splitlines() if n.strip()]
    return names[0] if len(names) == 1 else (",".join(names) if names else None)


def verify_target(name: str, url: str, default_port: int, target: TargetConfig) -> str:
    """Refuse non-loopback hosts and ports not owned by a ``ragforge-*`` container."""
    host, port = _host_port(url, default_port)
    if target.allow_remote:
        return f"{host}:{port} (allow_remote)"
    if host not in LOOPBACK:
        raise SafetyError(f"{name}: refusing non-loopback host {host!r} (set allow_remote).")
    owner = _container_for_port(port)
    if owner is None or not owner.startswith("ragforge-") or "," in owner:
        raise SafetyError(
            f"{name}: port {port} is published by {owner!r}, not a single ragforge-* container."
        )
    return f"{host}:{port} ({owner})"


async def _delete_consumer_group(admin: Any, group: str) -> None:
    """DeleteGroups via the group coordinator (aiokafka 0.15 has no high-level call)."""
    if hasattr(admin, "delete_consumer_groups"):
        await admin.delete_consumer_groups([group])
        return
    from aiokafka.protocol.admin import (  # type: ignore[import-untyped]
        DeleteGroupsRequest,
    )

    node = await admin.find_coordinator(group)
    response = await admin._send_request_to_node(node, DeleteGroupsRequest([group]))
    for name, error_code in response.results:
        if error_code:
            raise RuntimeError(f"DeleteGroups {name}: error_code={error_code}")


@dataclass
class BenchInfra:
    target: TargetConfig
    run_id: str = field(default_factory=new_run_id)
    kafka_partitions: int = 6
    database: str = ""
    owners: dict[str, str] = field(default_factory=dict)
    _created_db: bool = False
    _created_collections: set[str] = field(default_factory=set)
    _created_topics: set[str] = field(default_factory=set)
    groups_deleted: list[str] = field(default_factory=list)
    groups_left: list[str] = field(default_factory=list)
    _admin: AsyncEngine | None = None

    def __post_init__(self) -> None:
        if not _RUN_ID.match(self.run_id):
            raise SafetyError(f"Invalid run id {self.run_id!r}")
        self.database = f"{DB_PREFIX}{self.run_id}"

    # ----- names ---------------------------------------------------------------------
    @property
    def qdrant_collection(self) -> str:
        return f"{QDRANT_PREFIX}{self.run_id}"

    def qdrant_name(self, suffix: str) -> str:
        if not re.match(r"^[a-z0-9_]{1,32}$", suffix):
            raise SafetyError(f"Invalid Qdrant suffix {suffix!r}")
        return f"{QDRANT_PREFIX}{self.run_id}_{suffix}"

    @property
    def indexing_topic(self) -> str:
        return f"{TOPIC_PREFIX}{self.run_id}.indexing"

    @property
    def dlq_topic(self) -> str:
        return f"{TOPIC_PREFIX}{self.run_id}.dlq"

    @property
    def consumer_group(self) -> str:
        return f"ragforge-bench-{self.run_id}"

    @property
    def database_url(self) -> str:
        url = make_url(self.target.postgres_admin_url).set(
            drivername="postgresql+asyncpg", database=self.database
        )
        return url.render_as_string(hide_password=False)

    def app_env(self) -> dict[str, str]:
        """``RAGFORGE_*`` settings for subprocesses (contains the scratch DB password)."""
        return {
            "RAGFORGE_DATABASE_URL": self.database_url,
            "RAGFORGE_QDRANT_URL": self.target.qdrant_url,
            "RAGFORGE_QDRANT_COLLECTION": self.qdrant_collection,
            "RAGFORGE_KAFKA_BOOTSTRAP_SERVERS": self.target.kafka_bootstrap_servers,
            "RAGFORGE_KAFKA_INDEXING_TOPIC": self.indexing_topic,
            "RAGFORGE_KAFKA_DLQ_TOPIC": self.dlq_topic,
            "RAGFORGE_KAFKA_CONSUMER_GROUP": self.consumer_group,
            "RAGFORGE_KAFKA_CLIENT_ID": f"ragforge-bench-{self.run_id}",
        }

    # ----- lifecycle -----------------------------------------------------------------
    def verify(self) -> None:
        if not self.target.postgres_admin_url:
            raise SafetyError(
                "No PostgreSQL target configured (--postgres / RAGFORGE_BENCH_POSTGRES_URL)."
            )
        pg = make_url(self.target.postgres_admin_url)
        self.owners["postgres"] = verify_target(
            "postgres", f"tcp://{pg.host}:{pg.port or 5432}", 5432, self.target
        )
        if self.target.qdrant_url:
            self.owners["qdrant"] = verify_target(
                "qdrant", self.target.qdrant_url, 6333, self.target
            )
        if self.target.kafka_bootstrap_servers:
            first = self.target.kafka_bootstrap_servers.split(",")[0]
            self.owners["kafka"] = verify_target("kafka", first, 9092, self.target)

    async def setup(self, *, kafka: bool = True) -> None:
        self.verify()
        admin_url = make_url(self.target.postgres_admin_url).set(drivername="postgresql+asyncpg")
        self._admin = create_async_engine(admin_url, isolation_level="AUTOCOMMIT")
        async with self._admin.connect() as conn:
            exists = await conn.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": self.database}
            )
            if exists:
                raise SafetyError(f"Scratch database {self.database} already exists; refusing.")
            await conn.execute(text(f'CREATE DATABASE "{self.database}"'))
        self._created_db = True
        await asyncio.to_thread(self._alembic_upgrade)
        if kafka and self.target.kafka_bootstrap_servers:
            await self.create_topics()

    def _alembic_upgrade(self) -> None:
        from alembic import command
        from alembic.config import Config

        cfg = Config(str(REPO_ROOT / "alembic.ini"))
        cfg.set_main_option(
            "script_location", str(REPO_ROOT / "src/ragforge/adapters/postgres/migrations")
        )
        cfg.set_main_option("sqlalchemy.url", self.database_url.replace("%", "%%"))
        command.upgrade(cfg, "head")

    async def create_topics(self) -> None:
        from aiokafka.admin import AIOKafkaAdminClient, NewTopic  # type: ignore[import-untyped]

        admin = AIOKafkaAdminClient(
            bootstrap_servers=self.target.kafka_bootstrap_servers,
            client_id=f"ragforge-bench-{self.run_id}-admin",
        )
        await admin.start()
        try:
            topics = [self.indexing_topic, self.dlq_topic]
            await admin.create_topics(
                [
                    NewTopic(t, num_partitions=self.kafka_partitions, replication_factor=1)
                    for t in topics
                ]
            )
            self._created_topics.update(topics)
        finally:
            await admin.close()

    def track_qdrant_collection(self, name: str) -> None:
        if not name.startswith(f"{QDRANT_PREFIX}{self.run_id}") or name in PROTECTED_QDRANT:
            raise SafetyError(f"Refusing to own Qdrant collection {name!r}")
        self._created_collections.add(name)

    async def teardown(self) -> dict[str, Any]:
        report: dict[str, Any] = {"kept": self.target.keep_resources}
        if self.target.keep_resources:
            report["database"] = self.database
            return report
        report["qdrant_deleted"] = await self._drop_qdrant()
        report["topics_deleted"] = await self._drop_topics()
        report["consumer_groups_deleted"] = self.groups_deleted
        if self.groups_left:
            report["consumer_groups_left"] = self.groups_left
        if self._created_db and self._admin is not None:
            assert self.database.startswith(DB_PREFIX)
            async with self._admin.connect() as conn:
                await conn.execute(text(f'DROP DATABASE IF EXISTS "{self.database}" WITH (FORCE)'))
            report["database_dropped"] = self.database
        if self._admin is not None:
            await self._admin.dispose()
        return report

    async def _drop_qdrant(self) -> list[str]:
        if not self.target.qdrant_url:
            return []
        from qdrant_client import AsyncQdrantClient

        client = AsyncQdrantClient(url=self.target.qdrant_url, check_compatibility=False)
        deleted: list[str] = []
        try:
            existing = {c.name for c in (await client.get_collections()).collections}
            # The configured index plus anything this run created (e.g. migration targets).
            mine = {n for n in existing if n.startswith(f"{QDRANT_PREFIX}{self.run_id}")}
            for name in sorted(mine | (self._created_collections & existing)):
                if name in PROTECTED_QDRANT or not name.startswith(QDRANT_PREFIX + self.run_id):
                    continue
                await client.delete_collection(name)
                deleted.append(name)
        finally:
            await client.close()
        return deleted

    async def _drop_groups(self, admin: Any) -> tuple[list[str], list[str]]:
        """Delete this run's consumer groups (main and e.g. ``-replay``); report leftovers.

        A group can still hold members for a session timeout after its workers die, and
        the broker then refuses deletion, so retry briefly instead of failing silently.
        """
        prefix = self.consumer_group
        left: list[str] = []
        deleted: list[str] = []
        for attempt in range(6):
            groups = [g[0] for g in await admin.list_consumer_groups() if g[0].startswith(prefix)]
            left = []
            for group in groups:
                try:
                    await _delete_consumer_group(admin, group)
                    deleted.append(group)
                except Exception:  # noqa: BLE001 - still has members; retried below
                    left.append(group)
            if not left:
                break
            await asyncio.sleep(2.0 * (attempt + 1))
        return deleted, left

    async def _drop_topics(self) -> list[str]:
        if not self._created_topics:
            return []
        from aiokafka.admin import AIOKafkaAdminClient

        admin = AIOKafkaAdminClient(
            bootstrap_servers=self.target.kafka_bootstrap_servers,
            client_id=f"ragforge-bench-{self.run_id}-admin",
        )
        await admin.start()
        try:
            topics = sorted(
                t for t in self._created_topics if t.startswith(TOPIC_PREFIX + self.run_id)
            )
            await admin.delete_topics(topics)
            self.groups_deleted, self.groups_left = await self._drop_groups(admin)
            return topics
        finally:
            await admin.close()
