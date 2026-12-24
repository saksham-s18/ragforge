"""Bench-only outbox publisher whose Kafka client fails while a flag file exists.

Runs the production ``ragforge worker outbox`` command unchanged, in a process owned by
the benchmark run. Before that, aiokafka's producer ``start``/``send_and_wait`` and the
admin client's ``start`` are wrapped *in this process only*: while the file named by
``BENCH_KAFKA_FAULT_FLAG`` exists they raise aiokafka's own ``KafkaConnectionError``
(what a refused or dropped broker connection raises), so the real error classification,
release and backoff code paths run. The shared broker is never touched, and other
processes (indexing workers, other runs) keep using it normally.

Usage: python -m benchmarks.fault_outbox worker outbox --worker-id LABEL
"""

from __future__ import annotations

import os
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from aiokafka import AIOKafkaProducer  # type: ignore[import-untyped]
from aiokafka.admin import AIOKafkaAdminClient  # type: ignore[import-untyped]
from aiokafka.errors import KafkaConnectionError  # type: ignore[import-untyped]

FLAG_ENV = "BENCH_KAFKA_FAULT_FLAG"


def install(flag: Path) -> None:
    def wrap(cls: Any, name: str) -> None:
        original: Callable[..., Awaitable[Any]] = getattr(cls, name)

        async def faulty(self: Any, *args: Any, **kwargs: Any) -> Any:
            if flag.exists():
                raise KafkaConnectionError("bench-injected Kafka broker outage")
            return await original(self, *args, **kwargs)

        setattr(cls, name, faulty)

    wrap(AIOKafkaProducer, "start")
    wrap(AIOKafkaProducer, "send_and_wait")
    wrap(AIOKafkaAdminClient, "start")


def main() -> int:
    install(Path(os.environ[FLAG_ENV]))
    from ragforge.cli import main as cli_main

    return cli_main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
