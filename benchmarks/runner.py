"""Load generation with strictly separated warm-up and measured phases.

Only operations that *start* inside the measured window are recorded; anything started
during warm-up is discarded even if it completes later, and setup/cleanup never runs
inside either window.
"""

from __future__ import annotations

import asyncio
import itertools
import time
from collections.abc import Awaitable, Callable, Iterable
from typing import Any

from benchmarks.stats import OperationStats


class OperationError(Exception):
    """An operation failed in a classified way (e.g. ``http_503``)."""

    def __init__(self, kind: str, detail: str = "") -> None:
        super().__init__(f"{kind}: {detail}" if detail else kind)
        self.kind = kind


Operation = Callable[[int], Awaitable[Any]]


async def _timed(op: Operation, seq: int, timeout: float) -> tuple[float, str | None]:
    start = time.perf_counter()
    try:
        await asyncio.wait_for(op(seq), timeout=timeout)
    except TimeoutError:
        return time.perf_counter() - start, "timeout"
    except OperationError as exc:
        return time.perf_counter() - start, exc.kind
    except Exception as exc:  # noqa: BLE001 - every failure is classified and counted
        return time.perf_counter() - start, type(exc).__name__
    return time.perf_counter() - start, None


def _record(stats: OperationStats, latency: float, error: str | None) -> None:
    if error is None:
        stats.ok(latency)
    elif error == "timeout":
        stats.timeouts += 1
    else:
        stats.error(error)


async def closed_loop(
    name: str,
    op: Operation,
    *,
    concurrency: int,
    warmup_seconds: float,
    measure_seconds: float,
    timeout: float,
) -> OperationStats:
    """``concurrency`` clients each issue the next request as soon as the last completes."""
    stats = OperationStats(name)
    counter = itertools.count()
    t_start = time.perf_counter()
    t_measure = t_start + warmup_seconds
    t_end = t_measure + measure_seconds

    async def client() -> None:
        while True:
            began = time.perf_counter()
            if began >= t_end:
                return
            latency, error = await _timed(op, next(counter), timeout)
            if began >= t_measure:
                _record(stats, latency, error)

    await asyncio.gather(*(client() for _ in range(concurrency)))
    stats.wall_seconds = measure_seconds
    stats.extra["mode"] = "closed_loop"
    stats.extra["concurrency"] = concurrency
    return stats


async def open_loop(
    name: str,
    op: Operation,
    *,
    rate_per_second: float,
    warmup_seconds: float,
    measure_seconds: float,
    timeout: float,
    max_in_flight: int = 1000,
) -> OperationStats:
    """Fixed arrival rate (latency includes queueing when the system cannot keep up)."""
    stats = OperationStats(name)
    interval = 1.0 / rate_per_second
    t_start = time.perf_counter()
    t_measure = t_start + warmup_seconds
    t_end = t_measure + measure_seconds
    in_flight: set[asyncio.Task[None]] = set()
    dropped = 0

    async def fire(seq: int, scheduled: float) -> None:
        _, error = await _timed(op, seq, timeout)
        if scheduled >= t_measure:
            # Latency from the *scheduled* arrival, so client-side queueing is not hidden
            # (avoids coordinated omission).
            _record(stats, time.perf_counter() - scheduled, error)

    for seq in itertools.count():
        scheduled = t_start + seq * interval
        if scheduled >= t_end:
            break
        delay = scheduled - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        if len(in_flight) >= max_in_flight:
            if scheduled >= t_measure:
                dropped += 1
            continue
        task = asyncio.create_task(fire(seq, scheduled))
        in_flight.add(task)
        task.add_done_callback(in_flight.discard)
    if in_flight:
        await asyncio.gather(*in_flight)
    stats.wall_seconds = measure_seconds
    stats.extra.update(
        {"mode": "open_loop", "rate_per_second": rate_per_second, "dropped": dropped}
    )
    return stats


async def fixed_workload[T](
    name: str,
    items: Iterable[T],
    op: Callable[[T], Awaitable[Any]],
    *,
    concurrency: int,
    timeout: float,
) -> OperationStats:
    """Process every item exactly once with ``concurrency`` clients; wall = total time."""
    stats = OperationStats(name)
    queue: asyncio.Queue[T] = asyncio.Queue()
    for item in items:
        queue.put_nowait(item)

    async def client() -> None:
        while True:
            try:
                item = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            latency, error = await _timed(_bind(op, item), 0, timeout)
            _record(stats, latency, error)

    started = time.perf_counter()
    await asyncio.gather(*(client() for _ in range(concurrency)))
    stats.wall_seconds = time.perf_counter() - started
    stats.extra["mode"] = "fixed_workload"
    stats.extra["concurrency"] = concurrency
    return stats


def _bind[T](op: Callable[[T], Awaitable[Any]], item: T) -> Operation:
    async def bound(_seq: int) -> Any:
        return await op(item)

    return bound


async def wait_until(
    predicate: Callable[[], Awaitable[bool]], *, timeout: float, interval: float = 0.25
) -> float:
    """Poll until ``predicate`` is true; returns elapsed seconds or raises TimeoutError."""
    started = time.perf_counter()
    while True:
        if await predicate():
            return time.perf_counter() - started
        if time.perf_counter() - started > timeout:
            raise TimeoutError(f"condition not met within {timeout}s")
        await asyncio.sleep(interval)
