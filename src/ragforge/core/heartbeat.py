"""Liveness of worker processes, which have no HTTP endpoint to probe.

The worker loop touches a file; a container health check compares its age. The file says
"the loop is turning", not "the pipeline is healthy": a worker waiting out a Kafka outage
keeps beating, because restarting it would not help. Pipeline health is alerted on from
the backlog age gauges of the API's ``/metrics``.
"""

import logging
import time
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)


class HeartbeatFile:
    """Touches ``path`` at most once per ``min_interval_seconds``. No path: does nothing."""

    def __init__(
        self,
        path: str | None,
        *,
        min_interval_seconds: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._path = Path(path) if path else None
        self._min_interval = min_interval_seconds
        self._clock = clock
        self._last = float("-inf")

    def beat(self) -> None:
        if self._path is None or self._clock() - self._last < self._min_interval:
            return
        self._last = self._clock()
        try:
            self._path.touch()
        except OSError as exc:
            # A full or read-only disk must not stop indexing; the health check will fail.
            logger.warning("Could not write worker heartbeat file: %s", type(exc).__name__)


__all__ = ["HeartbeatFile"]
