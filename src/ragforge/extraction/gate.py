"""Who may extract a file now, who waits, and who is refused."""

import asyncio
from collections import Counter, OrderedDict, deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from uuid import UUID

from ragforge.domain.exceptions import ExtractionBusyError

_Waiter = asyncio.Future[None]


class ExtractionGate:
    """A fixed number of slots, a bounded queue, and turns by tenant.

    - A tenant holds at most ``per_tenant`` places, running and waiting together.
    - With several slots a tenant never runs in all of them, so that one tenant's slow files
      do not keep every other tenant out.
    - A free slot goes to the tenants in turn, not to whoever queued most.
    - Nobody waits longer than ``wait_seconds``: a client gets an answer it can act on.

    Work without a tenant (command line) is bound only by the slots and the queue. Must be
    used from one event loop; it holds no state outside this process.
    """

    def __init__(
        self,
        slots: int,
        *,
        max_waiting: int,
        per_tenant: int = 0,
        wait_seconds: float | None = None,
        on_change: Callable[[int, int], None] | None = None,
    ) -> None:
        self._slots = slots
        self._max_waiting = max_waiting
        self._per_tenant = per_tenant
        self._wait_seconds = wait_seconds
        self._on_change = on_change
        self._running: Counter[UUID | None] = Counter()
        # Tenants in the order in which they get the next slot.
        self._queues: OrderedDict[UUID | None, deque[_Waiter]] = OrderedDict()

    @property
    def running(self) -> int:
        return self._running.total()

    @property
    def waiting(self) -> int:
        return sum(map(len, self._queues.values()))

    def check(self, tenant: UUID | None) -> None:
        """Raise if a file of this tenant would be refused now. Reserves nothing.

        Raises:
            ExtractionBusyError: kind ``tenant_busy``, ``busy`` or ``unavailable``.
        """
        if self._slots < 1:
            raise ExtractionBusyError(
                "Files cannot be processed on this server.", kind="unavailable"
            )
        held = self._running[tenant] + len(self._queues.get(tenant, ()))
        if tenant is not None and 0 < self._per_tenant <= held:
            raise ExtractionBusyError(
                "Too many of your files are being processed; retry later.", kind="tenant_busy"
            )
        if not self._may_run(tenant) and self.waiting >= self._max_waiting:
            raise ExtractionBusyError("Too many files are being processed; retry later.")

    @asynccontextmanager
    async def slot(self, tenant: UUID | None) -> AsyncIterator[None]:
        """Wait for a slot and hold it.

        Raises:
            ExtractionBusyError: see :meth:`check`, and kind ``queue_timeout``.
        """
        self.check(tenant)
        if self._may_run(tenant):
            self._running[tenant] += 1
            self._changed()
        else:
            await self._wait(tenant)
        try:
            yield
        finally:
            self._release(tenant)

    def _may_run(self, tenant: UUID | None) -> bool:
        if self.running >= self._slots:
            return False
        return tenant is None or self._running[tenant] < max(1, self._slots - 1)

    async def _wait(self, tenant: UUID | None) -> None:
        waiter: _Waiter = asyncio.get_running_loop().create_future()
        self._queues.setdefault(tenant, deque()).append(waiter)
        self._changed()
        try:
            async with asyncio.timeout(self._wait_seconds):
                await waiter
        except BaseException as exc:
            if waiter.done() and not waiter.cancelled():
                self._release(tenant)  # got the slot in the moment of giving up
            else:
                self._forget(tenant, waiter)
            if isinstance(exc, TimeoutError):
                raise ExtractionBusyError(
                    "No capacity became free in time; retry later.", kind="queue_timeout"
                ) from exc
            raise

    def _forget(self, tenant: UUID | None, waiter: _Waiter) -> None:
        queue = self._queues[tenant]
        queue.remove(waiter)
        if not queue:
            del self._queues[tenant]
        self._changed()

    def _release(self, tenant: UUID | None) -> None:
        self._running[tenant] -= 1
        if not self._running[tenant]:
            del self._running[tenant]  # tenants come and go, their entries must not stay
        while (chosen := self._next()) is not None:
            tenant = chosen[0]
            queue = self._queues[tenant]
            # A cancelled waiter removes itself when its task runs; until then skip it here.
            waiter = next((w for w in queue if not w.done()), None)
            assert waiter is not None  # guaranteed by _next
            queue.remove(waiter)
            if queue:
                self._queues.move_to_end(tenant)
            else:
                del self._queues[tenant]
            self._running[tenant] += 1
            waiter.set_result(None)
        self._changed()

    def _next(self) -> tuple[UUID | None] | None:
        """The tenant whose turn it is (in a tuple: None is one, too)."""
        for tenant, queue in self._queues.items():
            if self._may_run(tenant) and any(not waiter.done() for waiter in queue):
                return (tenant,)
        return None

    def _changed(self) -> None:
        if self._on_change is not None:
            self._on_change(self.running, self.waiting)


__all__ = ["ExtractionGate"]
