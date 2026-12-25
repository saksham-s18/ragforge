"""Who and what the current work belongs to: for logs, correlation and usage analytics.

Set once at the edge (HTTP middleware, worker loop) and visible to everything called from
there. It never decides what a caller may do; authorization passes tenants explicitly.
"""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

_ACCEPTED_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{7,63}")


@dataclass
class OperationContext:
    request_id: str
    # Filled in after authentication.
    tenant_id: UUID | None = None
    key_id: str = ""
    scope: str = ""

    @property
    def correlation_id(self) -> UUID:
        """The request id as the UUID that events and jobs carry."""
        try:
            return UUID(self.request_id)
        except ValueError:
            return uuid5(NAMESPACE_URL, f"ragforge-request:{self.request_id}")


_current: ContextVar[OperationContext | None] = ContextVar("ragforge_context", default=None)


def current_context() -> OperationContext | None:
    return _current.get()


@contextmanager
def operation_context(context: OperationContext) -> Iterator[OperationContext]:
    token = _current.set(context)
    try:
        yield context
    finally:
        _current.reset(token)


def new_correlation_id() -> UUID:
    """Of the current request, so that its indexing work can be traced back to it."""
    context = _current.get()
    return uuid4() if context is None else context.correlation_id


def request_id_from(value: str | None) -> str:
    """A caller's own id if it is harmless in a log line, else a new one."""
    return value if value and _ACCEPTED_ID.fullmatch(value) else str(uuid4())


__all__ = [
    "OperationContext",
    "current_context",
    "new_correlation_id",
    "operation_context",
    "request_id_from",
]
