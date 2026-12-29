"""Abuse protection for the HTTP layer: body limits, rate limits, concurrency limits.

Everything here is in-process state. With several API processes (``RAGFORGE_API_REPLICAS``)
each enforces its share of the tenant limits. Together they never admit more than configured;
a tenant whose requests all reach one process is limited earlier. That is the safe side, and
it needs no shared store that every request would wait for.
"""

import asyncio
import hashlib
import json
import math
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Collection, Hashable
from contextlib import asynccontextmanager
from uuid import UUID

from fastapi import HTTPException, Request, status
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ragforge.api.errors import CLIENT_CLOSED_REQUEST
from ragforge.core.config import Settings
from ragforge.domain.enums import ApiScope


class _BodyRejectedError(HTTPException):
    def __init__(self, status_code: int, detail: str, reason: str) -> None:
        super().__init__(status_code, detail)
        self.reason = reason


def _too_large() -> _BodyRejectedError:
    return _BodyRejectedError(413, "Request body is too large.", "too_large")


def _too_slow() -> _BodyRejectedError:
    return _BodyRejectedError(408, "Request body was not received in time.", "body_timeout")


# Bodies up to this size are always accepted (every query fits). Larger ones share a budget
# of this many maximum-size bodies per process.
_SMALL_BODY_BYTES = 64 * 1024
_LARGE_BODIES_IN_MEMORY = 8
# How long the rest of a refused body is still received, and thrown away.
_LINGER_SECONDS = 10.0


class RequestBodyLimitMiddleware:
    """Refuse oversized or never-ending request bodies before they reach a handler.

    ``Content-Length`` is only a hint (it may be absent or false), so received bytes are
    counted as well. The timeout covers receiving the body, not processing the request.

    Bodies are in memory before the caller is authenticated. A limit per body alone would
    let anonymous clients fill the memory with many large bodies at once, so large bodies
    also share a budget; beyond it they get 503 while small requests are still served.

    ``streamed_paths`` are the exception: their handlers authenticate first and read the body
    themselves with :func:`read_body`, under the same limits. ``on_reject`` is told the
    reason when such a body is refused.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_bytes: int,
        timeout_seconds: float,
        streamed_paths: Collection[str] = (),
        on_reject: Callable[[str], None] = lambda reason: None,
    ) -> None:
        self._app = app
        self._max_bytes = max_bytes
        self._timeout = timeout_seconds
        self._streamed = frozenset(streamed_paths)
        self._on_reject = on_reject
        self._large_bytes = 0

    def _reserve(self, received: int, reserved: int) -> int:
        """Count what was received so far of one body; returns what now counts as reserved."""
        if received > self._max_bytes:
            raise _too_large()
        if received <= _SMALL_BODY_BYTES:
            return reserved
        if self._large_bytes + received - reserved > _LARGE_BODIES_IN_MEMORY * self._max_bytes:
            raise _BodyRejectedError(503, "Too many large requests; retry later.", "body_budget")
        self._large_bytes += received - reserved
        return received

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        streamed = scope.get("path") in self._streamed
        for name, value in scope["headers"]:
            if name == b"content-length" and value.isdigit() and int(value) > self._max_bytes:
                if streamed:
                    self._on_reject("too_large")
                await self._reject(receive, send, _too_large())
                return
        if streamed:
            await self._stream(scope, receive, send)
            return

        # Read the whole body first. Handlers need it complete anyway (JSON), and a limit
        # hit while the framework parses would surface as its generic 400 instead.
        # One buffer, not a list of messages: a client sending single bytes would otherwise
        # make every byte cost a few hundred.
        body = bytearray()
        messages: list[Message] = []
        reserved = 0
        try:
            async with asyncio.timeout(self._timeout):
                while True:
                    message = await receive()
                    if message["type"] != "http.request":
                        # The client went away; let the application see it.
                        messages.append(
                            {"type": "http.request", "body": bytes(body), "more_body": True}
                        )
                        messages.append(message)
                        break
                    body += message.get("body", b"")
                    reserved = self._reserve(len(body), reserved)
                    if not message.get("more_body", False):
                        messages.append(
                            {"type": "http.request", "body": bytes(body), "more_body": False}
                        )
                        break
            body.clear()
        except TimeoutError:
            await self._reject(receive, send, _too_slow(), linger=False)
        except _BodyRejectedError as exc:
            body.clear()
            self._large_bytes -= reserved
            reserved = 0
            await self._reject(receive, send, exc)
        else:
            pending = iter(messages)

            async def replay() -> Message:
                message = next(pending, None)
                return message if message is not None else await receive()

            await self._app(scope, replay, send)
        finally:
            self._large_bytes -= reserved

    async def _stream(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass the body on as it arrives, counted; answer early without cutting the line."""
        received = reserved = 0
        complete = early = False
        deadline: float | None = None

        async def counted() -> Message:
            nonlocal received, reserved, complete, deadline
            if complete:
                return await receive()
            if deadline is None:
                deadline = asyncio.get_running_loop().time() + self._timeout
            try:
                async with asyncio.timeout_at(deadline):
                    message = await receive()
                if message["type"] == "http.request":
                    received += len(message.get("body", b""))
                    reserved = self._reserve(received, reserved)
            except TimeoutError as exc:
                self._on_reject("body_timeout")
                raise _too_slow() from exc
            except _BodyRejectedError as exc:
                self._on_reject(exc.reason)
                raise
            complete = message["type"] != "http.request" or not message.get("more_body", False)
            return message

        async def lingering(message: Message) -> None:
            nonlocal early, reserved
            if message["type"] == "http.response.start" and not complete:
                early = True
                self._large_bytes -= reserved  # refused: nobody keeps what was received
                reserved = 0
                headers = [*message.get("headers", []), (b"connection", b"close")]
                message = {**message, "headers": headers}
            elif early and not message.get("more_body", False):
                await send({**message, "more_body": True})
                await self._discard(receive)
                message = {"type": "http.response.body", "body": b"", "more_body": False}
            await send(message)

        try:
            await self._app(scope, counted, lingering)
        finally:
            self._large_bytes -= reserved

    async def _discard(self, receive: Receive) -> None:
        """Receive the rest of a refused body, within limits, without keeping it.

        Closing the connection while the client still sends resets it, and most clients then
        report a broken connection instead of the answer that is already on its way.
        """
        left = 2 * self._max_bytes
        try:
            async with asyncio.timeout(min(self._timeout, _LINGER_SECONDS)):
                while left > 0:
                    message = await receive()
                    if message["type"] != "http.request" or not message.get("more_body", False):
                        return
                    left -= len(message.get("body", b""))
        except TimeoutError:
            return

    async def _reject(
        self, receive: Receive, send: Send, error: _BodyRejectedError, *, linger: bool = True
    ) -> None:
        body = json.dumps({"detail": error.detail}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": error.status_code,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    # The rest of the body is unread: the connection cannot be reused.
                    (b"connection", b"close"),
                ],
            }
        )
        if linger:
            await send({"type": "http.response.body", "body": body, "more_body": True})
            await self._discard(receive)
            body = b""
        await send({"type": "http.response.body", "body": body})


async def read_body(request: Request) -> bytes:
    """The body of a request to one of the ``streamed_paths``.

    One buffer: a client that sends few bytes at a time must not cost a list entry for each.
    """
    body = bytearray()
    try:
        async for chunk in request.stream():
            body += chunk
    except ClientDisconnect as exc:
        raise HTTPException(CLIENT_CLOSED_REQUEST, "The client went away.") from exc
    return bytes(body)


async def client_gone(request: Request) -> None:
    """Return when the client has closed the connection. Only after the body was read."""
    while (await request.receive())["type"] != "http.disconnect":
        pass


class TokenBuckets:
    """Token bucket per key: ``per_minute`` sustained, with a burst of the same size."""

    def __init__(
        self,
        per_minute: int,
        *,
        max_keys: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._capacity = float(per_minute)
        self._rate = per_minute / 60.0
        self._max_keys = max_keys
        self._clock = clock
        # key -> (tokens, updated_at), least recently used first. Dropping a key resets it
        # to a full bucket, so the bound must stay far above the number of live tenants.
        self._buckets: OrderedDict[Hashable, tuple[float, float]] = OrderedDict()

    def _tokens(self, key: Hashable, now: float) -> float:
        tokens, updated = self._buckets.get(key, (self._capacity, now))
        return min(self._capacity, tokens + (now - updated) * self._rate)

    def retry_after(self, key: Hashable) -> float:
        """Seconds until one token is available; 0 when one is available now."""
        if self._capacity <= 0:
            return 0.0
        missing = 1.0 - self._tokens(key, self._clock())
        return max(0.0, missing / self._rate)

    def take(self, key: Hashable) -> float:
        """Consume one token. Returns 0 on success, else the seconds to wait."""
        if self._capacity <= 0:
            return 0.0
        now = self._clock()
        tokens = self._tokens(key, now)
        allowed = tokens >= 1.0
        self._buckets[key] = (tokens - 1.0 if allowed else tokens, now)
        self._buckets.move_to_end(key)
        while len(self._buckets) > self._max_keys:
            self._buckets.popitem(last=False)
        return 0.0 if allowed else (1.0 - tokens) / self._rate


def per_process(limit: int, processes: int) -> int:
    """Share of a deployment-wide limit; 0 stays "no limit", anything else is at least 1."""
    return max(1, limit // processes) if limit > 0 else 0


def too_many_requests(detail: str, retry_after: float) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail=detail,
        headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
    )


class RequestLimiter:
    """Per-tenant request rates, per-tenant query concurrency, and auth-failure throttling."""

    _KNOWN_KEYS_MAX = 10_000

    def __init__(self, settings: Settings, *, clock: Callable[[], float] = time.monotonic) -> None:

        def share(limit: int) -> int:
            return per_process(limit, settings.api_replicas)

        self._query = TokenBuckets(share(settings.rate_limit_query_per_minute), clock=clock)
        self._ingest = TokenBuckets(share(settings.rate_limit_ingest_per_minute), clock=clock)
        self._other = TokenBuckets(share(settings.rate_limit_other_per_minute), clock=clock)
        self._auth_failures = TokenBuckets(
            share(settings.rate_limit_auth_failures_per_minute), clock=clock
        )
        self._denied = TokenBuckets(
            share(settings.rate_limit_auth_failures_per_minute), clock=clock
        )
        self._max_concurrent = share(settings.max_concurrent_queries_per_tenant)
        self._in_flight: dict[UUID, int] = {}
        # Digests of keys that recently authenticated. Clients can share an address (NAT,
        # or a proxy whose forwarded header is not trusted): a stranger's failures must
        # not lock out a working key. Such keys are still fully verified on every request.
        self._known_keys: OrderedDict[bytes, None] = OrderedDict()

    def check_tenant(self, tenant_id: UUID, scope: ApiScope) -> None:
        """Charge one request to the tenant or raise 429."""
        bucket = {ApiScope.QUERY: self._query, ApiScope.INGEST: self._ingest}.get(
            scope, self._other
        )
        wait = bucket.take(tenant_id)
        if wait > 0:
            raise too_many_requests("Rate limit exceeded; retry later.", wait)

    def check_denied(self, tenant_id: UUID) -> None:
        """Count a request whose key lacks the scope, or raise 429.

        Each of them costs a database lookup. They have a limit of their own: a key that may
        only read must not use up what the tenant's other keys need.
        """
        wait = self._denied.take(tenant_id)
        if wait > 0:
            raise too_many_requests("Rate limit exceeded; retry later.", wait)

    def auth_block_seconds(self, address: str, token: str) -> float:
        """Seconds this address must wait before another unknown key is even looked up."""
        if self._digest(token) in self._known_keys:
            return 0.0
        return self._auth_failures.retry_after(address)

    def record_auth_failure(self, address: str, token: str) -> None:
        self._known_keys.pop(self._digest(token), None)
        self._auth_failures.take(address)

    def record_auth_success(self, token: str) -> None:
        digest = self._digest(token)
        self._known_keys[digest] = None
        self._known_keys.move_to_end(digest)
        while len(self._known_keys) > self._KNOWN_KEYS_MAX:
            self._known_keys.popitem(last=False)

    @staticmethod
    def _digest(token: str) -> bytes:
        return hashlib.sha256(token.encode("utf-8", "surrogatepass")).digest()

    @asynccontextmanager
    async def query_slot(self, tenant_id: UUID | None) -> AsyncIterator[None]:
        """Hold one of the tenant's concurrent-query slots, or raise 429."""
        if tenant_id is None or self._max_concurrent <= 0:
            yield
            return
        current = self._in_flight.get(tenant_id, 0)
        if current >= self._max_concurrent:
            raise too_many_requests("Too many concurrent queries; retry later.", 1.0)
        self._in_flight[tenant_id] = current + 1
        try:
            yield
        finally:
            remaining = self._in_flight[tenant_id] - 1
            if remaining:
                self._in_flight[tenant_id] = remaining
            else:
                del self._in_flight[tenant_id]


__all__ = [
    "RequestBodyLimitMiddleware",
    "RequestLimiter",
    "TokenBuckets",
    "client_gone",
    "per_process",
    "read_body",
    "too_many_requests",
]
