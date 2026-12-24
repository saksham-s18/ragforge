"""Abuse protection for the HTTP layer: body limits, rate limits, concurrency limits.

Everything here is in-process state. With several API processes each one enforces the
configured limit on its own, so these limits bound what a tenant can do to one process;
a deployment-wide limit belongs to the reverse proxy or gateway in front of the API.
"""

import asyncio
import hashlib
import math
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Hashable
from contextlib import asynccontextmanager
from uuid import UUID

from fastapi import HTTPException, status
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ragforge.core.config import Settings
from ragforge.domain.enums import ApiScope


class _BodyRejectedError(Exception):
    def __init__(self, status_code: int, detail: bytes) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


# Bodies up to this size are always accepted (every query fits). Larger ones share a budget
# of this many maximum-size bodies per process.
_SMALL_BODY_BYTES = 64 * 1024
_LARGE_BODIES_IN_MEMORY = 8


class RequestBodyLimitMiddleware:
    """Refuse oversized or never-ending request bodies before they reach a handler.

    ``Content-Length`` is only a hint (it may be absent or false), so received bytes are
    counted as well. The timeout covers receiving the body, not processing the request.

    Bodies are in memory before the caller is authenticated. A limit per body alone would
    let anonymous clients fill the memory with many large bodies at once, so large bodies
    also share a budget; beyond it they get 503 while small requests are still served.
    """

    def __init__(self, app: ASGIApp, *, max_bytes: int, timeout_seconds: float) -> None:
        self._app = app
        self._max_bytes = max_bytes
        self._timeout = timeout_seconds
        self._large_bytes = 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        for name, value in scope["headers"]:
            if name == b"content-length" and value.isdigit() and int(value) > self._max_bytes:
                await self._reject(send, 413, b"Request body is too large.")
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
                    received = len(body)
                    if received > self._max_bytes:
                        raise _BodyRejectedError(413, b"Request body is too large.")
                    if received > _SMALL_BODY_BYTES:
                        self._large_bytes += received - reserved
                        reserved = received
                        if self._large_bytes > _LARGE_BODIES_IN_MEMORY * self._max_bytes:
                            raise _BodyRejectedError(503, b"Too many large requests; retry later.")
                    if not message.get("more_body", False):
                        messages.append(
                            {"type": "http.request", "body": bytes(body), "more_body": False}
                        )
                        break
            body.clear()
        except TimeoutError:
            await self._reject(send, 408, b"Request body was not received in time.")
        except _BodyRejectedError as exc:
            await self._reject(send, exc.status_code, exc.detail)
        else:
            pending = iter(messages)

            async def replay() -> Message:
                message = next(pending, None)
                return message if message is not None else await receive()

            await self._app(scope, replay, send)
        finally:
            self._large_bytes -= reserved

    @staticmethod
    async def _reject(send: Send, status_code: int, detail: bytes) -> None:
        body = b'{"detail":"' + detail + b'"}'
        await send(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    # The rest of the body is unread: the connection cannot be reused.
                    (b"connection", b"close"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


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
        self._query = TokenBuckets(settings.rate_limit_query_per_minute, clock=clock)
        self._ingest = TokenBuckets(settings.rate_limit_ingest_per_minute, clock=clock)
        self._other = TokenBuckets(settings.rate_limit_other_per_minute, clock=clock)
        self._auth_failures = TokenBuckets(
            settings.rate_limit_auth_failures_per_minute, clock=clock
        )
        self._max_concurrent = settings.max_concurrent_queries_per_tenant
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
    "too_many_requests",
]
