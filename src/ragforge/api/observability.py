"""HTTP request metrics, request ids, response headers and Prometheus rendering."""

import logging
import time
from collections.abc import Callable, Iterable
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ragforge.core.context import OperationContext, operation_context, request_id_from
from ragforge.core.metrics import HTTP_LATENCY_BUCKETS, PipelineMetrics
from ragforge.domain.usage import LATENCY_BOUNDS, UsageCounters

logger = logging.getLogger("ragforge.access")

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


class RequestMetricsMiddleware:
    """Counts requests by route template, method and status, and sets security headers.

    Gives every request an id: the caller's ``X-Request-ID`` if it is a plain token, else a
    new one. It is returned in the response, stands in every log line of the request, and
    becomes the correlation id of the indexing work that the request starts.

    The label is the route *template* (never the raw path), so clients cannot create
    unbounded label values and no identifier reaches the metrics.
    """

    def __init__(self, app: ASGIApp, *, metrics: PipelineMetrics) -> None:
        self._app = app
        self._metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        started = time.perf_counter()
        given = next((v for k, v in scope["headers"] if k == b"x-request-id"), b"")
        context = OperationContext(request_id_from(given.decode("latin-1")))
        status = 500  # an exception escaping the application becomes a 500

        async def tracked_send(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = list(message.get("headers", []))
                headers.append((b"x-content-type-options", b"nosniff"))
                headers.append((b"cache-control", b"no-store"))
                headers.append((b"x-request-id", context.request_id.encode()))
                message = {**message, "headers": headers}
            await send(message)

        with operation_context(context):
            try:
                await self._app(scope, receive, tracked_send)
            finally:
                route = getattr(scope.get("route"), "path", None) or "unmatched"
                method = scope["method"] if scope["method"] in _METHODS else "OTHER"
                seconds = time.perf_counter() - started
                self._metrics.observe_http_request(route, method, status, seconds)
                if context.tenant_id is not None:
                    self._finish(context, route, method, status, seconds)

    def _finish(
        self, context: OperationContext, route: str, method: str, status: int, seconds: float
    ) -> None:
        """Usage and access log of an authenticated request."""
        self._metrics.observe_operation(
            _operation(route, method), seconds, outcome=_outcome(status)
        )
        logger.log(
            logging.WARNING if status >= 500 else logging.INFO,
            "%s %s status=%d ms=%.0f tenant=%s key_id=%s",
            method,
            route,
            status,
            seconds * 1000,
            context.tenant_id,
            context.key_id or "none",
        )


def _operation(route: str, method: str) -> str:
    """Name of a request in the usage statistics; routes that nobody named are reads."""
    if route.endswith("/query"):
        return "query"
    if route.endswith("/preview"):
        return "preview"
    if "/usage" in route:
        return "usage"
    if method == "DELETE":
        return "delete"
    if "replay" in route:
        return "replay"
    if "/ingest" in route and method == "POST":
        return "ingest"
    return "read"


def _outcome(status: int) -> str:
    if status < 400:
        return "ok"
    if status == 429:
        return "throttled"
    return "rejected" if status < 500 else "error"


_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"})

_LATENCY_FIELDS = (
    "processing_latency",
    "embedding_latency",
    "qdrant_upsert_latency",
    "rerank_latency",
    "extraction_latency",
)
# Counters by one label with a fixed set of values.
_LABELLED = {
    "api_auth_failures_total": "reason",
    "extractions_total": "outcome",
    "uploads_rejected_total": "reason",
    "llm_fallback_total": "outcome",
    "llm_budget_refused_total": "scope",
}


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _line(name: str, value: float, labels: dict[str, str] | None = None) -> str:
    text = ",".join(f'{k}="{_escape(v)}"' for k, v in (labels or {}).items())
    return f"{name}{{{text}}} {value}" if text else f"{name} {value}"


def _render_operations(
    operations: dict[tuple[str, str, str, str], UsageCounters],
    family: Callable[[str, str, Iterable[str]], None],
) -> None:
    """Stages and requests of all tenants together; never labelled by tenant or key."""
    outcomes: dict[tuple[str, str], int] = {}
    latency: dict[str, UsageCounters] = {}
    models: dict[tuple[str, str], UsageCounters] = {}
    calls: dict[tuple[str, str, str], int] = {}
    for (operation, outcome, provider, model), counters in sorted(operations.items()):
        outcomes[operation, outcome] = outcomes.get((operation, outcome), 0) + counters.count
        latency.setdefault(operation, UsageCounters()).add(counters)
        if model:
            models.setdefault((provider, model), UsageCounters()).add(counters)
            call = (provider, model, outcome)
            calls[call] = calls.get(call, 0) + counters.count
    name = "ragforge_operations_total"
    family(
        name,
        "counter",
        [
            _line(name, count, {"operation": operation, "outcome": outcome})
            for (operation, outcome), count in outcomes.items()
        ],
    )
    name = "ragforge_model_calls_total"
    family(
        name,
        "counter",
        [
            _line(name, count, {"provider": provider, "model": model, "outcome": outcome})
            for (provider, model, outcome), count in calls.items()
        ],
    )
    name = "ragforge_operation_duration_seconds"
    lines: list[str] = []
    for operation, counters in latency.items():
        cumulative = 0
        bounds = (*map(str, LATENCY_BOUNDS), "+Inf")
        for bound, count in zip(bounds, counters.latency_buckets, strict=True):
            cumulative += count
            lines.append(_line(f"{name}_bucket", cumulative, {"operation": operation, "le": bound}))
        total = round(counters.latency_seconds, 6)
        lines.append(_line(f"{name}_sum", total, {"operation": operation}))
        lines.append(_line(f"{name}_count", counters.count, {"operation": operation}))
    family(name, "histogram", lines)
    values: dict[str, Callable[[UsageCounters], float]] = {
        "ragforge_model_input_tokens_total": lambda c: c.input_tokens,
        "ragforge_model_output_tokens_total": lambda c: c.output_tokens,
        "ragforge_model_cost_usd_total": lambda c: round(c.cost_nano_usd / 1e9, 9),
        "ragforge_model_calls_without_price_total": lambda c: c.unpriced,
    }
    for name, value in values.items():
        family(
            name,
            "counter",
            [
                _line(name, value(c), {"provider": provider, "model": model})
                for (provider, model), c in models.items()
            ],
        )


def render_prometheus(
    metrics: PipelineMetrics,
    backlog: dict[str, Any] | None,
    resources: dict[str, float] | None = None,
) -> str:
    """Prometheus text of the process metrics, the PostgreSQL backlog and other gauges."""
    snapshot = metrics.snapshot()
    out: list[str] = []

    def family(name: str, kind: str, lines: Iterable[str]) -> None:
        out.append(f"# TYPE {name} {kind}")
        out.extend(lines)

    for key, value in snapshot.items():
        name = f"ragforge_{key}"
        if key in _LATENCY_FIELDS:
            family(
                f"{name}_seconds",
                "summary",
                [
                    _line(f"{name}_seconds_sum", value["total_seconds"]),
                    _line(f"{name}_seconds_count", value["count"]),
                ],
            )
        elif key in _LABELLED:
            label = _LABELLED[key]
            family(name, "counter", [_line(name, n, {label: v}) for v, n in value.items()])
        elif isinstance(value, bool):
            family(name, "gauge", [_line(name, int(value))])
        elif isinstance(value, int | float):
            family(name, "counter" if key.endswith("_total") else "gauge", [_line(name, value)])

    requests = metrics.http_requests()
    name = "ragforge_http_requests_total"
    family(
        name,
        "counter",
        (
            _line(name, count, {"route": route, "method": method, "status": str(status)})
            for (route, method, status), count in sorted(requests.counts.items())
        ),
    )
    name = "ragforge_http_request_duration_seconds"
    lines: list[str] = []
    for route, histogram in sorted(requests.latency.items()):
        cumulative = 0
        for bound, count in zip(HTTP_LATENCY_BUCKETS, histogram.buckets, strict=True):
            cumulative += count
            lines.append(_line(f"{name}_bucket", cumulative, {"route": route, "le": str(bound)}))
        lines.append(_line(f"{name}_bucket", histogram.count, {"route": route, "le": "+Inf"}))
        lines.append(_line(f"{name}_sum", round(histogram.total_seconds, 6), {"route": route}))
        lines.append(_line(f"{name}_count", histogram.count, {"route": route}))
    family(name, "histogram", lines)

    _render_operations(metrics.operations(), family)

    # Absent gauges would look like "no backlog" to an alert, so state scrape success.
    up = "ragforge_backlog_scrape_success"
    family(up, "gauge", [_line(up, int(backlog is not None))])
    for key, value in (backlog or {}).items():
        family(f"ragforge_{key}", "gauge", [_line(f"ragforge_{key}", value)])
    for key, value in (resources or {}).items():
        name = f"ragforge_{key}"
        family(name, "counter" if key.endswith("_total") else "gauge", [_line(name, value)])
    return "\n".join(out) + "\n"


__all__ = ["PROMETHEUS_CONTENT_TYPE", "RequestMetricsMiddleware", "render_prometheus"]
