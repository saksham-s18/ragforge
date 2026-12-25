"""HTTP request metrics, response hardening headers and Prometheus rendering."""

import time
from collections.abc import Iterable
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ragforge.core.metrics import HTTP_LATENCY_BUCKETS, PipelineMetrics

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


class RequestMetricsMiddleware:
    """Counts requests by route template, method and status, and sets security headers.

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
        status = 500  # an exception escaping the application becomes a 500

        async def tracked_send(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = list(message.get("headers", []))
                headers.append((b"x-content-type-options", b"nosniff"))
                headers.append((b"cache-control", b"no-store"))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self._app(scope, receive, tracked_send)
        finally:
            route = getattr(scope.get("route"), "path", None) or "unmatched"
            method = scope["method"] if scope["method"] in _METHODS else "OTHER"
            self._metrics.observe_http_request(route, method, status, time.perf_counter() - started)


_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"})

_LATENCY_FIELDS = (
    "processing_latency",
    "embedding_latency",
    "qdrant_upsert_latency",
    "rerank_latency",
    "extraction_latency",
)
# Counters by one label with a fixed set of values.
_LABELLED = {"api_auth_failures_total": "reason", "extractions_total": "outcome"}


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _line(name: str, value: float, labels: dict[str, str] | None = None) -> str:
    text = ",".join(f'{k}="{_escape(v)}"' for k, v in (labels or {}).items())
    return f"{name}{{{text}}} {value}" if text else f"{name} {value}"


def render_prometheus(metrics: PipelineMetrics, backlog: dict[str, Any] | None) -> str:
    """Prometheus text exposition of the process metrics and the PostgreSQL backlog."""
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

    # Absent gauges would look like "no backlog" to an alert, so state scrape success.
    up = "ragforge_backlog_scrape_success"
    family(up, "gauge", [_line(up, int(backlog is not None))])
    for key, value in (backlog or {}).items():
        family(f"ragforge_{key}", "gauge", [_line(f"ragforge_{key}", value)])
    return "\n".join(out) + "\n"


__all__ = ["PROMETHEUS_CONTENT_TYPE", "RequestMetricsMiddleware", "render_prometheus"]
