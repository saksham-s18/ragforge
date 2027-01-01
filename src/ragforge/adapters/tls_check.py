"""Connects to every external service with TLS, exactly as RAGForge does, and reads its certificate.

Only the handshake: nothing is sent afterwards, so it needs no credentials and costs nothing.
"""

import os
import socket
import ssl
import struct
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, cast
from urllib.parse import urlsplit

import httpx
from sqlalchemy.engine import make_url

from ragforge.adapters.kafka import KafkaSecurity
from ragforge.adapters.postgres.engine import postgres_ssl
from ragforge.core.config import Settings, unwrap_secret

_POSTGRES_TLS_REQUEST = struct.pack("!II", 8, 80877103)
_LLM_ADDRESSES = {
    "groq": ("GROQ_BASE_URL", "https://api.groq.com"),
    "openai": ("OPENAI_BASE_URL", "https://api.openai.com"),
}


@dataclass(frozen=True)
class Endpoint:
    name: str
    host: str
    port: int
    # Builds what the client of this service would use; None: it connects without TLS.
    context: Callable[[], ssl.SSLContext | None]
    postgres: bool = False


@dataclass(frozen=True)
class TlsResult:
    name: str
    address: str
    status: Literal["ok", "warning", "error"]
    message: str
    days_left: int | None = None


def _postgres(settings: Settings) -> Endpoint | None:
    raw = unwrap_secret(settings.database_url)
    if raw is None:
        return None
    url = make_url(raw)
    named: Any = settings.database_ssl_mode or url.query.get("sslmode") or url.query.get("ssl")

    def context() -> ssl.SSLContext | None:
        found = postgres_ssl(named, settings.database_ssl_root_cert)
        # "require" encrypts without knowing with whom.
        return found if isinstance(found, ssl.SSLContext) and found.verify_mode else None

    return Endpoint("postgres", url.host or "localhost", url.port or 5432, context, postgres=True)


def _http(name: str, address: str) -> Endpoint:
    url = urlsplit(address)
    encrypted = url.scheme == "https"
    return Endpoint(
        name,
        url.hostname or "",
        url.port or (443 if encrypted else 80),
        lambda: httpx.create_ssl_context() if encrypted else None,
    )


def endpoints(settings: Settings) -> list[Endpoint]:
    """The services these settings name."""
    found = [endpoint for endpoint in (_postgres(settings),) if endpoint is not None]
    qdrant = _http("qdrant", settings.qdrant_url)
    if not urlsplit(settings.qdrant_url).port:
        qdrant = Endpoint("qdrant", qdrant.host, 6333, qdrant.context)
    found.append(qdrant)

    def kafka() -> ssl.SSLContext | None:
        if settings.kafka_security_protocol not in ("SSL", "SASL_SSL"):
            return None
        client = KafkaSecurity(protocol="SSL", ca_file=settings.kafka_ssl_ca_file).client_kwargs()
        return cast(ssl.SSLContext, client["ssl_context"])

    for server in settings.kafka_bootstrap_servers.split(","):
        host, _, port = server.strip().rpartition(":")
        found.append(Endpoint("kafka", host, int(port), kafka))
    for provider in (settings.llm_provider, settings.llm_fallback_provider or ""):
        known = _LLM_ADDRESSES.get(provider.strip().lower())
        if known is not None:
            address = os.environ.get(known[0]) or known[1]
            found.append(_http(f"llm {provider.strip().lower()}", address))
    return found


def check(endpoint: Endpoint, *, warn_days: int = 14, timeout: float = 5.0) -> TlsResult:
    """One handshake with full verification."""
    address = f"{endpoint.host}:{endpoint.port}"

    def result(
        status: Literal["ok", "warning", "error"], message: str, days: int | None = None
    ) -> TlsResult:
        return TlsResult(endpoint.name, address, status, message, days)

    try:
        context = endpoint.context()
        if context is None:
            return result("error", "is used without a verified certificate")
        with socket.create_connection((endpoint.host, endpoint.port), timeout) as raw:
            if endpoint.postgres:
                raw.sendall(_POSTGRES_TLS_REQUEST)
                if raw.recv(1) != b"S":
                    return result("error", "the server does not offer TLS")
            name = endpoint.host
            with context.wrap_socket(raw, server_hostname=name) as connection:
                certificate: Any = connection.getpeercert() or {}
                version = connection.version()
    except ssl.SSLCertVerificationError as exc:
        return result("error", f"certificate refused: {exc.verify_message}")
    except OSError as exc:  # includes other TLS errors and timeouts
        return result("error", f"no TLS connection ({type(exc).__name__})")
    expires = datetime.fromtimestamp(ssl.cert_time_to_seconds(certificate["notAfter"]), UTC)
    days = (expires - datetime.now(UTC)).days
    issuer = {key: value for part in certificate["issuer"] for key, value in part}
    by = issuer.get("organizationName") or issuer.get("commonName") or "unknown"
    return result(
        "warning" if days < warn_days else "ok",
        f"{version}, issued by {by}, valid for {days} more days",
        days,
    )


__all__ = ["Endpoint", "TlsResult", "check", "endpoints"]
