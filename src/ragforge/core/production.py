"""Production configuration rules: what a staging/production process refuses to start with.

``production_config_issues`` is pure (no I/O), so the same rules serve startup, the
``ragforge config check`` command and CI. Messages name the setting and the problem, never
a configured value.
"""

import logging
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

from sqlalchemy.engine import make_url

from ragforge.core.config import Settings, is_production_like, unwrap_secret
from ragforge.domain.exceptions import ConfigurationError

logger = logging.getLogger(__name__)

ProcessRole = Literal["api", "publisher", "indexer", "operator"]
ROLES: tuple[ProcessRole, ...] = ("api", "publisher", "indexer", "operator")

_VERIFIED_TLS = ("verify-ca", "verify-full")
_MIN_SECRET_LENGTH = 16
_OCR_MEMORY_MB = 1024
_GUESSABLE_SECRETS = frozenset(
    {"", "postgres", "password", "admin", "root", "secret", "changeme", "change-me", "ragforge"}
)


@dataclass(frozen=True)
class ConfigIssue:
    setting: str
    message: str
    severity: Literal["error", "warning"] = "error"

    def __str__(self) -> str:
        return f"{self.setting}: {self.message}"


def _guessable(secret: str | None) -> bool:
    return (secret or "").strip().lower() in _GUESSABLE_SECRETS


def _database_issues(settings: Settings, role: ProcessRole) -> list[ConfigIssue]:
    raw = unwrap_secret(settings.database_url)
    if raw is None:
        # The API may run on static keys during their deprecated transition; every other
        # process is useless without PostgreSQL.
        if role == "api" and settings.allow_static_api_keys and settings.tenant_api_keys:
            return []
        return [ConfigIssue("RAGFORGE_DATABASE_URL", "is required")]
    issues = []
    try:
        url = make_url(raw)
    except Exception:  # noqa: BLE001 - the parser's message can quote the URL
        return [ConfigIssue("RAGFORGE_DATABASE_URL", "is not a valid database URL")]
    if _guessable(url.password):
        issues.append(ConfigIssue("RAGFORGE_DATABASE_URL", "has an empty or default password"))
    if url.username == "postgres":
        issues.append(
            ConfigIssue(
                "RAGFORGE_DATABASE_URL",
                "connects as the superuser role; use the least-privilege application role",
                "warning",
            )
        )
    mode = settings.database_ssl_mode or url.query.get("sslmode") or url.query.get("ssl")
    if mode not in _VERIFIED_TLS and not settings.allow_insecure_transport:
        issues.append(
            ConfigIssue("RAGFORGE_DATABASE_SSL_MODE", "must be verify-full (or verify-ca)")
        )
    return issues


def _qdrant_issues(settings: Settings) -> list[ConfigIssue]:
    issues = []
    if urlsplit(settings.qdrant_url).scheme != "https" and not settings.allow_insecure_transport:
        issues.append(ConfigIssue("RAGFORGE_QDRANT_URL", "must use https"))
    key = unwrap_secret(settings.qdrant_api_key)
    if key is None or len(key) < _MIN_SECRET_LENGTH or _guessable(key):
        # Qdrant without a key serves every tenant's vectors to anyone who can connect,
        # so the private-network exception does not cover it.
        issues.append(ConfigIssue("RAGFORGE_QDRANT_API_KEY", "is missing or too short"))
    return issues


def _kafka_issues(settings: Settings) -> list[ConfigIssue]:
    issues = []
    encrypted = settings.kafka_security_protocol in ("SSL", "SASL_SSL")
    if not encrypted and not settings.allow_insecure_transport:
        issues.append(ConfigIssue("RAGFORGE_KAFKA_SECURITY_PROTOCOL", "must be SASL_SSL or SSL"))
    if settings.kafka_auto_create_topics and settings.kafka_replication_factor == 1:
        issues.append(
            ConfigIssue(
                "RAGFORGE_KAFKA_REPLICATION_FACTOR",
                "is 1: topics created by RAGForge do not survive the loss of a broker",
                "warning",
            )
        )
    return issues


def _embedding_issues(settings: Settings) -> list[ConfigIssue]:
    if settings.embedding_provider == "deterministic":
        return [
            ConfigIssue(
                "RAGFORGE_EMBEDDING_PROVIDER",
                "is 'deterministic', a test double without semantic meaning",
            )
        ]
    return []


def _api_issues(settings: Settings) -> list[ConfigIssue]:
    issues = []
    provider = settings.llm_provider.strip().lower()
    key = settings.openai_api_key if provider == "openai" else settings.groq_api_key
    if unwrap_secret(key) is None:
        issues.append(
            ConfigIssue(f"{provider.upper()}_API_KEY", "is required by the primary LLM provider")
        )
    fallback = (settings.llm_fallback_provider or "").strip().lower()
    fallback_key = {"openai": settings.openai_api_key, "groq": settings.groq_api_key}
    if fallback in fallback_key and unwrap_secret(fallback_key[fallback]) is None:
        issues.append(
            ConfigIssue(
                f"{fallback.upper()}_API_KEY",
                "is unset, so there is no fallback LLM provider: provide it, or set "
                "RAGFORGE_LLM_FALLBACK_PROVIDER to an empty value",
                "warning",
            )
        )
    if fallback and settings.llm_timeout >= settings.query_timeout_seconds:
        issues.append(
            ConfigIssue(
                "RAGFORGE_LLM_TIMEOUT",
                "is not below RAGFORGE_QUERY_TIMEOUT_SECONDS: when the primary provider hangs, "
                "queries end before the fallback is asked",
                "warning",
            )
        )
    if settings.uploads_enabled and settings.ocr_enabled:
        if settings.extraction_max_memory_mb < _OCR_MEMORY_MB:
            issues.append(
                ConfigIssue(
                    "RAGFORGE_EXTRACTION_MAX_MEMORY_MB",
                    f"is too small for text recognition, which needs about {_OCR_MEMORY_MB}",
                    "warning",
                )
            )
    if settings.reranking_enabled and settings.reranker_provider == "deterministic":
        issues.append(
            ConfigIssue(
                "RAGFORGE_RERANKER_PROVIDER",
                "is 'deterministic', which orders by word overlap and lowered ranking quality "
                "in every evaluation; use 'cross_encoder' or disable reranking",
                "warning",
            )
        )
    if not settings.llm_daily_budget_usd:
        issues.append(
            ConfigIssue(
                "RAGFORGE_LLM_DAILY_BUDGET_USD",
                "is unset: nothing but the provider's own limit stops the cost of answers",
                "warning",
            )
        )
    if settings.llm_daily_budget_usd or settings.tenant_llm_daily_budget_usd:
        if not settings.usage_tracking_enabled:
            issues.append(
                ConfigIssue("RAGFORGE_USAGE_TRACKING_ENABLED", "is needed by the LLM budget")
            )
        if missing := settings.llm_models_without_price():
            issues.append(
                ConfigIssue(
                    "RAGFORGE_LLM_PRICES",
                    f"has no price for {', '.join(missing)}, which the LLM budget needs",
                )
            )
    if settings.metrics_token is None:
        issues.append(
            ConfigIssue("RAGFORGE_METRICS_TOKEN", "is unset: /metrics is disabled", "warning")
        )
    elif len(settings.metrics_token.get_secret_value()) < _MIN_SECRET_LENGTH:
        issues.append(ConfigIssue("RAGFORGE_METRICS_TOKEN", "is too short"))
    for name in (
        "rate_limit_query_per_minute",
        "rate_limit_ingest_per_minute",
        "rate_limit_other_per_minute",
        "rate_limit_auth_failures_per_minute",
        "max_concurrent_queries_per_tenant",
        "tenant_max_documents",
        "tenant_max_collections",
        "tenant_max_pending_events",
    ):
        if getattr(settings, name) == 0:
            issues.append(ConfigIssue(f"RAGFORGE_{name.upper()}", "limit is disabled", "warning"))
    return issues


def production_config_issues(settings: Settings, role: ProcessRole) -> list[ConfigIssue]:
    """Problems with running ``role`` in production, whatever ``settings.env`` says."""
    issues = _database_issues(settings, role)
    if role in ("api", "indexer"):
        issues += _qdrant_issues(settings) + _embedding_issues(settings)
    if role in ("publisher", "indexer"):
        issues += _kafka_issues(settings)
    if role == "api":
        issues += _api_issues(settings)
    if settings.debug:
        issues.append(ConfigIssue("RAGFORGE_DEBUG", "must be false"))
    if settings.database_echo:
        issues.append(ConfigIssue("RAGFORGE_DATABASE_ECHO", "must be false: it logs row data"))
    if settings.log_level.strip().upper() == "DEBUG":
        issues.append(ConfigIssue("RAGFORGE_LOG_LEVEL", "must not be DEBUG"))
    if settings.allow_insecure_transport:
        issues.append(
            ConfigIssue(
                "RAGFORGE_ALLOW_INSECURE_TRANSPORT",
                "accepts unencrypted connections; every service must be on a private network",
                "warning",
            )
        )
    return issues


def require_production_config(settings: Settings, role: ProcessRole) -> None:
    """Abort startup of a staging/production process with an unsafe configuration.

    All problems are reported at once. Development and test are unaffected.
    """
    if not is_production_like(settings.env):
        return
    issues = production_config_issues(settings, role)
    for issue in issues:
        if issue.severity == "warning":
            logger.warning("Configuration warning (env=%s): %s", settings.env, issue)
    errors = [str(issue) for issue in issues if issue.severity == "error"]
    if errors:
        raise ConfigurationError(
            f"Refusing to start role '{role}' in env='{settings.env}': " + "; ".join(errors)
        )


__all__ = [
    "ROLES",
    "ConfigIssue",
    "ProcessRole",
    "production_config_issues",
    "require_production_config",
]
