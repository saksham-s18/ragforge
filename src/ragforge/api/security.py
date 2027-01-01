"""Tenant authentication and scope authorization for the HTTP delivery layer.

The ``X-API-Key`` header is the only source of tenant identity:

* **Managed keys** (``rfk_<key_id>_<secret>``) are verified against PostgreSQL by
  ``ApiCredentialService``: hash match, not revoked, not expired, tenant active, and the
  scope required by the endpoint.
* **Static keys** (deprecated ``RAGFORGE_TENANT_API_KEYS``) are accepted only where
  configuration allows them; they carry every scope and exist for migration only.

A tenant identifier supplied in a body or query string is at most a consistency check
against the authenticated tenant (403 on mismatch). Client-facing errors are generic;
the precise reason goes to logs, metrics and the audit trail, never the key itself.
"""

import hmac
import ipaddress
import logging
from uuid import UUID

from fastapi import HTTPException, Request, status

from ragforge.api.dependencies import get_metrics
from ragforge.api.limits import RequestLimiter, too_many_requests
from ragforge.core.api_keys import looks_like_managed_key
from ragforge.core.config import (
    Settings,
    api_auth_required,
    is_production_like,
    static_api_keys_enabled,
)
from ragforge.core.context import current_context
from ragforge.core.metrics import PipelineMetrics
from ragforge.domain.enums import ApiScope
from ragforge.domain.exceptions import (
    ApiKeyAuthenticationError,
    ApiKeyAuthorizationError,
    ConfigurationError,
    PersistenceError,
)
from ragforge.domain.models import AuthenticatedPrincipal
from ragforge.services.api_credentials import ApiCredentialService

logger = logging.getLogger(__name__)

API_KEY_HEADER = "X-API-Key"
MAX_API_KEY_HEADER_LENGTH = 512

_FORBIDDEN_DETAIL = "API key is not authorized for this tenant."
_SCOPE_DETAIL = "API key lacks the scope required for this operation."
_UNAVAILABLE_DETAIL = "Tenant API authentication is not configured."
_static_key_warned: set[str] = set()


def effective_settings(request: Request, settings: Settings) -> Settings:
    """Prefer the settings the app was created with over the global singleton."""
    app_settings = getattr(request.app.state, "settings", None)
    return app_settings if isinstance(app_settings, Settings) else settings


def validate_api_auth_configuration(settings: Settings) -> None:
    """Startup check: a production-like app must have a usable credential source.

    Raises ``ConfigurationError`` (aborting startup) instead of serving requests that
    could only ever be refused, and so that a misconfiguration is loud, not silent.
    """
    if not is_production_like(settings.env):
        return
    if settings.database_url is None and not static_api_keys_enabled(settings):
        raise ConfigurationError(
            "No API credential source configured: set RAGFORGE_DATABASE_URL and issue "
            "managed keys ('ragforge api-keys create'). Refusing to start in "
            f"env='{settings.env}'."
        )
    if static_api_keys_enabled(settings):
        logger.warning(
            "DEPRECATED static tenant API keys are enabled in env=%s; migrate to managed "
            "keys and unset RAGFORGE_TENANT_API_KEYS.",
            settings.env,
        )


def _metrics(request: Request) -> PipelineMetrics | None:
    try:
        return get_metrics(request=request)
    except Exception:  # metrics must never decide an auth outcome
        return None


def _reject(request: Request, status_code: int, detail: str, reason: str) -> HTTPException:
    metrics = _metrics(request)
    if metrics is not None:
        metrics.inc_auth_failure(reason)
    headers = {"WWW-Authenticate": API_KEY_HEADER} if status_code == 401 else None
    return HTTPException(status_code=status_code, detail=detail, headers=headers)


def request_limiter(request: Request) -> RequestLimiter | None:
    limiter = getattr(request.app.state, "request_limiter", None)
    return limiter if isinstance(limiter, RequestLimiter) else None


def _client_address(request: Request) -> str:
    """Address failures are counted under. IPv6 clients own a /64, so it counts as one."""
    host = request.client.host if request.client is not None else "unknown"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            return str(address.ipv4_mapped)
        return str(ipaddress.ip_network((address, 64), strict=False))
    return host


def _authenticate_static(
    request: Request, settings: Settings, token: str
) -> AuthenticatedPrincipal:
    presented = token.encode("utf-8")
    matched: str | None = None
    for tenant, secret in settings.tenant_api_keys.items():
        # Every entry is compared and the loop never short-circuits.
        if hmac.compare_digest(presented, secret.get_secret_value().encode("utf-8")):
            matched = tenant
    if matched is None:
        logger.warning("Rejected request: API key does not match any credential.")
        raise _reject(request, status.HTTP_403_FORBIDDEN, _FORBIDDEN_DETAIL, "unknown_key")
    if matched not in _static_key_warned:
        _static_key_warned.add(matched)
        logger.warning(
            "DEPRECATED static API key used for tenant_id=%s; issue a managed key.", matched
        )
    metrics = _metrics(request)
    if metrics is not None:
        metrics.inc_auth_success(static_key=True)
    return AuthenticatedPrincipal(
        tenant_id=UUID(matched), scopes=frozenset(ApiScope), source="static"
    )


def _identified(
    principal: AuthenticatedPrincipal | None, scope: ApiScope
) -> AuthenticatedPrincipal | None:
    """Name the caller for the access log and usage statistics; access never depends on it."""
    context = current_context()
    if principal is not None and context is not None:
        context.tenant_id = principal.tenant_id
        context.key_id = principal.key_id or principal.source
        context.scope = scope.value
    return principal


async def authenticate_request(
    request: Request,
    settings: Settings,
    credentials: ApiCredentialService | None,
    scope: ApiScope,
) -> AuthenticatedPrincipal | None:
    """Authenticate the caller, require ``scope`` and charge the tenant's rate limit.

    Returns ``None`` only in unauthenticated local mode (development/test without any
    auth requirement and no key presented). A presented key is always verified.
    """
    limiter = request_limiter(request)
    token = request.headers.get(API_KEY_HEADER)
    if limiter is None or not token:
        return _identified(await _authenticate(request, settings, credentials, scope), scope)

    address = _client_address(request)
    wait = limiter.auth_block_seconds(address, token)
    if wait > 0:
        metrics = _metrics(request)
        if metrics is not None:
            metrics.inc_auth_failure("throttled")
        raise too_many_requests("Too many failed authentication attempts.", wait)
    try:
        principal = await _authenticate(request, settings, credentials, scope)
    except HTTPException as exc:
        # Only a rejected key counts; an unavailable credential store or a valid key
        # without the scope says nothing about guessing.
        if exc.status_code == status.HTTP_403_FORBIDDEN and exc.detail == _FORBIDDEN_DETAIL:
            limiter.record_auth_failure(address, token)
        denied = exc.__cause__
        if isinstance(denied, ApiKeyAuthorizationError) and denied.tenant_id is not None:
            limiter.check_denied(denied.tenant_id)
        raise
    if principal is not None:
        limiter.record_auth_success(token)
        _identified(principal, scope)  # before the limit, so that refusals are counted too
        limiter.check_tenant(principal.tenant_id, scope)
    return principal


async def _authenticate(
    request: Request,
    settings: Settings,
    credentials: ApiCredentialService | None,
    scope: ApiScope,
) -> AuthenticatedPrincipal | None:
    app_settings = effective_settings(request, settings)
    token = request.headers.get(API_KEY_HEADER)
    static_enabled = static_api_keys_enabled(app_settings)

    if not token:
        if not api_auth_required(app_settings):
            return None
        if is_production_like(app_settings.env) and credentials is None and not static_enabled:
            raise _reject(
                request, status.HTTP_503_SERVICE_UNAVAILABLE, _UNAVAILABLE_DETAIL, "unconfigured"
            )
        raise _reject(request, status.HTTP_401_UNAUTHORIZED, "Missing API key.", "missing")

    if len(token) > MAX_API_KEY_HEADER_LENGTH:
        raise _reject(request, status.HTTP_403_FORBIDDEN, _FORBIDDEN_DETAIL, "malformed")

    if looks_like_managed_key(token):
        if credentials is None:
            logger.error("Managed API key presented but no credential store is configured.")
            raise _reject(
                request, status.HTTP_503_SERVICE_UNAVAILABLE, _UNAVAILABLE_DETAIL, "unconfigured"
            )
        try:
            return await credentials.authenticate(token, scope)
        except ApiKeyAuthorizationError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN, detail=_SCOPE_DETAIL
            ) from exc
        except ApiKeyAuthenticationError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN, detail=_FORBIDDEN_DETAIL
            ) from exc
        except PersistenceError as exc:
            # Fail closed: an unreachable credential store never means "allow".
            logger.error(
                "Credential store unavailable during authentication: %s", type(exc).__name__
            )
            raise _reject(
                request,
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "Authentication is temporarily unavailable.",
                "store_unavailable",
            ) from exc

    if static_enabled:
        return _authenticate_static(request, app_settings, token)

    if is_production_like(app_settings.env) and credentials is None:
        raise _reject(
            request, status.HTTP_503_SERVICE_UNAVAILABLE, _UNAVAILABLE_DETAIL, "unconfigured"
        )
    logger.warning("Rejected request: API key does not match any credential.")
    raise _reject(request, status.HTTP_403_FORBIDDEN, _FORBIDDEN_DETAIL, "malformed")


async def resolve_request_tenant(
    request: Request,
    settings: Settings,
    credentials: ApiCredentialService | None,
    scope: ApiScope,
    requested_tenant_id: UUID | None,
) -> UUID | None:
    """Resolve the tenant a request acts for; the authenticated identity always wins.

    With a key, the result is the key's tenant, and an explicitly requested tenant that
    differs is rejected with 403 (never silently honoured). In unauthenticated local
    mode the requested tenant (possibly ``None``) is returned unchanged.
    """
    principal = await authenticate_request(request, settings, credentials, scope)
    if principal is None:
        return requested_tenant_id
    if requested_tenant_id is not None and requested_tenant_id != principal.tenant_id:
        logger.warning(
            "Rejected request: requested tenant differs from the API key tenant (key_id=%s).",
            principal.key_id or "static",
        )
        if credentials is not None:
            await credentials.record_tenant_mismatch(principal)
        raise _reject(request, status.HTTP_403_FORBIDDEN, _FORBIDDEN_DETAIL, "tenant_mismatch")
    return principal.tenant_id


__all__ = [
    "API_KEY_HEADER",
    "authenticate_request",
    "effective_settings",
    "request_limiter",
    "resolve_request_tenant",
    "validate_api_auth_configuration",
]
