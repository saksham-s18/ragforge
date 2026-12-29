"""API credential lifecycle (create / rotate / revoke) and request authentication.

PostgreSQL is the only authority: there is no cache, so a committed revocation takes
effect for every authentication that starts after it. Plaintext keys exist only in the
return value of ``create``/``rotate`` (as ``SecretStr``) and in the caller's request
header; they are never stored, logged or audited.
"""

import logging
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from pydantic import SecretStr

from ragforge.core.api_keys import (
    HASH_ALGORITHM,
    generate_api_key,
    hash_api_key,
    is_valid_key_id,
    parse_api_key,
    verify_api_key,
)
from ragforge.core.metrics import PipelineMetrics
from ragforge.domain.enums import ApiCredentialEventType, ApiCredentialStatus, ApiScope
from ragforge.domain.exceptions import (
    ApiCredentialConflictError,
    ApiCredentialNotFoundError,
    ApiCredentialStateError,
    ApiKeyAuthenticationError,
    ApiKeyAuthorizationError,
)
from ragforge.domain.models import ApiCredentialRecord, AuthenticatedPrincipal, IssuedApiKey
from ragforge.ports.persistence import BaseUnitOfWork

logger = logging.getLogger(__name__)
audit_logger = logging.getLogger("ragforge.audit")

MAX_ROTATION_OVERLAP = timedelta(days=30)
MAX_KEY_LIFETIME = timedelta(days=730)
_INSERT_ATTEMPTS = 3


class _FailureAuditThrottle:
    """Bounds audit-table writes caused by repeated failures for the same key.

    Key ids are not secret, so without a bound anyone who learns one could force a
    database write per request. Logs and metrics still count every failure.
    """

    def __init__(self, window_seconds: float = 60.0, max_entries: int = 10_000) -> None:
        self._window = window_seconds
        self._max = max_entries
        self._seen: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()

    def should_record(self, key_id: str, event: ApiCredentialEventType) -> bool:
        now = time.monotonic()
        with self._lock:
            last = self._seen.get((key_id, event.value))
            if last is not None and now - last < self._window:
                return False
            if len(self._seen) >= self._max:
                cutoff = now - self._window
                self._seen = {k: v for k, v in self._seen.items() if v >= cutoff}
                if len(self._seen) >= self._max:
                    self._seen.clear()
            self._seen[(key_id, event.value)] = now
            return True


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _audit_log(
    event: ApiCredentialEventType, record: ApiCredentialRecord, actor: str | None
) -> None:
    audit_logger.info(
        "api_credential event=%s tenant_id=%s key_id=%s credential_id=%s actor=%s",
        event.value,
        record.tenant_id,
        record.key_id,
        record.id,
        actor or "-",
    )


class ApiCredentialService:
    """Creates, rotates, revokes and verifies tenant API credentials."""

    def __init__(
        self,
        uow_factory: Callable[[], BaseUnitOfWork],
        *,
        metrics: PipelineMetrics | None = None,
        clock: Callable[[], datetime] = _utcnow,
        key_generator: Callable[[], tuple[str, str]] = generate_api_key,
        last_used_interval_seconds: int = 60,
        failure_audit_window_seconds: float = 60.0,
    ) -> None:
        self._uow_factory = uow_factory
        self._metrics = metrics
        self._clock = clock
        self._key_generator = key_generator
        self._last_used_interval = last_used_interval_seconds
        self._throttle = _FailureAuditThrottle(failure_audit_window_seconds)

    # ------------------------------------------------------------------ management

    async def create(
        self,
        *,
        tenant_id: UUID,
        name: str,
        scopes: Iterable[ApiScope | str],
        actor: str,
        expires_at: datetime | None = None,
    ) -> IssuedApiKey:
        """Issue a new key. The returned plaintext is the only copy that will ever exist."""
        clean_name = self._validate_name(name)
        scope_set = self._validate_scopes(scopes)
        now = self._clock()
        self._validate_expiry(expires_at, now)

        for attempt in range(1, _INSERT_ATTEMPTS + 1):
            try:
                async with self._uow_factory() as uow:
                    if not await uow.credentials.tenant_exists(tenant_id):
                        raise ApiCredentialNotFoundError("Tenant not found.")
                    issued = await self._insert(
                        uow,
                        tenant_id=tenant_id,
                        name=clean_name,
                        scopes=scope_set,
                        actor=actor,
                        now=now,
                        expires_at=expires_at,
                        rotated_from=None,
                    )
                    await uow.commit()
                _audit_log(ApiCredentialEventType.CREATED, issued.credential, actor)
                return issued
            except ApiCredentialConflictError:
                if attempt == _INSERT_ATTEMPTS:
                    raise
                logger.warning(
                    "API key id collision on create; regenerating (attempt %d).", attempt
                )
        raise AssertionError("unreachable")  # pragma: no cover

    async def list(
        self, tenant_id: UUID, *, include_revoked: bool = False
    ) -> list[ApiCredentialRecord]:
        async with self._uow_factory() as uow:
            records = await uow.credentials.list_for_tenant(
                tenant_id, include_revoked=include_revoked
            )
            await uow.commit()
        return records

    async def revoke(
        self, *, tenant_id: UUID, key_id: str, actor: str, reason: str | None = None
    ) -> ApiCredentialRecord:
        """Revoke immediately. Idempotent: revoking a revoked key changes nothing."""
        self._require_key_id(key_id)
        now = self._clock()
        async with self._uow_factory() as uow:
            record = await uow.credentials.get(tenant_id, key_id, for_update=True)
            if record is None:
                raise ApiCredentialNotFoundError("Credential not found for tenant.")
            if record.status == ApiCredentialStatus.ACTIVE:
                await uow.credentials.revoke(record.id, revoked_at=now, reason=reason)
                await self._event(
                    uow, ApiCredentialEventType.REVOKED, record, actor, {"reason": reason}
                )
                changed = True
            else:
                changed = False
            refreshed = await uow.credentials.get(tenant_id, key_id)
            await uow.commit()
        assert refreshed is not None
        if changed:
            _audit_log(ApiCredentialEventType.REVOKED, refreshed, actor)
        return refreshed

    async def rotate(
        self,
        *,
        tenant_id: UUID,
        key_id: str,
        actor: str,
        overlap: timedelta = timedelta(hours=24),
        expires_at: datetime | None = None,
    ) -> IssuedApiKey:
        """Issue a successor with the same tenant and scopes; retire the old key.

        The old key keeps working for ``overlap`` (its expiry is moved forward to
        ``now + overlap`` unless it already expires sooner) so clients can switch without
        downtime. ``overlap == 0`` revokes the old key immediately. Call
        ``complete_rotation`` to retire the old key before the overlap ends.
        """
        self._require_key_id(key_id)
        if overlap < timedelta(0) or overlap > MAX_ROTATION_OVERLAP:
            raise ApiCredentialStateError(
                f"Rotation overlap must be between 0 and {MAX_ROTATION_OVERLAP.days} days."
            )
        now = self._clock()
        if expires_at is not None:
            self._validate_expiry(expires_at, now)

        for attempt in range(1, _INSERT_ATTEMPTS + 1):
            try:
                async with self._uow_factory() as uow:
                    old = await uow.credentials.get(tenant_id, key_id, for_update=True)
                    if old is None:
                        raise ApiCredentialNotFoundError("Credential not found for tenant.")
                    if old.effective_status(now) != "active":
                        raise ApiCredentialStateError(
                            f"Only active credentials can be rotated (status: "
                            f"{old.effective_status(now)})."
                        )
                    if await uow.credentials.get_active_successor(old.id) is not None:
                        raise ApiCredentialStateError(
                            "Credential already has an active successor; complete or revoke "
                            "that rotation first."
                        )
                    new_expiry = expires_at
                    if new_expiry is None and old.expires_at is not None:
                        # Keep the same key lifetime policy as the credential being replaced.
                        new_expiry = now + (old.expires_at - old.created_at)
                    issued = await self._insert(
                        uow,
                        tenant_id=tenant_id,
                        name=old.name,
                        scopes=old.scopes,
                        actor=actor,
                        now=now,
                        expires_at=new_expiry,
                        rotated_from=old,
                    )
                    if overlap == timedelta(0):
                        await uow.credentials.revoke(old.id, revoked_at=now, reason="rotated")
                    else:
                        retire_at = now + overlap
                        if old.expires_at is None or old.expires_at > retire_at:
                            await uow.credentials.set_expiry(old.id, retire_at)
                    await self._event(
                        uow,
                        ApiCredentialEventType.ROTATED,
                        old,
                        actor,
                        {
                            "successor_key_id": issued.credential.key_id,
                            "overlap_seconds": int(overlap.total_seconds()),
                        },
                    )
                    await uow.commit()
                _audit_log(ApiCredentialEventType.ROTATED, old, actor)
                _audit_log(ApiCredentialEventType.CREATED, issued.credential, actor)
                return issued
            except ApiCredentialConflictError:
                if attempt == _INSERT_ATTEMPTS:
                    raise
                # Either a key id collision (regenerate) or a concurrent rotation, which
                # the next attempt detects as an existing successor.
                logger.warning(
                    "Credential conflict during rotation; retrying (attempt %d).", attempt
                )
        raise AssertionError("unreachable")  # pragma: no cover

    async def complete_rotation(
        self, *, tenant_id: UUID, key_id: str, actor: str
    ) -> ApiCredentialRecord:
        """Revoke the predecessor of the (new) credential ``key_id`` now."""
        self._require_key_id(key_id)
        now = self._clock()
        async with self._uow_factory() as uow:
            new = await uow.credentials.get(tenant_id, key_id, for_update=True)
            if new is None:
                raise ApiCredentialNotFoundError("Credential not found for tenant.")
            if new.rotated_from_id is None:
                raise ApiCredentialStateError("Credential was not created by a rotation.")
            if new.effective_status(now) != "active":
                raise ApiCredentialStateError(
                    "The successor credential is not active; refusing to retire its predecessor."
                )
            old = await uow.credentials.get_by_id(tenant_id, new.rotated_from_id, for_update=True)
            if old is None:  # pragma: no cover - prevented by the same-tenant foreign key
                raise ApiCredentialNotFoundError("Predecessor credential not found.")
            if old.status == ApiCredentialStatus.ACTIVE:
                await uow.credentials.revoke(old.id, revoked_at=now, reason="rotation completed")
            await self._event(
                uow,
                ApiCredentialEventType.ROTATION_COMPLETED,
                old,
                actor,
                {"successor_key_id": new.key_id},
            )
            refreshed = await uow.credentials.get_by_id(tenant_id, old.id)
            await uow.commit()
        assert refreshed is not None
        _audit_log(ApiCredentialEventType.ROTATION_COMPLETED, refreshed, actor)
        return refreshed

    # -------------------------------------------------------------- authentication

    async def authenticate(self, token: str, required_scope: ApiScope) -> AuthenticatedPrincipal:
        """Verify ``token`` and that it grants ``required_scope``.

        Raises:
            ApiKeyAuthenticationError: malformed, unknown, wrong secret, revoked, expired
                or tenant not active.
            ApiKeyAuthorizationError: valid key without ``required_scope``.
            PersistenceError: the credential store is unavailable (callers fail closed).
        """
        key_id = parse_api_key(token)
        if key_id is None:
            self._fail("malformed")
            raise ApiKeyAuthenticationError("malformed")

        failure: ApiKeyAuthenticationError | ApiKeyAuthorizationError | None = None
        principal: AuthenticatedPrincipal | None = None
        async with self._uow_factory() as uow:
            record = await uow.credentials.get_for_authentication(key_id)
            now = self._clock()
            event: ApiCredentialEventType | None = None
            if not verify_api_key(token, record.secret_hash if record else None):
                failure = ApiKeyAuthenticationError(
                    "unknown_key" if record is None else "invalid_secret"
                )
                event = (
                    None if record is None else ApiCredentialEventType.AUTH_REJECTED_INVALID_SECRET
                )
            else:
                assert record is not None
                if record.status == ApiCredentialStatus.REVOKED:
                    failure = ApiKeyAuthenticationError("revoked")
                    event = ApiCredentialEventType.AUTH_REJECTED_REVOKED
                elif record.expires_at is not None and record.expires_at <= now:
                    failure = ApiKeyAuthenticationError("expired")
                    event = ApiCredentialEventType.AUTH_REJECTED_EXPIRED
                elif record.tenant_status != "active":
                    failure = ApiKeyAuthenticationError("tenant_inactive")
                    event = ApiCredentialEventType.AUTH_REJECTED_TENANT_INACTIVE
                elif required_scope not in record.scopes:
                    failure = ApiKeyAuthorizationError("scope", record.tenant_id)
                    event = ApiCredentialEventType.AUTH_REJECTED_SCOPE
                else:
                    await uow.credentials.touch_last_used(
                        record.id, used_at=now, min_interval_seconds=self._last_used_interval
                    )
                    principal = AuthenticatedPrincipal(
                        tenant_id=record.tenant_id,
                        scopes=record.scopes,
                        source="managed",
                        credential_id=record.id,
                        key_id=record.key_id,
                    )
            if record is not None and event is not None:
                await self._failure_event(
                    uow, event, record, {"required_scope": required_scope.value}
                )
            await uow.commit()

        if failure is not None:
            self._fail(failure.reason)
            logger.info("API key rejected: reason=%s key_id=%s", failure.reason, key_id)
            raise failure
        assert principal is not None
        if self._metrics is not None:
            self._metrics.inc_auth_success()
        return principal

    async def record_tenant_mismatch(self, principal: AuthenticatedPrincipal) -> None:
        """Audit a valid key used against another tenant's resource (best effort)."""
        if principal.key_id is None or principal.credential_id is None:
            return
        if not self._throttle.should_record(
            principal.key_id, ApiCredentialEventType.AUTH_REJECTED_TENANT_MISMATCH
        ):
            return
        try:
            async with self._uow_factory() as uow:
                await uow.credentials.record_event(
                    event_type=ApiCredentialEventType.AUTH_REJECTED_TENANT_MISMATCH,
                    occurred_at=self._clock(),
                    tenant_id=principal.tenant_id,
                    credential_id=principal.credential_id,
                    key_id=principal.key_id,
                    actor=None,
                )
                await uow.commit()
        except Exception as exc:  # audit must never turn a 403 into a 500
            logger.warning("Could not record tenant-mismatch audit event: %s", type(exc).__name__)

    # --------------------------------------------------------------------- helpers

    def _fail(self, reason: str) -> None:
        if self._metrics is not None:
            self._metrics.inc_auth_failure(reason)

    async def _failure_event(
        self,
        uow: BaseUnitOfWork,
        event: ApiCredentialEventType,
        record: ApiCredentialRecord,
        details: dict[str, str],
    ) -> None:
        if self._throttle.should_record(record.key_id, event):
            await self._event(uow, event, record, None, details)

    async def _event(
        self,
        uow: BaseUnitOfWork,
        event: ApiCredentialEventType,
        record: ApiCredentialRecord,
        actor: str | None,
        details: Mapping[str, object] | None = None,
    ) -> None:
        await uow.credentials.record_event(
            event_type=event,
            occurred_at=self._clock(),
            tenant_id=record.tenant_id,
            credential_id=record.id,
            key_id=record.key_id,
            actor=actor,
            details={k: v for k, v in (details or {}).items() if v is not None},
        )

    async def _insert(
        self,
        uow: BaseUnitOfWork,
        *,
        tenant_id: UUID,
        name: str,
        scopes: frozenset[ApiScope],
        actor: str,
        now: datetime,
        expires_at: datetime | None,
        rotated_from: ApiCredentialRecord | None,
    ) -> IssuedApiKey:
        key_id, token = self._key_generator()
        record = await uow.credentials.insert(
            credential_id=uuid4(),
            tenant_id=tenant_id,
            key_id=key_id,
            secret_hash=hash_api_key(token),
            hash_algorithm=HASH_ALGORITHM,
            name=name,
            scopes=scopes,
            created_at=now,
            created_by=actor,
            expires_at=expires_at,
            rotated_from_id=rotated_from.id if rotated_from is not None else None,
        )
        details: dict[str, object] = {"scopes": sorted(s.value for s in scopes)}
        if rotated_from is not None:
            details["rotated_from_key_id"] = rotated_from.key_id
        await self._event(uow, ApiCredentialEventType.CREATED, record, actor, details)
        return IssuedApiKey(credential=record, api_key=SecretStr(token))

    @staticmethod
    def _validate_name(name: str) -> str:
        clean = name.strip()
        if not 1 <= len(clean) <= 200:
            raise ApiCredentialStateError("Credential name must be 1-200 characters.")
        return clean

    @staticmethod
    def _validate_scopes(scopes: Iterable[ApiScope | str]) -> frozenset[ApiScope]:
        try:
            result = frozenset(ApiScope(s) for s in scopes)
        except ValueError as exc:
            raise ApiCredentialStateError(
                f"Unknown scope; allowed: {', '.join(s.value for s in ApiScope)}."
            ) from exc
        if not result:
            raise ApiCredentialStateError("At least one scope is required (least privilege).")
        return result

    @staticmethod
    def _validate_expiry(expires_at: datetime | None, now: datetime) -> None:
        if expires_at is None:
            return
        if expires_at.tzinfo is None:
            raise ApiCredentialStateError("Expiry must be timezone-aware.")
        if expires_at <= now:
            raise ApiCredentialStateError("Expiry must be in the future.")
        if expires_at - now > MAX_KEY_LIFETIME:
            raise ApiCredentialStateError(
                f"Expiry may be at most {MAX_KEY_LIFETIME.days} days in the future."
            )

    @staticmethod
    def _require_key_id(key_id: str) -> None:
        if not is_valid_key_id(key_id):
            raise ApiCredentialNotFoundError("Credential not found for tenant.")


__all__ = ["MAX_ROTATION_OVERLAP", "ApiCredentialService"]
