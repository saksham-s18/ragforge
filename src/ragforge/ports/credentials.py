"""Persistence port for API credentials and their audit trail."""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any
from uuid import UUID

from ragforge.domain.enums import ApiCredentialEventType, ApiScope
from ragforge.domain.models import ApiCredentialRecord


class BaseApiCredentialRepository(ABC):
    """Stores credential *hashes* and lifecycle state; never plaintext keys.

    Every management lookup is tenant-scoped. Only ``get_for_authentication`` looks a
    credential up by key id alone, because the tenant is what authentication establishes.
    """

    @abstractmethod
    async def get_for_authentication(self, key_id: str) -> ApiCredentialRecord | None:
        """Load a credential (with ``secret_hash`` and ``tenant_status``) by key id."""

    @abstractmethod
    async def get(
        self, tenant_id: UUID, key_id: str, *, for_update: bool = False
    ) -> ApiCredentialRecord | None:
        """Load one tenant's credential by key id, optionally row-locked."""

    @abstractmethod
    async def get_by_id(
        self, tenant_id: UUID, credential_id: UUID, *, for_update: bool = False
    ) -> ApiCredentialRecord | None: ...

    @abstractmethod
    async def list_for_tenant(
        self, tenant_id: UUID, *, include_revoked: bool = False
    ) -> list[ApiCredentialRecord]: ...

    @abstractmethod
    async def insert(
        self,
        *,
        credential_id: UUID,
        tenant_id: UUID,
        key_id: str,
        secret_hash: str,
        hash_algorithm: str,
        name: str,
        scopes: frozenset[ApiScope],
        created_at: datetime,
        created_by: str,
        expires_at: datetime | None,
        rotated_from_id: UUID | None,
    ) -> ApiCredentialRecord:
        """Insert a credential.

        Raises:
            ApiCredentialConflictError: key id / hash collision, or another active
                successor already exists for ``rotated_from_id``.
        """

    @abstractmethod
    async def revoke(
        self, credential_id: UUID, *, revoked_at: datetime, reason: str | None
    ) -> bool:
        """Mark an ACTIVE credential revoked. Returns False if it was not active."""

    @abstractmethod
    async def set_expiry(self, credential_id: UUID, expires_at: datetime) -> None: ...

    @abstractmethod
    async def get_active_successor(self, credential_id: UUID) -> ApiCredentialRecord | None:
        """The ACTIVE credential created by rotating ``credential_id``, if any."""

    @abstractmethod
    async def touch_last_used(
        self, credential_id: UUID, *, used_at: datetime, min_interval_seconds: int
    ) -> None:
        """Record use, at most once per interval, and never on a revoked credential."""

    @abstractmethod
    async def record_event(
        self,
        *,
        event_type: ApiCredentialEventType,
        occurred_at: datetime,
        tenant_id: UUID | None,
        credential_id: UUID | None,
        key_id: str | None,
        actor: str | None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Append an audit event. ``details`` must never contain key material."""

    @abstractmethod
    async def tenant_exists(self, tenant_id: UUID) -> bool: ...


__all__ = ["BaseApiCredentialRepository"]
