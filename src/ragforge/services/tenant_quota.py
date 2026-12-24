"""Per-tenant storage and backlog quotas for ingestion."""

import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from ragforge.domain.exceptions import TenantBacklogExceededError, TenantQuotaExceededError


class _Usage(Protocol):
    @property
    def documents(self) -> int: ...
    @property
    def collections(self) -> int: ...
    @property
    def pending_events(self) -> int: ...


class TenantUsageSource(Protocol):
    async def tenant_usage(self, tenant_id: UUID) -> _Usage: ...
    async def live_document_exists(
        self, tenant_id: UUID, collection_id: UUID, source_path: str
    ) -> bool: ...
    async def collection_exists(self, tenant_id: UUID, collection_id: UUID) -> bool: ...


@dataclass(frozen=True)
class TenantQuotas:
    """0 disables a quota."""

    max_documents: int = 0
    max_collections: int = 0
    max_pending_events: int = 0


@dataclass
class _CachedUsage:
    usage: _Usage
    measured_at: float
    accepted_since: int = 0


class TenantQuotaGuard:
    """Refuses ingestion that would take a tenant past its quotas.

    Usage is measured at most once per ``cache_seconds`` and tenant; documents this process
    accepts in between are added to it. Several API processes therefore overshoot by at
    most what the others accept within one window: the quota bounds growth, it is not an
    exact counter. Updating a document that already exists is always allowed at the
    document quota, so a full tenant can still correct its content.
    """

    _MAX_TENANTS = 10_000

    def __init__(
        self,
        source: TenantUsageSource,
        quotas: TenantQuotas,
        *,
        cache_seconds: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._source = source
        self._quotas = quotas
        self._cache_seconds = cache_seconds
        self._clock = clock
        self._cache: OrderedDict[UUID, _CachedUsage] = OrderedDict()

    async def check_ingest(self, tenant_id: UUID, collection_id: UUID, source_path: str) -> None:
        q = self._quotas
        if not (q.max_documents or q.max_collections or q.max_pending_events):
            return
        entry = await self._entry(tenant_id)
        usage, extra = entry.usage, entry.accepted_since
        if q.max_pending_events and usage.pending_events + extra >= q.max_pending_events:
            raise TenantBacklogExceededError(
                f"Tenant {tenant_id} has {usage.pending_events + extra} unindexed events."
            )
        if (
            q.max_collections
            and usage.collections >= q.max_collections
            and not await self._source.collection_exists(tenant_id, collection_id)
        ):
            raise TenantQuotaExceededError(f"Tenant {tenant_id} reached its collection quota.")
        if (
            q.max_documents
            and usage.documents + extra >= q.max_documents
            and not await self._source.live_document_exists(
                tenant_id, collection_id, source_path.strip()
            )
        ):
            raise TenantQuotaExceededError(f"Tenant {tenant_id} reached its document quota.")

    def record_accepted(self, tenant_id: UUID) -> None:
        entry = self._cache.get(tenant_id)
        if entry is not None:
            entry.accepted_since += 1

    async def _entry(self, tenant_id: UUID) -> _CachedUsage:
        now = self._clock()
        entry = self._cache.get(tenant_id)
        if entry is None or now - entry.measured_at >= self._cache_seconds:
            entry = _CachedUsage(await self._source.tenant_usage(tenant_id), now)
            self._cache[tenant_id] = entry
            self._cache.move_to_end(tenant_id)
            while len(self._cache) > self._MAX_TENANTS:
                self._cache.popitem(last=False)
        return entry


__all__ = ["TenantQuotaGuard", "TenantQuotas", "TenantUsageSource"]
