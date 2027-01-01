"""Port for storing and reading usage statistics."""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from datetime import datetime
from uuid import UUID

from ragforge.domain.usage import (
    TenantPipelineStatus,
    UsageCounters,
    UsageKey,
    UsageReportRow,
)

# Dimensions that a report can be grouped by.
GROUPINGS = ("operation", "outcome", "key_id", "scope", "provider", "model")


class BaseUsageStore(ABC):
    @abstractmethod
    async def add(self, counters: Mapping[UsageKey, UsageCounters]) -> None:
        """Add to the stored statistics; all or nothing."""

    @abstractmethod
    async def report(
        self,
        tenant_id: UUID,
        start: datetime,
        end: datetime,
        *,
        group_by: Sequence[str] = ("operation",),
        interval: str | None = None,
        operation: str | None = None,
        limit: int = 1000,
    ) -> list[UsageReportRow]:
        """Statistics of one tenant for ``start <= bucket < end``.

        ``interval``: "hour" or "day" for a time series. Hours older than the hourly
        retention exist only as days.
        """

    @abstractmethod
    async def cost_since(self, start: datetime, tenant_id: UUID | None) -> int:
        """Estimated cost in billionths of a dollar since ``start``, of one or all tenants.

        ``start``: a midnight (UTC) within the hourly retention.
        """

    @abstractmethod
    async def compact(self, hourly_before: datetime, daily_before: datetime) -> tuple[int, int]:
        """Merge old hours into days and delete old days. Returns (hours merged, days deleted).

        Does nothing while another process does it.
        """

    @abstractmethod
    async def pipeline(self, tenant_id: UUID) -> TenantPipelineStatus:
        """Documents, queue and freshness of one tenant."""


__all__ = ["GROUPINGS", "BaseUsageStore"]
