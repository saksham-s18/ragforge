"""Daily spending limits for model calls.

What was spent today is the estimated cost in the usage statistics, which all processes write,
plus what this process has spent since it last read them. Before a call the most it can cost is
reserved, so calls that run at the same time cannot pass the limit together.

The limit holds exactly within one process. What *other* processes spent is seen after they
wrote it and this one read it, about 30 seconds later: with several processes the limit can be
passed by what they spend in that time. Estimates are list prices; the limit of the account at
the provider remains the last line.
"""

import asyncio
import logging
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Literal
from uuid import UUID

from ragforge.core.config import Settings
from ragforge.core.metrics import PipelineMetrics
from ragforge.domain.exceptions import ConfigurationError, LLMBudgetExceededError, RAGForgeError
from ragforge.ports.usage import BaseUsageStore
from ragforge.services.usage import UsageRecorder

logger = logging.getLogger(__name__)

_MEASURE_SECONDS = 15.0
_MAX_ACCOUNTS = 10_000


@dataclass
class _Account:
    """Amounts in billionths of a dollar."""

    limit: int
    tenant_id: UUID | None
    day: date | None = None
    stored: int = 0
    since: int = 0
    reserved: int = 0
    measured_at: float | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def spent(self) -> int:
        return self.stored + self.since


@dataclass(frozen=True)
class Reservation:
    amount: int
    accounts: tuple[_Account, ...]


class LLMBudget:
    """Refuses model calls that could pass the limit of the deployment or of a tenant."""

    def __init__(
        self,
        recorder: UsageRecorder,
        store: BaseUsageStore,
        *,
        daily_usd: float = 0.0,
        tenant_daily_usd: float = 0.0,
        metrics: PipelineMetrics | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._recorder, self._store, self._metrics = recorder, store, metrics
        self._clock, self._monotonic = clock, monotonic
        self._total = _Account(round(daily_usd * 1e9), None) if daily_usd > 0 else None
        self._tenant_limit = round(tenant_daily_usd * 1e9)
        self._tenants: OrderedDict[UUID, _Account] = OrderedDict()
        if self._total is not None:
            recorder.after_flush = self.refresh

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        recorder: UsageRecorder | None,
        store: BaseUsageStore | None,
        metrics: PipelineMetrics | None,
    ) -> "LLMBudget | None":
        """The configured limits, or None without any.

        Raises:
            ConfigurationError: a limit is set that could not be kept.
        """
        if not settings.llm_daily_budget_usd and not settings.tenant_llm_daily_budget_usd:
            return None
        if recorder is None or store is None:
            raise ConfigurationError(
                "A daily LLM budget needs RAGFORGE_DATABASE_URL and RAGFORGE_USAGE_TRACKING_ENABLED"
            )
        if missing := settings.llm_models_without_price():
            raise ConfigurationError(
                f"A daily LLM budget needs a price in RAGFORGE_LLM_PRICES for {', '.join(missing)}"
            )
        return cls(
            recorder,
            store,
            daily_usd=settings.llm_daily_budget_usd,
            tenant_daily_usd=settings.tenant_llm_daily_budget_usd,
            metrics=metrics,
        )

    def _accounts(self, tenant_id: UUID | None) -> tuple[_Account, ...]:
        accounts = [] if self._total is None else [self._total]
        if self._tenant_limit and tenant_id is not None:
            account = self._tenants.get(tenant_id)
            if account is None:
                account = self._tenants[tenant_id] = _Account(self._tenant_limit, tenant_id)
            self._tenants.move_to_end(tenant_id)
            accounts.append(account)
            if len(self._tenants) > _MAX_ACCOUNTS:
                # Nothing is lost: a new account starts with what the statistics say.
                oldest = next(iter(self._tenants))
                if not self._tenants[oldest].reserved:
                    del self._tenants[oldest]
        return tuple(accounts)

    def _roll(self, account: _Account) -> None:
        today = self._clock().astimezone(UTC).date()
        if account.day != today:
            account.day, account.stored, account.since = today, 0, 0
            account.measured_at = None

    def _fresh(self, account: _Account) -> bool:
        self._roll(account)
        measured = account.measured_at
        return measured is not None and self._monotonic() - measured < _MEASURE_SECONDS

    async def _measure(self, account: _Account) -> None:
        """Read what all processes spent today.

        Raises:
            RAGForgeError: it cannot be read and was not read yet today, so no call is allowed.
        """
        if self._fresh(account):
            return
        if account.measured_at is not None and account.lock.locked():
            return  # somebody asks already; the last answer will do
        async with account.lock:
            if self._fresh(account):
                return
            day, before = account.day, account.since
            assert day is not None
            try:
                # First what this process has not written yet: then it is in the sum.
                if not await self._recorder.write():
                    if account.measured_at is not None:
                        return
                    before = 0  # not in the sum yet
                midnight = datetime(day.year, day.month, day.day, tzinfo=UTC)
                stored = await self._store.cost_since(midnight, account.tenant_id)
            except (RAGForgeError, OSError, TimeoutError) as exc:
                if account.measured_at is None:
                    raise
                logger.warning("LLM spending could not be read (%s)", type(exc).__name__)
                return
            if account.day == day:
                account.stored = stored
                account.since -= before
                account.measured_at = self._monotonic()
        self._report()

    def _report(self) -> None:
        if self._metrics is not None and self._total is not None:
            self._metrics.set_llm_budget_used(self._total.spent / self._total.limit)

    async def refresh(self) -> None:
        """Called after every write of the statistics, so that the metric follows without calls."""
        if self._total is not None:
            try:
                await self._measure(self._total)
            except (RAGForgeError, OSError, TimeoutError) as exc:
                logger.warning("LLM spending could not be read (%s)", type(exc).__name__)

    async def reserve(self, tenant_id: UUID | None, most: int) -> Reservation:
        """Set aside the most that one call can cost.

        Raises:
            LLMBudgetExceededError: it could pass a limit.
        """
        accounts = self._accounts(tenant_id)
        for account in accounts:
            await self._measure(account)
        for account in accounts:  # no await from here on: check and reservation are one step
            self._roll(account)
            if account.spent + account.reserved + most > account.limit:
                scope: Literal["tenant", "deployment"] = (
                    "tenant" if account.tenant_id is not None else "deployment"
                )
                if self._metrics is not None:
                    self._metrics.inc_llm_budget_refused(scope)
                now = self._clock().astimezone(UTC)
                midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
                wait = (midnight + timedelta(days=1) - now).total_seconds()
                raise LLMBudgetExceededError(scope, retry_after=wait)
        for account in accounts:
            account.reserved += most
        return Reservation(most, accounts)

    def settle(self, reservation: Reservation, cost: int) -> None:
        """Replace a reservation by what the call cost."""
        for account in reservation.accounts:
            self._roll(account)
            account.reserved -= reservation.amount
            account.since += cost
        self._report()


__all__ = ["LLMBudget", "Reservation"]
