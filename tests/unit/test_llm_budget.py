"""Daily spending limits for model calls (M2.8)."""

import asyncio
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import pytest

from ragforge.adapters.postgres.exceptions import PostgresConnectionError
from ragforge.api.errors import map_domain_exception, retry_headers
from ragforge.core.config import Settings
from ragforge.core.context import OperationContext, operation_context
from ragforge.core.metrics import PipelineMetrics
from ragforge.core.pricing import LLMPrice, LLMPrices
from ragforge.core.production import production_config_issues
from ragforge.domain.exceptions import (
    ConfigurationError,
    LLMBudgetExceededError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from ragforge.domain.models import GenerationRequest, GenerationResponse, LLMUsage
from ragforge.domain.usage import UsageCounters, UsageKey
from ragforge.ports.llm import BaseLLMProvider
from ragforge.services.llm_budget import LLMBudget
from ragforge.services.llm_router import LLMRouter
from ragforge.services.usage import UsageRecorder

DOLLAR = 1_000_000_000
# One output token costs a cent and input is free, so a call reserves max_tokens cents.
PRICES = LLMPrices(
    {name: LLMPrice(input=0, output=10_000) for name in ("one/m", "two/m", "alone/m")}
)


class Store:
    """The statistics that all processes share."""

    def __init__(self) -> None:
        self.rows: dict[UsageKey, UsageCounters] = {}
        self.reads = 0
        self.down = False

    async def add(self, counters: Mapping[UsageKey, UsageCounters]) -> None:
        await asyncio.sleep(0)
        if self.down:
            raise PostgresConnectionError("down")
        for key, value in counters.items():
            self.rows.setdefault(key, UsageCounters()).add(value)

    async def cost_since(self, start: datetime, tenant_id: UUID | None) -> int:
        self.reads += 1
        await asyncio.sleep(0)
        if self.down:
            raise PostgresConnectionError("down")
        return sum(
            value.cost_nano_usd
            for key, value in self.rows.items()
            if key.bucket_start >= start and tenant_id in (None, key.tenant_id)
        )


class Model(BaseLLMProvider):
    max_tokens = 100

    def __init__(self, name: str, *, tokens: int = 100, error: Exception | None = None) -> None:
        self.name, self.tokens, self.error = name, tokens, error
        self.model = "m"
        self.calls = 0
        self.wait: asyncio.Event | None = None

    @property
    def provider_name(self) -> str:
        return self.name

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.calls += 1
        if self.wait is not None:
            await self.wait.wait()
        if self.error is not None:
            raise self.error
        usage = LLMUsage(prompt_tokens=1, completion_tokens=self.tokens, total_tokens=0)
        return GenerationResponse(text="a", provider=self.name, model="m", usage=usage)


class World:
    """One API process (or several, with the same store)."""

    def __init__(self, store: Store | None = None, **limits: float) -> None:
        self.now = datetime(2026, 12, 29, 12, tzinfo=UTC)
        self.store = store or Store()
        self.metrics = PipelineMetrics()
        self.recorder = UsageRecorder(self.store, self.metrics, clock=lambda: self.now)  # type: ignore[arg-type]
        self.budget = LLMBudget(
            self.recorder,
            self.store,  # type: ignore[arg-type]
            metrics=self.metrics,
            clock=lambda: self.now,
            monotonic=lambda: self.now.timestamp(),
            **limits,
        )
        self.one, self.two = Model("one"), Model("two")
        self.router = LLMRouter(
            self.one, self.two, metrics=self.metrics, prices=PRICES, budget=self.budget
        )

    async def ask(self, tenant: UUID, **options: Any) -> GenerationResponse:
        with operation_context(OperationContext("r", tenant_id=tenant)):
            return await self.router.generate(GenerationRequest(prompt="q", **options))


async def test_calls_stop_at_the_limit_of_the_deployment() -> None:
    world = World(daily_usd=3)
    for _ in range(3):
        await world.ask(uuid4())
    with pytest.raises(LLMBudgetExceededError) as refused:
        await world.ask(uuid4())
    assert (world.one.calls, world.two.calls) == (3, 0)  # nor does the fallback answer
    assert refused.value.scope == "deployment"
    assert world.metrics.llm_budget_refused_total == {"deployment": 1}
    assert world.metrics.llm_budget_used_ratio == 1.0
    # Nobody asked, so nothing may count as a failure of a provider.
    assert world.metrics.llm_fallback_total == {}
    assert world.metrics.llm_primary_paused is False

    world.now += timedelta(hours=12)
    await world.budget.refresh()  # without any call, so that the alert ends
    assert world.metrics.llm_budget_used_ratio == 0.0
    await world.ask(uuid4())


async def test_a_tenant_cannot_spend_the_budget_of_another() -> None:
    world = World(tenant_daily_usd=2)
    greedy, other = uuid4(), uuid4()
    await world.ask(greedy)
    await world.ask(greedy)
    with pytest.raises(LLMBudgetExceededError) as refused:
        await world.ask(greedy)
    assert refused.value.scope == "tenant"
    await world.ask(other)


async def test_concurrent_calls_cannot_pass_the_limit_together() -> None:
    world = World(daily_usd=5)
    world.one.wait = asyncio.Event()
    calls = [asyncio.create_task(world.ask(uuid4())) for _ in range(40)]
    for _ in range(20):
        await asyncio.sleep(0)
    world.one.wait.set()
    results = await asyncio.gather(*calls, return_exceptions=True)
    assert sum(isinstance(r, GenerationResponse) for r in results) == 5
    assert world.one.calls == 5
    assert world.store.reads <= 2  # and they did not all ask the database


async def test_unused_reservations_are_returned() -> None:
    world = World(daily_usd=2)
    world.one.tokens = 10  # 10 cents of the reserved dollar
    for _ in range(10):
        await world.ask(uuid4())
    assert world.one.calls == 10


async def test_spending_of_other_processes_and_before_a_restart_counts() -> None:
    first = World(daily_usd=4)
    second = World(first.store, daily_usd=4)
    await second.ask(uuid4())  # has measured: nothing was spent
    for _ in range(3):
        await first.ask(uuid4())
    await first.recorder.flush()
    second.now += timedelta(seconds=16)
    with pytest.raises(LLMBudgetExceededError):
        await second.ask(uuid4())
    restarted = World(first.store, daily_usd=4)
    with pytest.raises(LLMBudgetExceededError):
        await restarted.ask(uuid4())


async def test_writing_the_statistics_never_loses_or_doubles_spending() -> None:
    world = World(daily_usd=100)
    for step in range(30):
        await world.ask(uuid4())
        if step % 3 == 0:
            await world.recorder.flush()
        world.now += timedelta(seconds=7)
        assert world.budget._total is not None
        await world.budget.refresh()
        assert world.budget._total.spent == (step + 1) * DOLLAR
    assert world.budget._total is not None
    assert world.budget._total.reserved == 0


@pytest.mark.parametrize(
    ("error", "spent"),
    [
        (LLMRateLimitError("no"), 0),  # refused: not billed
        (LLMTimeoutError("slow"), 1),  # perhaps billed
    ],
)
async def test_a_call_that_broke_off_counts_with_the_most_it_can_have_cost(
    error: Exception, spent: int
) -> None:
    world = World(daily_usd=10)
    world.one.error = error
    await world.ask(uuid4())
    assert world.budget._total is not None
    assert world.budget._total.spent == (spent + 1) * DOLLAR  # and the fallback's answer
    await world.recorder.flush()
    assert await world.store.cost_since(world.now.replace(hour=0), None) == (spent + 1) * DOLLAR


async def test_a_cancelled_call_counts_and_frees_its_reservation() -> None:
    world = World(daily_usd=10)
    world.one.wait = asyncio.Event()
    call = asyncio.create_task(world.ask(uuid4()))
    for _ in range(10):
        await asyncio.sleep(0)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert world.budget._total is not None
    assert (world.budget._total.spent, world.budget._total.reserved) == (DOLLAR, 0)


async def test_no_budget_left_for_the_fallback_is_not_an_outage() -> None:
    world = World(daily_usd=1)
    world.one.error = LLMTimeoutError("slow")
    with pytest.raises(LLMBudgetExceededError):
        await world.ask(uuid4())
    assert world.two.calls == 0
    assert world.metrics.llm_fallback_total == {}


async def test_a_paused_primary_does_not_hide_the_budget() -> None:
    world = World(daily_usd=4)
    world.one.error = LLMProviderUnavailableError("down")
    for _ in range(4):
        await world.ask(uuid4())
    with pytest.raises(LLMBudgetExceededError):
        await world.ask(uuid4())


async def test_an_only_provider_reserves_for_the_repetition_of_the_client_library() -> None:
    world = World(daily_usd=1)
    alone = Model("alone")
    world.router = LLMRouter(alone, metrics=world.metrics, prices=PRICES, budget=world.budget)
    with pytest.raises(LLMBudgetExceededError):
        await world.ask(uuid4())
    assert alone.calls == 0


async def test_unknown_spending_allows_nothing_but_a_short_outage_does_not_stop_answers() -> None:
    world = World(daily_usd=10)
    world.store.down = True
    with pytest.raises(PostgresConnectionError):
        await world.ask(uuid4())
    assert world.one.calls == 0
    world.store.down = False
    await world.ask(uuid4())
    world.store.down = True
    world.now += timedelta(minutes=1)
    for _ in range(9):  # still counted here
        await world.ask(uuid4())
    with pytest.raises(LLMBudgetExceededError):
        await world.ask(uuid4())


def test_clients_learn_when_to_come_back() -> None:
    for scope, status in (("tenant", 429), ("deployment", 503)):
        error = LLMBudgetExceededError(scope, retry_after=3600.2)  # type: ignore[arg-type]
        assert map_domain_exception(error)[0] == status
        assert "$" not in map_domain_exception(error)[1]
        assert retry_headers(error) == {"Retry-After": "3601"}


def test_a_limit_that_cannot_be_kept_is_refused() -> None:
    settings = Settings(llm_daily_budget_usd=5, _env_file=None)
    with pytest.raises(ConfigurationError, match="DATABASE_URL"):
        LLMBudget.from_settings(settings, None, None, None)
    unpriced = Settings(llm_daily_budget_usd=5, llm_model="unheard-of", _env_file=None)
    world = World()
    with pytest.raises(ConfigurationError, match="groq/unheard-of"):
        LLMBudget.from_settings(unpriced, world.recorder, world.store, None)  # type: ignore[arg-type]
    assert LLMBudget.from_settings(Settings(_env_file=None), None, None, None) is None

    def names(**options: Any) -> dict[str, str]:
        found = production_config_issues(Settings(_env_file=None, **options), "api")
        return {issue.setting: issue.severity for issue in found}

    assert names()["RAGFORGE_LLM_DAILY_BUDGET_USD"] == "warning"
    limited = names(llm_daily_budget_usd=5, llm_model="unheard-of", usage_tracking_enabled=False)
    assert "RAGFORGE_LLM_DAILY_BUDGET_USD" not in limited
    assert limited["RAGFORGE_LLM_PRICES"] == limited["RAGFORGE_USAGE_TRACKING_ENABLED"] == "error"
