"""Daily spending limits for model calls (M2.8)."""

import asyncio
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import groq
import httpx
import pytest

from ragforge.adapters.llm.groq import GroqLLMProvider
from ragforge.adapters.postgres.exceptions import PostgresConnectionError
from ragforge.api.errors import map_domain_exception, retry_headers
from ragforge.core.config import Settings
from ragforge.core.context import OperationContext, operation_context
from ragforge.core.metrics import PipelineMetrics
from ragforge.core.pricing import LLMPrice, LLMPrices
from ragforge.core.production import production_config_issues
from ragforge.domain.exceptions import (
    ConfigurationError,
    LLMAuthenticationError,
    LLMBudgetExceededError,
    LLMConnectionError,
    LLMError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from ragforge.domain.models import GenerationRequest, GenerationResponse, LLMUsage
from ragforge.domain.usage import UsageCounters, UsageKey
from ragforge.ports.llm import BaseLLMProvider
from ragforge.services import llm_router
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
        (LLMProviderUnavailableError("down"), 0),
        (LLMTimeoutError("slow"), 1),  # perhaps billed
        (LLMConnectionError("broken"), 1),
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


def _alone(world: World, provider: BaseLLMProvider, prices: LLMPrices = PRICES) -> None:
    """One provider without a fallback, as get_rag_service sets it up."""
    world.router = LLMRouter(
        provider, metrics=world.metrics, prices=prices, budget=world.budget, retries=1
    )


class Http:
    """The real client of a provider, and what its server does with each request."""

    def __init__(self, world: World, *events: Exception | int) -> None:
        self.events, self.requests = list(events), 0
        client = groq.AsyncGroq(
            api_key="k",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(self._answer)),
            max_retries=0,
        )
        prices = LLMPrices({"groq/m": LLMPrice(input=0, output=10_000)})
        _alone(world, GroqLLMProvider(client=client, model="m", max_tokens=100), prices)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        event = self.events.pop(0)
        if isinstance(event, Exception):
            raise event
        message = {"role": "assistant", "content": "a"}
        choice = {"index": 0, "finish_reason": "stop", "message": message}
        usage = {"prompt_tokens": 1, "completion_tokens": 10, "total_tokens": 11}
        body = {"id": "x", "object": "chat.completion", "created": 0, "model": "m"}
        if event == 200:
            return httpx.Response(200, json={**body, "choices": [choice], "usage": usage})
        return httpx.Response(event, json={"error": {"message": "no"}})


@pytest.fixture
def no_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_router, "_retry_delay", lambda exc: 0.0)


_BROKEN = httpx.ReadError("reset while the answer was on its way")
# An attempt that may have been billed counts as a dollar, an answer costs 10 cents.
_CASES = [
    ((_BROKEN, 200), 1.1),
    ((_BROKEN, _BROKEN), 2.0),
    ((httpx.ReadTimeout("slow"), 200), 1.1),
    ((httpx.RemoteProtocolError("incomplete"), 503), 1.0),
    ((504, 200), 1.1),
    ((502, 408), 2.0),  # a gateway gave up waiting
    ((503, 200), 0.1),  # refused
    ((429, 429), 0.0),
    ((httpx.ConnectError("no route"), 200), 0.1),  # never sent
    ((httpx.ConnectTimeout("no route"), httpx.ConnectError("no")), 0.0),
]


@pytest.mark.parametrize(("events", "dollars"), _CASES)
async def test_every_attempt_that_may_be_billed_counts(
    no_delay: None, events: tuple[Exception | int, ...], dollars: float
) -> None:
    world = World(daily_usd=10)
    http = Http(world, *events)
    if events[-1] == 200:
        await world.ask(uuid4())
    else:
        with pytest.raises(LLMError):
            await world.ask(uuid4())
    assert http.requests == len(events) == 2
    assert world.budget._total is not None
    assert world.budget._total.spent == round(dollars * DOLLAR)
    assert world.budget._total.reserved == 0
    # Other processes and the next start see the same amount.
    await world.recorder.flush()
    assert await world.store.cost_since(world.now.replace(hour=0), None) == dollars * DOLLAR


async def test_broken_connections_end_at_the_limit(no_delay: None) -> None:
    world = World(tenant_daily_usd=3)
    http = Http(world, *[_BROKEN] * 20, 200)
    unlucky, other = uuid4(), uuid4()
    outcomes = []
    for _ in range(5):
        with pytest.raises(LLMError) as caught:
            await world.ask(unlucky)
        outcomes.append(type(caught.value).__name__)
    assert http.requests == 3  # the second question had no budget left for its repetition
    assert outcomes == ["LLMConnectionError"] + ["LLMBudgetExceededError"] * 4
    http.events = [200]
    await world.ask(other)  # not at the expense of another tenant


async def test_only_passing_failures_without_a_fallback_are_repeated(no_delay: None) -> None:
    world = World(daily_usd=10)
    alone = Model("alone", error=LLMAuthenticationError("no"))
    _alone(world, alone)
    with pytest.raises(LLMAuthenticationError):
        await world.ask(uuid4())
    assert alone.calls == 1

    one, two = Model("one", error=LLMTimeoutError("slow")), Model("two")
    router = LLMRouter(one, two, retries=1)
    assert (await router.generate(GenerationRequest(prompt="q"))).provider == "two"
    assert (one.calls, two.calls) == (1, 1)


def test_the_provider_says_when_to_ask_again() -> None:
    def delay(header: str | None) -> float:
        response = httpx.Response(429, headers={"retry-after": header} if header else {})
        error = LLMRateLimitError("no")
        error.__cause__ = httpx.HTTPStatusError(
            "", request=httpx.Request("GET", "http://x"), response=response
        )
        return llm_router._retry_delay(error)

    assert delay("7") == 7
    for header in (None, "0", "-5", "3600", "nan", "Wed, 21 Oct 2026 07:28:00 GMT"):
        assert 0.3 < delay(header) < 0.6
    assert 0.3 < llm_router._retry_delay(LLMTimeoutError("slow")) < 0.6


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
