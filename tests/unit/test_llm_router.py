"""Unit tests for the LLM Provider Router and Fallback Mechanism."""

from unittest.mock import AsyncMock

import groq
import httpx
import openai
import pytest

from ragforge.adapters.llm.groq import GroqLLMProvider
from ragforge.adapters.llm.openai import OpenAILLMProvider
from ragforge.api.dependencies import get_fallback_llm_provider
from ragforge.core.config import LLMPrice, Settings
from ragforge.core.metrics import PipelineMetrics
from ragforge.core.pricing import LLMPrices
from ragforge.domain.exceptions import (
    AllLLMProvidersFailedError,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMConnectionError,
    LLMInvalidRequestError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from ragforge.domain.models import GenerationRequest, GenerationResponse, LLMUsage
from ragforge.ports.llm import BaseLLMProvider
from ragforge.services.llm_router import LLMRouter


class DummyProvider(BaseLLMProvider):
    """Test stub implementing BaseLLMProvider."""

    def __init__(self, name: str, model: str = "dummy-model") -> None:
        self._name = name
        self._model = model
        self.generate_mock = AsyncMock()

    @property
    def provider_name(self) -> str:
        return self._name

    @property
    def default_model(self) -> str:
        return self._model

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        return await self.generate_mock(request)  # type: ignore[no-any-return]


@pytest.fixture
def groq_provider() -> DummyProvider:
    return DummyProvider(name="groq", model="llama-3.3-70b-versatile")


@pytest.fixture
def openai_provider() -> DummyProvider:
    return DummyProvider(name="openai", model="gpt-4o-mini")


# ---------------------------------------------------------------------------
# Router Provider Selection & Routing Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_router_selects_groq_as_primary(
    groq_provider: DummyProvider,
    openai_provider: DummyProvider,
) -> None:
    """Verify router dispatches to Groq when configured as primary."""
    groq_provider.generate_mock.return_value = GenerationResponse(
        text="Groq response",
        provider="groq",
        model="llama-3.3-70b-versatile",
    )

    router = LLMRouter(primary_provider=groq_provider, fallback_provider=openai_provider)
    request = GenerationRequest(user_prompt="Hello")

    response = await router.generate(request)

    assert response.provider == "groq"
    assert response.text == "Groq response"
    groq_provider.generate_mock.assert_awaited_once_with(request)
    openai_provider.generate_mock.assert_not_called()


@pytest.mark.asyncio
async def test_router_selects_openai_as_primary(
    groq_provider: DummyProvider,
    openai_provider: DummyProvider,
) -> None:
    """Verify router dispatches to OpenAI when configured as primary."""
    openai_provider.generate_mock.return_value = GenerationResponse(
        text="OpenAI primary response",
        provider="openai",
        model="gpt-4o-mini",
    )

    router = LLMRouter(primary_provider=openai_provider, fallback_provider=groq_provider)
    request = GenerationRequest(user_prompt="Hello")

    response = await router.generate(request)

    assert response.provider == "openai"
    assert response.text == "OpenAI primary response"
    openai_provider.generate_mock.assert_awaited_once_with(request)
    groq_provider.generate_mock.assert_not_called()


@pytest.mark.asyncio
async def test_groq_success_means_openai_not_called(
    groq_provider: DummyProvider,
    openai_provider: DummyProvider,
) -> None:
    """Verify that when primary provider succeeds, fallback provider is never called."""
    groq_provider.generate_mock.return_value = GenerationResponse(
        text="Success from Groq",
        provider="groq",
        model="llama-3.3-70b-versatile",
    )

    router = LLMRouter(primary_provider=groq_provider, fallback_provider=openai_provider)
    request = GenerationRequest(user_prompt="Test prompt")

    await router.generate(request)

    groq_provider.generate_mock.assert_awaited_once()
    openai_provider.generate_mock.assert_not_called()


# ---------------------------------------------------------------------------
# Fallback Behavior Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transient_error",
    [
        LLMRateLimitError("Rate limit reached on primary", provider="groq"),
        LLMTimeoutError("Timed out contacting primary", provider="groq"),
        LLMConnectionError("Network drop", provider="groq"),
        LLMProviderUnavailableError("Capacity issue 503", provider="groq"),
    ],
)
async def test_eligible_failure_triggers_fallback(
    groq_provider: DummyProvider,
    openai_provider: DummyProvider,
    transient_error: Exception,
) -> None:
    """Verify transient / capacity / rate limit errors trigger fallback provider."""
    groq_provider.generate_mock.side_effect = transient_error
    openai_provider.generate_mock.return_value = GenerationResponse(
        text="Fallback answer from OpenAI",
        provider="openai",
        model="gpt-4o-mini",
    )

    router = LLMRouter(primary_provider=groq_provider, fallback_provider=openai_provider)
    request = GenerationRequest(user_prompt="Explain RAG")

    response = await router.generate(request)

    assert response.provider == "openai"
    assert response.text == "Fallback answer from OpenAI"
    groq_provider.generate_mock.assert_awaited_once()
    openai_provider.generate_mock.assert_awaited_once_with(request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "non_eligible_error",
    [
        LLMAuthenticationError("Bad API key", provider="groq"),
        LLMConfigurationError("Missing config", provider="groq"),
        LLMInvalidRequestError("Context window exceeded", provider="groq"),
        ValueError("Local argument validation failed"),
    ],
)
async def test_non_eligible_failure_does_not_trigger_fallback(
    groq_provider: DummyProvider,
    openai_provider: DummyProvider,
    non_eligible_error: Exception,
) -> None:
    """Verify non-transient, configuration, or programming errors fail
    immediately without invoking fallback."""
    groq_provider.generate_mock.side_effect = non_eligible_error

    router = LLMRouter(primary_provider=groq_provider, fallback_provider=openai_provider)
    request = GenerationRequest(user_prompt="Test")

    with pytest.raises(type(non_eligible_error)):
        await router.generate(request)

    groq_provider.generate_mock.assert_awaited_once()
    openai_provider.generate_mock.assert_not_called()


@pytest.mark.asyncio
async def test_both_providers_failing_raises_all_providers_failed(
    groq_provider: DummyProvider,
    openai_provider: DummyProvider,
) -> None:
    """Verify that if both primary and fallback fail, AllLLMProvidersFailedError is raised."""
    groq_provider.generate_mock.side_effect = LLMTimeoutError("Groq timeout", provider="groq")
    openai_provider.generate_mock.side_effect = LLMRateLimitError(
        "OpenAI rate limited", provider="openai"
    )

    router = LLMRouter(primary_provider=groq_provider, fallback_provider=openai_provider)
    request = GenerationRequest(user_prompt="Question")

    with pytest.raises(AllLLMProvidersFailedError) as exc_info:
        await router.generate(request)

    err = exc_info.value
    assert "groq" in str(err)
    assert "openai" in str(err)
    assert err.primary_error is not None
    assert err.fallback_error is not None


@pytest.mark.asyncio
async def test_no_fallback_configured_raises_primary_error_directly(
    groq_provider: DummyProvider,
) -> None:
    """Verify that when no fallback is configured, transient primary errors are raised directly."""
    groq_provider.generate_mock.side_effect = LLMRateLimitError("Rate limit", provider="groq")

    router = LLMRouter(primary_provider=groq_provider, fallback_provider=None)
    request = GenerationRequest(user_prompt="Question")

    with pytest.raises(LLMRateLimitError):
        await router.generate(request)


# ---------------------------------------------------------------------------
# A fallback that cannot be used (M2.6)
# ---------------------------------------------------------------------------

REQUEST = GenerationRequest(prompt="Test prompt")


@pytest.mark.asyncio
async def test_a_fallback_that_refuses_its_key_is_left_alone_for_a_while(
    groq_provider: DummyProvider,
    openai_provider: DummyProvider,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = PipelineMetrics()
    groq_provider.generate_mock.side_effect = LLMRateLimitError("limited", provider="groq")
    openai_provider.generate_mock.side_effect = LLMAuthenticationError("no", provider="openai")
    router = LLMRouter(groq_provider, openai_provider, metrics=metrics)
    assert metrics.llm_fallback_available is True
    with pytest.raises(AllLLMProvidersFailedError):
        await router.generate(REQUEST)
    assert metrics.llm_fallback_available is False
    (line,) = [r.getMessage() for r in caplog.records if "refuses its API key" in r.getMessage()]
    assert "OPENAI_API_KEY" in line and "RAGFORGE_LLM_FALLBACK_PROVIDER" in line
    # From now on the error is the one that matters, without another call to OpenAI.
    for _ in range(2):
        with pytest.raises(LLMRateLimitError):
            await router.generate(REQUEST)
    assert openai_provider.generate_mock.await_count == 1
    assert metrics.llm_fallback_total == {"auth_failed": 1, "skipped": 2}
    # Refused calls cost nothing and are named for what they are.
    counters = metrics.operations()["generation", "auth_failed", "openai", "unknown"]
    assert (counters.count, counters.cost_nano_usd, counters.unpriced) == (1, 0, 0)

    # Later it is asked again, and a key that works again is used again.
    answer = GenerationResponse(text="A", provider="openai", model="m")
    openai_provider.generate_mock.side_effect = None
    openai_provider.generate_mock.return_value = answer
    monkeypatch.setattr(router, "_fallback_paused_until", 0.0)
    assert await router.generate(REQUEST) == answer
    assert metrics.llm_fallback_available is True
    assert metrics.llm_fallback_total["ok"] == 1


@pytest.mark.asyncio
async def test_a_refused_primary_key_is_not_hidden_by_the_fallback(
    groq_provider: DummyProvider, openai_provider: DummyProvider
) -> None:
    metrics = PipelineMetrics()
    groq_provider.generate_mock.side_effect = LLMAuthenticationError("no", provider="groq")
    router = LLMRouter(groq_provider, openai_provider, metrics=metrics)
    with pytest.raises(LLMAuthenticationError):
        await router.generate(REQUEST)
    openai_provider.generate_mock.assert_not_awaited()
    assert ("generation", "auth_failed", "groq", "unknown") in metrics.operations()


@pytest.mark.asyncio
async def test_tokens_of_an_empty_answer_are_counted(groq_provider: DummyProvider) -> None:
    error = LLMProviderUnavailableError("no text", provider="groq")
    error.usage = LLMUsage(prompt_tokens=1_000, completion_tokens=500, total_tokens=1_500)
    groq_provider.generate_mock.side_effect = error
    metrics = PipelineMetrics()
    prices = LLMPrices({"groq/m": LLMPrice(input=1.0, output=2.0)})
    router = LLMRouter(groq_provider, metrics=metrics, prices=prices)
    with pytest.raises(LLMProviderUnavailableError):
        await router.generate(GenerationRequest(prompt="x", model="m"))
    counters = metrics.operations()["generation", "unavailable", "groq", "m"]
    assert (counters.input_tokens, counters.output_tokens) == (1_000, 500)
    assert counters.cost_nano_usd == 2_000_000


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize("name", ["openai", "groq"])
async def test_a_refused_key_is_named_but_never_quoted(name: str, status: int) -> None:
    """The provider's own message repeats the beginning and the end of the key."""
    sdk = {"openai": openai, "groq": groq}[name]
    body = {"error": {"message": "Incorrect API key provided: sk-proj-****WXYZ.", "code": "x"}}
    transport = httpx.MockTransport(lambda request: httpx.Response(status, json=body))
    http = httpx.AsyncClient(transport=transport)
    provider: BaseLLMProvider
    if name == "openai":
        provider = OpenAILLMProvider(
            client=sdk.AsyncOpenAI(api_key="sk-proj-abcdWXYZ", http_client=http), model="m"
        )
    else:
        provider = GroqLLMProvider(
            client=sdk.AsyncGroq(api_key="sk-proj-abcdWXYZ", http_client=http), model="m"
        )
    with pytest.raises(LLMAuthenticationError) as caught:
        await provider.generate(REQUEST)
    assert f"{name.upper()}_API_KEY" in str(caught.value) and str(status) in str(caught.value)
    assert "WXYZ" not in str(caught.value)


def test_a_fallback_without_a_key_is_reported_and_off(caplog: pytest.LogCaptureFixture) -> None:
    settings = Settings(
        _env_file=None, llm_provider="groq", groq_api_key="gsk-x", openai_api_key=None
    )
    assert settings.llm_fallback_provider == "openai"
    assert get_fallback_llm_provider(settings) is None
    assert "OPENAI_API_KEY is not set" in caplog.text
    caplog.clear()
    off = settings.model_copy(update={"llm_fallback_provider": ""})
    assert get_fallback_llm_provider(off) is None
    assert caplog.text == ""
