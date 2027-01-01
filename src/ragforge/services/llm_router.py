import asyncio
import logging
import random
import time

from ragforge.core.context import current_context
from ragforge.core.metrics import PipelineMetrics
from ragforge.core.pricing import LLMPrices
from ragforge.domain.exceptions import (
    AllLLMProvidersFailedError,
    LLMAuthenticationError,
    LLMBudgetExceededError,
    LLMConfigurationError,
    LLMConnectionError,
    LLMError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMTransientError,
)
from ragforge.domain.models import GenerationRequest, GenerationResponse
from ragforge.ports.llm import BaseLLMProvider
from ragforge.services.llm_budget import LLMBudget

logger = logging.getLogger(__name__)

# How long a fallback that refused its credentials is left alone. Every call would fail and
# only delay the answer to the client; asking again later notices a key that works again.
_REFUSED_PAUSE_SECONDS = 900.0
# A primary provider that failed this often in a row is not asked for a while, if there is a
# fallback: when it hangs, every question would first wait for its timeout. Then one request
# tries it again while the others stay with the fallback.
_FAILURES_BEFORE_PAUSE = 3
_PRIMARY_PAUSE_SECONDS = 30.0
_LONGEST_RETRY_AFTER = 60.0
# Errors of the HTTP client before it has sent anything.
_NEVER_SENT = {"ConnectError", "ConnectTimeout", "PoolTimeout"}


def _failure(exc: LLMError) -> str:
    if isinstance(exc, LLMRateLimitError):
        return "rate_limited"
    if isinstance(exc, LLMTimeoutError):
        return "timeout"
    if isinstance(exc, LLMTransientError):
        return "unavailable"
    if isinstance(exc, LLMAuthenticationError):
        return "auth_failed"
    return "error"


def _may_be_billed(exc: LLMError) -> bool:
    """Whether the provider may have worked on a call that gave no answer.

    Not if it refused the call, or never received it. It may have if the connection broke, the
    time was up, or a gateway in front of it gave up waiting.
    """
    cause: BaseException | None = exc
    while cause is not None:
        if type(cause).__name__ in _NEVER_SENT:
            return False
        cause = cause.__cause__
    if isinstance(exc, (LLMTimeoutError, LLMConnectionError)):
        return True
    status = getattr(exc.__cause__, "status_code", None)
    if isinstance(status, int):
        return status < 400 or status in (408, 502, 504)
    return type(exc) is LLMError  # nobody knows what happened


def _retry_delay(exc: Exception) -> float:
    """Seconds before the second attempt: what the provider asks for, or about half of one."""
    headers = getattr(getattr(exc.__cause__, "response", None), "headers", {})
    try:
        wanted = float(headers.get("retry-after", 0))
    except ValueError:  # a date
        wanted = 0.0
    return wanted if 0 < wanted <= _LONGEST_RETRY_AFTER else random.uniform(0.375, 0.5)


class LLMRouter:
    """Intelligent routing and controlled fallback orchestrator for LLM generation providers.

    Dispatches generation requests to the primary LLM provider (e.g. Groq) and seamlessly
    fails over to a configured fallback provider (e.g. OpenAI) exclusively when transient,
    availability, rate-limit, or connection errors occur.
    """

    def __init__(
        self,
        primary_provider: BaseLLMProvider,
        fallback_provider: BaseLLMProvider | None = None,
        *,
        metrics: PipelineMetrics | None = None,
        prices: LLMPrices | None = None,
        budget: LLMBudget | None = None,
        retries: int = 0,
    ) -> None:
        """Initialize the router with primary and optional fallback providers.

        Args:
            primary_provider: Main LLM provider adapter (e.g. GroqLLMProvider).
            fallback_provider: Optional backup LLM provider adapter (e.g. OpenAILLMProvider).
            metrics: Recorder of latency, tokens and estimated cost of every model call.
            prices: Prices of the models; calls to others count as "without price".
            budget: Daily spending limits; a call that could pass one is not made.
            retries: Repetitions of a call that failed for a passing reason, if there is no
                fallback. Here and not in the provider's client, which would hide from budget
                and statistics that a call was made, and perhaps billed, twice.
        """
        self._metrics = metrics
        self._budget = budget
        self._retries = retries if fallback_provider is None else 0
        self._prices = prices or LLMPrices()
        self.primary_provider = primary_provider
        self.fallback_provider = fallback_provider
        self._fallback_paused_until = 0.0
        self._primary_failures = 0
        self._primary_paused_until = 0.0
        if metrics is not None and fallback_provider is not None:
            metrics.set_llm_fallback_available(True)
            metrics.set_llm_primary_paused(False)

    def _pause_primary(self) -> bool:
        """Whether this request should leave the primary provider alone."""
        if self.fallback_provider is None or self._primary_failures < _FAILURES_BEFORE_PAUSE:
            return False
        now = time.monotonic()
        if now < self._primary_paused_until:
            return True
        self._primary_paused_until = now + _PRIMARY_PAUSE_SECONDS  # this request tries it
        return False

    def _primary_answered(self) -> None:
        if self._primary_failures >= _FAILURES_BEFORE_PAUSE:
            logger.info(
                "Primary LLM provider '%s' answers again", self.primary_provider.provider_name
            )
        self._primary_failures = 0
        if self._metrics is not None and self.fallback_provider is not None:
            self._metrics.set_llm_primary_paused(False)

    def _primary_failed(self) -> None:
        self._primary_failures += 1
        if self.fallback_provider is None or self._primary_failures < _FAILURES_BEFORE_PAUSE:
            return
        self._primary_paused_until = time.monotonic() + _PRIMARY_PAUSE_SECONDS
        if self._primary_failures == _FAILURES_BEFORE_PAUSE:
            logger.error(
                "Primary LLM provider '%s' failed %d times in a row; answers come from the "
                "fallback, and it is tried again every %.0f seconds",
                self.primary_provider.provider_name,
                _FAILURES_BEFORE_PAUSE,
                _PRIMARY_PAUSE_SECONDS,
            )
        if self._metrics is not None:
            self._metrics.set_llm_primary_paused(True)

    def _usable_fallback(self) -> BaseLLMProvider | None:
        if self.fallback_provider is None:
            return None
        if time.monotonic() < self._fallback_paused_until:
            self._count_fallback("skipped")
            return None
        return self.fallback_provider

    def _count_fallback(self, outcome: str) -> None:
        if self._metrics is not None:
            self._metrics.inc_llm_fallback(outcome)

    def _fallback_answered(self) -> None:
        self._count_fallback("ok")
        self._fallback_paused_until = 0.0
        if self._metrics is not None:
            self._metrics.set_llm_fallback_available(True)

    def _fallback_failed(self, name: str, exc: Exception) -> None:
        self._count_fallback(_failure(exc) if isinstance(exc, LLMError) else "error")
        if not isinstance(exc, LLMAuthenticationError):
            return
        self._fallback_paused_until = time.monotonic() + _REFUSED_PAUSE_SECONDS
        if self._metrics is not None:
            self._metrics.set_llm_fallback_available(False)
        logger.error(
            "The fallback LLM provider '%s' refuses its API key; there is no fallback for the "
            "next %.0f minutes. Replace %s_API_KEY, or set RAGFORGE_LLM_FALLBACK_PROVIDER to "
            "an empty value.",
            name,
            _REFUSED_PAUSE_SECONDS / 60,
            name.upper(),
        )

    def is_fallback_eligible(self, exc: Exception) -> bool:
        """Determine whether an exception qualifies for automated fallback routing.

        Fallback-eligible errors include transient network failures, timeouts, rate limits,
        and upstream service outages (5xx). Programming, authentication, and bad request
        errors are NOT fallback eligible and must fail fast.
        """
        if isinstance(exc, LLMTransientError):
            return True
        if isinstance(exc, LLMError):
            return getattr(exc, "is_fallback_eligible", False)
        return False

    def _most(self, provider: BaseLLMProvider, model: str, request: GenerationRequest) -> int:
        """The most a call can cost: a token per two bytes of prompt, and every output token."""
        size = len(request.prompt.encode()) + len((request.system_prompt or "").encode())
        output = request.max_tokens or getattr(provider, "max_tokens", None) or 8192
        cost = self._prices.cost_nano_usd(provider.provider_name, model, size // 2 + 100, output)
        if cost is None:
            raise LLMConfigurationError(
                f"The model '{model}' has no price, which a daily LLM budget needs.",
                provider=provider.provider_name,
            )
        return cost

    async def _call(
        self, provider: BaseLLMProvider, request: GenerationRequest
    ) -> GenerationResponse:
        """One model call, within the budget and measured whether it succeeds or not."""
        name = provider.provider_name
        model = str(request.model or getattr(provider, "model", None) or "unknown")
        if self._budget is None or name == "none":
            return await self._measured(provider, request, name, model, None)
        context = current_context()
        most = self._most(provider, model, request)
        reservation = await self._budget.reserve(context.tenant_id if context else None, most)
        spent = [most]  # what counts if the call ends in a way nobody expected
        try:
            return await self._measured(provider, request, name, model, spent)
        finally:
            self._budget.settle(reservation, spent[0])

    async def _measured(
        self,
        provider: BaseLLMProvider,
        request: GenerationRequest,
        name: str,
        model: str,
        spent: list[int] | None,
    ) -> GenerationResponse:
        """``spent``: holds the most the call can cost, and afterwards what it did cost."""
        if self._metrics is None:
            return await provider.generate(request)
        started = time.perf_counter()
        outcome, tokens, cost = "error", (0, 0), 0 if name == "none" else None
        try:
            response = await provider.generate(request)
            outcome = "ok"
            if response.usage is not None:
                tokens = (response.usage.prompt_tokens, response.usage.completion_tokens)
                cost = self._prices.cost_nano_usd(name, model, *tokens)
            return response
        except LLMError as exc:
            # An answer without text is billed, and says for how many tokens.
            outcome, cost = _failure(exc), 0
            if spent is not None and _may_be_billed(exc):
                cost = spent[0]
            if exc.usage is not None:
                tokens = (exc.usage.prompt_tokens, exc.usage.completion_tokens)
                cost = self._prices.cost_nano_usd(name, model, *tokens)
            raise
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        finally:
            if spent is not None:
                # Unknown (cancelled, or an answer without token counts): the most it can be.
                cost = spent[0] = spent[0] if cost is None else cost
            self._metrics.observe_operation(
                "verification" if request.metadata.get("purpose") else "generation",
                time.perf_counter() - started,
                outcome=outcome,
                provider=name,
                model=model,
                input_tokens=tokens[0],
                output_tokens=tokens[1],
                cost_nano_usd=cost,
            )

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Execute text generation with primary provider and bounded fallback failover.

        Args:
            request: Provider-agnostic generation parameters.

        Returns:
            Structured GenerationResponse model containing generated text and provider provenance.

        Raises:
            LLMError: When primary provider fails without eligible fallback or with no fallback.
            AllLLMProvidersFailedError: When both primary and fallback providers fail.
        """
        primary_name = self.primary_provider.provider_name
        fallback_exc: Exception | None = None
        if self._pause_primary() and (fallback := self._usable_fallback()) is not None:
            try:
                return await self._ask_fallback(fallback, request)
            except LLMBudgetExceededError:
                raise
            except Exception as exc:
                fallback_exc = exc  # the paused provider is better than no answer

        try:
            response = await self._ask_primary(request)
            self._primary_answered()
            return response
        except LLMBudgetExceededError:
            raise
        except Exception as primary_exc:
            eligible = self.is_fallback_eligible(primary_exc)
            if eligible:
                self._primary_failed()
            if fallback_exc is None:
                fallback = self._usable_fallback() if eligible else None
                if fallback is None:
                    # Not transient, a programming error, or there is no fallback.
                    raise
                logger.warning(
                    "Primary LLM provider '%s' failed with transient error: %s. "
                    "Triggering fallback routing to '%s'.",
                    primary_name,
                    getattr(primary_exc, "message", str(primary_exc)),
                    fallback.provider_name,
                )
                try:
                    return await self._ask_fallback(fallback, request)
                except LLMBudgetExceededError:
                    raise
                except Exception as exc:
                    fallback_exc = exc
            assert self.fallback_provider is not None
            raise AllLLMProvidersFailedError(
                f"Both primary provider '{primary_name}' and fallback provider "
                f"'{self.fallback_provider.provider_name}' failed to generate an answer.",
                primary_error=primary_exc,
                fallback_error=fallback_exc,
            ) from fallback_exc

    async def _ask_primary(self, request: GenerationRequest) -> GenerationResponse:
        for _ in range(self._retries):
            try:
                return await self._call(self.primary_provider, request)
            except LLMError as exc:
                if not self.is_fallback_eligible(exc):
                    raise
                delay = _retry_delay(exc)
                logger.warning("LLM call failed (%s); repeated in %.1f s", _failure(exc), delay)
            await asyncio.sleep(delay)
        return await self._call(self.primary_provider, request)

    async def _ask_fallback(
        self, fallback: BaseLLMProvider, request: GenerationRequest
    ) -> GenerationResponse:
        name = fallback.provider_name
        try:
            response = await self._call(fallback, request)
        except LLMBudgetExceededError:
            raise  # it was not asked
        except Exception as exc:
            self._fallback_failed(name, exc)
            logger.error("Fallback provider '%s' also failed: %s", name, exc)
            raise
        self._fallback_answered()
        logger.info("Fallback provider '%s' answered (model: %s)", name, response.model)
        return response
