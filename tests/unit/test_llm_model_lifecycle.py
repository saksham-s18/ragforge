"""Retired models, empty completions and parameters of reasoning models.

The real SDK clients talk to an in-memory HTTP transport, so that their error parsing is
part of the test.
"""

import json
from collections.abc import Callable
from typing import Any

import groq
import httpx
import openai
import pytest

from ragforge.adapters.llm import GroqLLMProvider, OpenAILLMProvider
from ragforge.domain.exceptions import LLMInvalidRequestError, LLMProviderUnavailableError
from ragforge.domain.models import GenerationRequest
from ragforge.services.llm_router import LLMRouter

REQUEST = GenerationRequest(user_prompt="Question?")
Answer = Callable[[dict[str, Any]], tuple[int, dict[str, Any]]]


def _completion(text: str | None, finish_reason: str = "stop") -> dict[str, Any]:
    message = {"role": "assistant", "content": text}
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "served-model",
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
    }


def _http(answer: Answer, sent: list[dict[str, Any]]) -> httpx.AsyncClient:
    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        status, body = answer(sent[-1])
        return httpx.Response(status, json=body)

    return httpx.AsyncClient(transport=httpx.MockTransport(handle))


def _groq(answer: Answer) -> tuple[GroqLLMProvider, list[dict[str, Any]]]:
    sent: list[dict[str, Any]] = []
    client = groq.AsyncGroq(api_key="k", http_client=_http(answer, sent), max_retries=0)
    return GroqLLMProvider(client=client), sent


def _openai(answer: Answer) -> tuple[OpenAILLMProvider, list[dict[str, Any]]]:
    sent: list[dict[str, Any]] = []
    client = openai.AsyncOpenAI(api_key="k", http_client=_http(answer, sent), max_retries=0)
    return OpenAILLMProvider(client=client), sent


def _error(status: int, code: str, param: str | None = None) -> Answer:
    error = {"message": code, "type": "invalid_request_error", "code": code, "param": param}
    return lambda _: (status, {"error": error})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer", [_error(404, "model_not_found"), _error(400, "model_decommissioned")]
)
async def test_a_retired_primary_model_fails_over(answer: Answer) -> None:
    primary, _ = _groq(answer)
    fallback, _ = _openai(lambda _: (200, _completion("Answer")))
    response = await LLMRouter(primary, fallback).generate(REQUEST)
    assert (response.provider, response.text) == ("openai", "Answer")


@pytest.mark.asyncio
@pytest.mark.parametrize("build", [_groq, _openai])
async def test_a_rejected_request_is_not_an_outage(build: Any) -> None:
    provider, _ = build(_error(400, "context_length_exceeded"))
    with pytest.raises(LLMInvalidRequestError):
        await provider.generate(REQUEST)
    provider, _ = build(_error(404, "model_not_found"))
    with pytest.raises(LLMProviderUnavailableError):
        await provider.generate(REQUEST)


@pytest.mark.asyncio
@pytest.mark.parametrize("build", [_groq, _openai])
@pytest.mark.parametrize("text", [None, "", " \n"])
async def test_an_empty_completion_is_not_an_answer(build: Any, text: str | None) -> None:
    provider, _ = build(lambda _: (200, _completion(text, "length")))
    with pytest.raises(LLMProviderUnavailableError, match="finish_reason=length"):
        await provider.generate(REQUEST)


@pytest.mark.asyncio
async def test_a_model_without_temperature_is_asked_again_without_it() -> None:
    def answer(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if "temperature" in body:
            return _error(400, "unsupported_value", "temperature")(body)
        return 200, _completion("Answer")

    provider, sent = _openai(answer)
    assert (await provider.generate(REQUEST)).text == "Answer"
    assert (await provider.generate(REQUEST)).text == "Answer"
    # Remembered: only the first query pays for the second request.
    assert ["temperature" in body for body in sent] == [True, False, False]
    assert all(body["max_completion_tokens"] == 1024 for body in sent)


@pytest.mark.asyncio
async def test_other_rejected_requests_are_not_repeated() -> None:
    provider, sent = _openai(_error(400, "invalid_value", "messages"))
    with pytest.raises(LLMInvalidRequestError):
        await provider.generate(REQUEST)
    assert len(sent) == 1
