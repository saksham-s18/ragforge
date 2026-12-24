"""ASGI entry point for benchmark API servers: ``uvicorn benchmarks.bench_app:app``.

This is the real RAGForge application (real auth, ingestion, retrieval, authorization
and citation code) with exactly one substitution: the LLM providers are replaced by a
constant-time stub, so query latency measures RAGForge rather than a remote LLM, and no
external API key is needed. The stub is a FastAPI dependency override, the same mechanism
the test-suite uses; the application code itself is unchanged.
"""

from __future__ import annotations

from ragforge.api.app import create_app
from ragforge.api.dependencies import get_fallback_llm_provider, get_primary_llm_provider
from ragforge.domain.models import GenerationRequest, GenerationResponse
from ragforge.ports.llm import BaseLLMProvider


class StubLLMProvider(BaseLLMProvider):
    """Returns a fixed answer immediately; never contacts a network service."""

    @property
    def provider_name(self) -> str:
        return "bench-stub"

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        return GenerationResponse(
            text="Benchmark stub answer.", provider="bench-stub", model="bench-stub"
        )


_STUB = StubLLMProvider()

app = create_app()
app.dependency_overrides[get_primary_llm_provider] = lambda: _STUB
app.dependency_overrides[get_fallback_llm_provider] = lambda: None
