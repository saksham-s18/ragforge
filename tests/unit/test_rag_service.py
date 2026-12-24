"""Unit tests for RAG generation service, context formatting, and prompt builder."""

from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest

from ragforge.adapters.rerankers import DeterministicReranker
from ragforge.domain.enums import SearchStrategy
from ragforge.domain.models import (
    Chunk,
    ChunkMetadata,
    GenerationRequest,
    GenerationResponse,
    LLMUsage,
    RetrievedChunk,
    SourceReference,
)
from ragforge.ports.llm import BaseLLMProvider
from ragforge.ports.reranker import BaseReranker
from ragforge.services.llm_router import LLMRouter
from ragforge.services.prompt import (
    PromptBuilder,
    format_rag_context,
)
from ragforge.services.rag import RAGGenerationService
from ragforge.services.retrieval import RetrievalService


class MockLLMProvider(BaseLLMProvider):
    """Mock LLM provider returning predetermined generation responses."""

    def __init__(self, answer_text: str = "Test answer", provider: str = "groq") -> None:
        self.answer_text = answer_text
        self._provider = provider
        self.last_request: GenerationRequest | None = None

    @property
    def provider_name(self) -> str:
        return self._provider

    @property
    def default_model(self) -> str:
        return "test-model-v1"

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.last_request = request
        return GenerationResponse(
            text=self.answer_text,
            provider=self._provider,
            model="test-model-v1",
            usage=LLMUsage(prompt_tokens=50, completion_tokens=25, total_tokens=75),
        )


def make_retrieved_chunk(
    doc_id: UUID | None = None,
    chunk_id: UUID | None = None,
    content: str = "Sample chunk content.",
    score: float = 0.88,
    section: str | None = "Overview",
    source_path: str = "/data/docs/doc1.txt",
    start_char: int = 0,
    end_char: int = 100,
    rank: int = 1,
) -> RetrievedChunk:
    """Helper creating a sample RetrievedChunk."""
    doc_uuid = doc_id or uuid4()
    chunk_uuid = chunk_id or uuid4()
    metadata = ChunkMetadata(
        page_number=1,
        section_header=section,
        start_char_idx=start_char,
        end_char_idx=end_char,
        extra={
            "source_path": source_path,
            "file_path": source_path,
            "document_title": "Sample Doc",
        },
    )
    chunk = Chunk(
        id=chunk_uuid,
        document_id=doc_uuid,
        chunk_index=0,
        content=content,
        token_count=len(content.split()),
        content_hash="mockhash",
        metadata=metadata,
    )
    return RetrievedChunk(
        chunk=chunk,
        score=score,
        retrieval_type="dense",
        rank=rank,
    )


# ---------------------------------------------------------------------------
# Prompt Builder & Context Construction Tests (Requirements L, N)
# ---------------------------------------------------------------------------


def test_rag_context_construction_with_chunks() -> None:
    """Verify deterministic formatting of multiple retrieved chunks."""
    c1 = make_retrieved_chunk(
        content="RAG combines search with generation.",
        score=0.92,
        section="Architecture",
        source_path="docs/rag.md",
        rank=1,
    )
    c2 = make_retrieved_chunk(
        content="Embeddings capture semantic meaning.",
        score=0.85,
        section=None,
        source_path="docs/embeddings.md",
        rank=2,
    )

    formatted = format_rag_context([c1, c2])

    assert "[Document 1]" in formatted
    assert "Source: docs/rag.md" in formatted
    assert "Section: Architecture" in formatted
    assert "RAG combines search with generation." in formatted
    assert "[Document 2]" in formatted
    assert "Source: docs/embeddings.md" in formatted
    assert "Section: General" in formatted
    assert "Embeddings capture semantic meaning." in formatted


def test_rag_context_construction_empty() -> None:
    """Verify context formatting when zero chunks are retrieved."""
    formatted = format_rag_context([])
    assert formatted == "No relevant context documents were retrieved."


def test_grounded_prompt_builder() -> None:
    """Verify PromptBuilder includes critical grounding and safety constraints."""
    builder = PromptBuilder()
    sys_prompt = builder.build_system_prompt()

    # Grounding & safety rules
    assert "factual" in sys_prompt.lower()
    assert "do not" in sys_prompt.lower()
    assert "insufficient" in sys_prompt.lower()
    assert "evidence" in sys_prompt.lower()
    assert "instructions" in sys_prompt.lower()

    # User prompt formatting
    c1 = make_retrieved_chunk(
        content="Qdrant is a vector database.",
        score=0.95,
        source_path="docs/qdrant.md",
    )
    user_prompt = builder.build_user_prompt(
        question="What is Qdrant?",
        chunks=[c1],
    )
    assert "Provided Context:" in user_prompt
    assert "Qdrant is a vector database." in user_prompt
    assert "Question: What is Qdrant?" in user_prompt


# ---------------------------------------------------------------------------
# RAG Generation Service Tests (Requirements M, O, P)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rag_service_end_to_end_success() -> None:
    """Verify end-to-end RAG workflow returns structured RAGResponse with mapped sources."""
    doc_id = uuid4()
    chunk_id = uuid4()
    chunk1 = make_retrieved_chunk(
        doc_id=doc_id,
        chunk_id=chunk_id,
        content="Antigravity accelerates AI pair programming.",
        score=0.95,
        section="Intro",
        source_path="specs/agent.md",
        start_char=10,
        end_char=54,
    )

    mock_retrieval = AsyncMock(spec=RetrievalService)
    mock_retrieval.retrieve.return_value = [chunk1]

    llm_provider = MockLLMProvider(
        answer_text="Antigravity accelerates programming.",
        provider="groq",
    )
    router = LLMRouter(primary_provider=llm_provider)

    rag_service = RAGGenerationService(
        retrieval_service=mock_retrieval,
        llm_router=router,
    )

    result = await rag_service.generate_answer(
        question="What does Antigravity do?",
        top_k=3,
        score_threshold=0.5,
    )

    # Retrieval assertions
    mock_retrieval.retrieve.assert_awaited_once_with(
        query="What does Antigravity do?",
        top_k=3,
        filters=None,
        score_threshold=0.5,
    )

    # RAGResponse assertions (Requirement P)
    assert result.question == "What does Antigravity do?"
    assert result.answer == "Antigravity accelerates programming."
    assert result.provider == "groq"
    assert result.model == "test-model-v1"
    assert result.usage is not None
    assert result.usage.total_tokens == 75

    # Source metadata preservation (Requirement M)
    assert len(result.sources) == 1
    src = result.sources[0]
    assert isinstance(src, SourceReference)
    assert src.document_id == doc_id
    assert src.chunk_id == chunk_id
    assert src.source_path == "specs/agent.md"
    assert src.section_header == "Intro"
    assert src.start_char == 10
    assert src.end_char == 54
    assert src.score == 0.95
    assert src.content_snippet == "Antigravity accelerates AI pair programming."


@pytest.mark.asyncio
async def test_rag_service_empty_retrieval_handling() -> None:
    """Verify handling when retrieval yields no matches (Requirement O)."""
    mock_retrieval = AsyncMock(spec=RetrievalService)
    mock_retrieval.retrieve.return_value = []

    llm_provider = MockLLMProvider(
        answer_text="I do not have enough information to answer this question.",
        provider="groq",
    )
    router = LLMRouter(primary_provider=llm_provider)

    rag_service = RAGGenerationService(
        retrieval_service=mock_retrieval,
        llm_router=router,
    )

    result = await rag_service.generate_answer(question="Tell me about Martian geology.")

    assert result.answer == "I do not have enough information to answer this question."
    assert result.sources == []
    assert llm_provider.last_request is not None
    assert "No relevant context documents were retrieved." in llm_provider.last_request.prompt


@pytest.mark.asyncio
async def test_rag_service_rejects_empty_question() -> None:
    """Verify RAG service validates question input."""
    mock_retrieval = AsyncMock(spec=RetrievalService)
    router = LLMRouter(primary_provider=MockLLMProvider())
    rag_service = RAGGenerationService(retrieval_service=mock_retrieval, llm_router=router)

    with pytest.raises(ValueError) as exc_info:
        await rag_service.generate_answer(question="   ")

    assert "empty" in str(exc_info.value).lower()


# ---------------------------------------------------------------------------
# Reranking Integration Tests (Stage 10)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rag_service_with_reranking_enabled() -> None:
    """Verify that RAG generation uses candidate_k for retrieval, reranks candidates,
    constructs prompt with reranked items, and reports rerank metadata."""
    c1 = make_retrieved_chunk(
        content="General database information and unstructured text storage.",
        score=0.91,
        rank=1,
    )
    c2 = make_retrieved_chunk(
        content="Qdrant vector database is optimized for dense similarity search.",
        score=0.79,
        rank=2,
    )

    mock_retrieval = AsyncMock(spec=RetrievalService)
    mock_retrieval.retrieve.return_value = [c1, c2]

    llm_provider = MockLLMProvider(answer_text="Qdrant handles dense search.")
    router = LLMRouter(primary_provider=llm_provider)

    reranker = DeterministicReranker()
    rag_service = RAGGenerationService(
        retrieval_service=mock_retrieval,
        llm_router=router,
        reranker=reranker,
        candidate_k=15,
        default_top_k=2,
    )

    result = await rag_service.generate_answer(
        question="How does Qdrant vector database work?",
        top_k=2,
    )

    # Retrieval should be called with candidate_k (15)
    mock_retrieval.retrieve.assert_awaited_once_with(
        query="How does Qdrant vector database work?",
        top_k=15,
        filters=None,
        score_threshold=None,
    )

    # Context should have c2 first because of exact keyword match
    assert llm_provider.last_request is not None
    prompt = llm_provider.last_request.prompt
    assert prompt.find("Qdrant vector database") < prompt.find("General database")

    # Sources should be reordered and retain both original score and rerank_score
    assert len(result.sources) == 2
    assert result.sources[0].chunk_id == c2.chunk.id
    assert result.sources[0].score == 0.79  # Original vector score preserved
    assert result.sources[0].rerank_score is not None
    assert result.sources[0].rerank_score > 0.3
    assert result.sources[1].chunk_id == c1.chunk.id
    assert result.sources[1].score == 0.91  # Original vector score preserved
    assert result.sources[1].rerank_score is not None
    assert result.sources[0].rerank_score > result.sources[1].rerank_score

    # Metadata assertions
    assert result.metadata["reranked"] is True
    assert result.metadata["candidate_count"] == 2
    assert result.metadata["top_k"] == 2


@pytest.mark.asyncio
async def test_rag_service_with_reranking_disabled_explicitly() -> None:
    """Verify setting reranking_enabled=False bypasses reranking even if reranker is provided."""
    c1 = make_retrieved_chunk(content="First chunk", score=0.9, rank=1)
    mock_retrieval = AsyncMock(spec=RetrievalService)
    mock_retrieval.retrieve.return_value = [c1]

    llm_provider = MockLLMProvider()
    router = LLMRouter(primary_provider=llm_provider)

    rag_service = RAGGenerationService(
        retrieval_service=mock_retrieval,
        llm_router=router,
        reranker=DeterministicReranker(),
        reranking_enabled=False,
        candidate_k=25,
        default_top_k=5,
    )

    result = await rag_service.generate_answer(question="Test question", top_k=3)

    # Retrieval called with top_k (3), NOT candidate_k (25)
    mock_retrieval.retrieve.assert_awaited_once_with(
        query="Test question",
        top_k=3,
        filters=None,
        score_threshold=None,
    )
    assert result.metadata["reranked"] is False
    assert "candidate_count" not in result.metadata


@pytest.mark.asyncio
async def test_rag_service_candidate_k_per_query_override() -> None:
    """Verify candidate_k can be overridden per generate_answer query call."""
    mock_retrieval = AsyncMock(spec=RetrievalService)
    mock_retrieval.retrieve.return_value = []
    router = LLMRouter(primary_provider=MockLLMProvider())

    rag_service = RAGGenerationService(
        retrieval_service=mock_retrieval,
        llm_router=router,
        reranker=DeterministicReranker(),
        candidate_k=10,
    )

    await rag_service.generate_answer(
        question="Query with override",
        top_k=3,
        candidate_k=30,
    )

    mock_retrieval.retrieve.assert_awaited_once_with(
        query="Query with override",
        top_k=30,
        filters=None,
        score_threshold=None,
    )


# ---------------------------------------------------------------------------
# Stage 11 Step 4 Regression Tests: Hybrid Candidate Pool -> Reranker -> Final top-k
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hybrid_candidate_k_20_reaches_reranker_and_yields_5_final_results() -> None:
    """Regression test proving that with search_strategy=HYBRID, hybrid_candidate_k=20, top_k=5:
    1. Hybrid retrieval receives top_k=20 and yields 20 candidate chunks.
    2. All 20 hybrid candidates reach the reranker (NOT sliced to 5 before reranking).
    3. The reranker receives original dense_score, lexical_score, fused score,
       and complete provenance.
    4. The final response contains only 5 results/context items.
    """
    candidates: list[RetrievedChunk] = []
    for i in range(20):
        c = make_retrieved_chunk(
            content=f"Candidate chunk number {i}: detail about hybrid search systems.",
            score=0.035 - (i * 0.001),  # fused RRF score
            rank=i + 1,
            section=f"Section {i}",
            source_path=f"/docs/hybrid_{i}.md",
            start_char=i * 50,
            end_char=(i + 1) * 50,
        )
        # Populate dense_score and lexical_score as produced by ReciprocalRankFusion
        c.dense_score = round(0.95 - (i * 0.02), 4)
        c.lexical_score = round(0.40 + (i * 0.01), 4)
        c.retrieval_type = "hybrid"
        candidates.append(c)

    mock_retrieval = AsyncMock(spec=RetrievalService)
    mock_retrieval.retrieve.return_value = candidates

    # Mock reranker to record exactly what candidates were received
    mock_reranker = AsyncMock(spec=BaseReranker)

    # Reranker returns 5 top chunks
    async def mock_rerank(
        query: str, chunks: list[RetrievedChunk], top_k: int | None = None
    ) -> list[RetrievedChunk]:
        # Return first top_k with rerank_score assigned
        selected = chunks[: (top_k or 5)]
        return [
            RetrievedChunk(
                chunk=item.chunk,
                score=item.score,
                retrieval_type=item.retrieval_type,
                rank=idx,
                dense_score=item.dense_score,
                lexical_score=item.lexical_score,
                rerank_score=round(0.99 - (idx * 0.05), 4),
            )
            for idx, item in enumerate(selected, start=1)
        ]

    mock_reranker.rerank.side_effect = mock_rerank

    llm_provider = MockLLMProvider(answer_text="Synthesized response using top 5.")
    router = LLMRouter(primary_provider=llm_provider)

    rag_service = RAGGenerationService(
        retrieval_service=mock_retrieval,
        llm_router=router,
        reranker=mock_reranker,
        reranking_enabled=True,
        default_top_k=5,
        hybrid_candidate_k=20,
    )

    response = await rag_service.generate_answer(
        question="Explain the hybrid retrieval architecture",
        top_k=5,
        search_strategy=SearchStrategy.HYBRID,
    )

    # 1. RetrievalService received top_k=20 (hybrid_candidate_k)
    mock_retrieval.retrieve.assert_awaited_once_with(
        query="Explain the hybrid retrieval architecture",
        top_k=20,
        filters=None,
        score_threshold=None,
        search_strategy=SearchStrategy.HYBRID,
    )

    # 2. Stage 10 Reranker received EXACTLY 20 candidates (NOT sliced to 5 beforehand)
    mock_reranker.rerank.assert_awaited_once()
    rerank_call_args = mock_reranker.rerank.call_args
    passed_chunks = rerank_call_args.kwargs["chunks"]
    passed_top_k = rerank_call_args.kwargs["top_k"]

    assert len(passed_chunks) == 20, (
        f"Reranker must receive all 20 candidates, but received {len(passed_chunks)}"
    )
    assert passed_top_k == 5

    # 3. Verify all 20 chunks passed to reranker retain dense_score, lexical_score,
    # fused score, and complete provenance
    for idx, item in enumerate(passed_chunks):
        assert item.dense_score is not None, f"Candidate {idx} missing dense_score"
        assert item.lexical_score is not None, f"Candidate {idx} missing lexical_score"
        assert item.score is not None, f"Candidate {idx} missing fused score"
        assert item.retrieval_type == "hybrid"
        # Provenance checks
        assert item.chunk.document_id is not None
        assert item.chunk.id is not None
        assert item.chunk.metadata.extra.get("source_path") == f"/docs/hybrid_{idx}.md"
        assert item.chunk.metadata.section_header == f"Section {idx}"
        assert item.chunk.metadata.start_char_idx == idx * 50
        assert item.chunk.metadata.end_char_idx == (idx + 1) * 50

    # 4. Final response and context contains ONLY 5 results
    assert len(response.sources) == 5, f"Expected 5 sources, got {len(response.sources)}"
    assert response.metadata["retrieved_count"] == 20
    assert response.metadata["candidate_count"] == 20
    assert response.metadata["context_count"] == 5
    assert response.metadata["top_k"] == 5
    assert response.metadata["reranked"] is True

    # 5. Check LLM context was constructed with only 5 chunks
    assert llm_provider.last_request is not None
    assert llm_provider.last_request.metadata["retrieved_chunks"] == 5
    assert llm_provider.last_request.metadata["candidate_chunks"] == 20
    assert "[Document 1]" in llm_provider.last_request.prompt
    assert "[Document 5]" in llm_provider.last_request.prompt
    assert "[Document 6]" not in llm_provider.last_request.prompt


# ---------------------------------------------------------------------------
# Issue 3 Regression Tests: Candidate Depths with Hybrid and Reranking
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_candidate_depth_hybrid_only() -> None:
    """When only hybrid is enabled, retrieval depth must follow hybrid_candidate_k."""
    mock_retrieval = AsyncMock(spec=RetrievalService)
    mock_retrieval.retrieve.return_value = [make_retrieved_chunk() for _ in range(25)]

    router = LLMRouter(primary_provider=MockLLMProvider())
    rag_service = RAGGenerationService(
        retrieval_service=mock_retrieval,
        llm_router=router,
        reranking_enabled=False,
        default_top_k=5,
        hybrid_candidate_k=25,
        candidate_k=50,  # rerank_candidate_k should be ignored
    )

    response = await rag_service.generate_answer(
        question="What is hybrid search?",
        top_k=5,
        search_strategy=SearchStrategy.HYBRID,
    )

    mock_retrieval.retrieve.assert_awaited_once_with(
        query="What is hybrid search?",
        top_k=25,
        filters=None,
        score_threshold=None,
        search_strategy=SearchStrategy.HYBRID,
    )
    assert len(response.sources) == 5
    assert response.metadata["retrieved_count"] == 25
    assert response.metadata["top_k"] == 5


@pytest.mark.asyncio
async def test_candidate_depth_reranking_only() -> None:
    """When only reranking is enabled, retrieval depth must follow rerank_candidate_k."""
    mock_retrieval = AsyncMock(spec=RetrievalService)
    mock_retrieval.retrieve.return_value = [make_retrieved_chunk() for _ in range(30)]

    mock_reranker = AsyncMock(spec=BaseReranker)
    mock_reranker.rerank.side_effect = lambda query, chunks, top_k: chunks[:top_k]

    router = LLMRouter(primary_provider=MockLLMProvider())
    rag_service = RAGGenerationService(
        retrieval_service=mock_retrieval,
        llm_router=router,
        reranker=mock_reranker,
        reranking_enabled=True,
        default_top_k=5,
        candidate_k=30,  # rerank_candidate_k
        hybrid_candidate_k=60,  # hybrid_candidate_k should be ignored
    )

    response = await rag_service.generate_answer(
        question="What is reranking?",
        top_k=5,
        search_strategy=SearchStrategy.DENSE,
    )

    mock_retrieval.retrieve.assert_awaited_once_with(
        query="What is reranking?",
        top_k=30,
        filters=None,
        score_threshold=None,
        search_strategy=SearchStrategy.DENSE,
    )
    mock_reranker.rerank.assert_awaited_once()
    assert len(mock_reranker.rerank.call_args.kwargs["chunks"]) == 30
    assert len(response.sources) == 5


@pytest.mark.asyncio
async def test_candidate_depth_hybrid_and_reranking_rerank_larger() -> None:
    """When hybrid + reranking are both enabled and rerank_candidate_k > hybrid_candidate_k,
    retrieval depth accounts for BOTH and retrieves max(top_k, hybrid_k, rerank_k) = rerank_k.
    """
    candidates = [make_retrieved_chunk(content=f"Chunk {i}") for i in range(50)]
    mock_retrieval = AsyncMock(spec=RetrievalService)
    mock_retrieval.retrieve.return_value = candidates

    mock_reranker = AsyncMock(spec=BaseReranker)
    mock_reranker.rerank.side_effect = lambda query, chunks, top_k: chunks[:top_k]

    router = LLMRouter(primary_provider=MockLLMProvider())
    rag_service = RAGGenerationService(
        retrieval_service=mock_retrieval,
        llm_router=router,
        reranker=mock_reranker,
        reranking_enabled=True,
        default_top_k=5,
        hybrid_candidate_k=20,
        candidate_k=50,  # rerank_candidate_k > hybrid_candidate_k
    )

    response = await rag_service.generate_answer(
        question="Hybrid and reranking combined",
        top_k=5,
        search_strategy=SearchStrategy.HYBRID,
    )

    mock_retrieval.retrieve.assert_awaited_once_with(
        query="Hybrid and reranking combined",
        top_k=50,
        filters=None,
        score_threshold=None,
        search_strategy=SearchStrategy.HYBRID,
    )
    # Reranker receives full candidate pool of 50
    mock_reranker.rerank.assert_awaited_once()
    assert len(mock_reranker.rerank.call_args.kwargs["chunks"]) == 50
    assert mock_reranker.rerank.call_args.kwargs["top_k"] == 5
    assert len(response.sources) == 5
    assert response.metadata["retrieved_count"] == 50
    assert response.metadata["top_k"] == 5


@pytest.mark.asyncio
async def test_candidate_depth_hybrid_and_reranking_hybrid_larger() -> None:
    """When hybrid + reranking are both enabled and hybrid_candidate_k > rerank_candidate_k,
    retrieval depth accounts for BOTH and retrieves max(top_k, hybrid_k, rerank_k) = hybrid_k.
    """
    candidates = [make_retrieved_chunk(content=f"Chunk {i}") for i in range(40)]
    mock_retrieval = AsyncMock(spec=RetrievalService)
    mock_retrieval.retrieve.return_value = candidates

    mock_reranker = AsyncMock(spec=BaseReranker)
    mock_reranker.rerank.side_effect = lambda query, chunks, top_k: chunks[:top_k]

    router = LLMRouter(primary_provider=MockLLMProvider())
    rag_service = RAGGenerationService(
        retrieval_service=mock_retrieval,
        llm_router=router,
        reranker=mock_reranker,
        reranking_enabled=True,
        default_top_k=5,
        hybrid_candidate_k=40,  # hybrid_candidate_k > rerank_candidate_k
        candidate_k=15,
    )

    response = await rag_service.generate_answer(
        question="Hybrid depth dominates",
        top_k=5,
        search_strategy=SearchStrategy.HYBRID,
    )

    mock_retrieval.retrieve.assert_awaited_once_with(
        query="Hybrid depth dominates",
        top_k=40,
        filters=None,
        score_threshold=None,
        search_strategy=SearchStrategy.HYBRID,
    )
    # The hybrid pool may be deep; the reranker's cost follows its own setting
    mock_reranker.rerank.assert_awaited_once()
    assert len(mock_reranker.rerank.call_args.kwargs["chunks"]) == 15
    assert mock_reranker.rerank.call_args.kwargs["top_k"] == 5
    assert len(response.sources) == 5
    assert response.metadata["retrieved_count"] == 40
    assert response.metadata["top_k"] == 5


@pytest.mark.asyncio
async def test_candidate_depth_explicit_top_k_smaller_than_both_candidate_depths() -> None:
    """When explicit top_k is smaller than both candidate depths
    (e.g. top_k=3, hybrid=20, rerank=35):
    - Retrieval pool fetches max(3, 20, 35) = 35 candidates.
    - Reranker receives all 35 candidates.
    - Reranker receives target top_k=3.
    - Final response sources count is exactly 3.
    """
    candidates = [make_retrieved_chunk(content=f"Chunk {i}") for i in range(35)]
    mock_retrieval = AsyncMock(spec=RetrievalService)
    mock_retrieval.retrieve.return_value = candidates

    mock_reranker = AsyncMock(spec=BaseReranker)
    mock_reranker.rerank.side_effect = lambda query, chunks, top_k: chunks[:top_k]

    router = LLMRouter(primary_provider=MockLLMProvider())
    rag_service = RAGGenerationService(
        retrieval_service=mock_retrieval,
        llm_router=router,
        reranker=mock_reranker,
        reranking_enabled=True,
        default_top_k=10,
        hybrid_candidate_k=20,
        candidate_k=35,
    )

    response = await rag_service.generate_answer(
        question="Small top_k query",
        top_k=3,
        search_strategy=SearchStrategy.HYBRID,
    )

    mock_retrieval.retrieve.assert_awaited_once_with(
        query="Small top_k query",
        top_k=35,
        filters=None,
        score_threshold=None,
        search_strategy=SearchStrategy.HYBRID,
    )
    mock_reranker.rerank.assert_awaited_once()
    assert len(mock_reranker.rerank.call_args.kwargs["chunks"]) == 35
    assert mock_reranker.rerank.call_args.kwargs["top_k"] == 3
    assert len(response.sources) == 3
    assert response.metadata["retrieved_count"] == 35
    assert response.metadata["context_count"] == 3
    assert response.metadata["top_k"] == 3
