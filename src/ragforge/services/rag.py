import logging
import time
from collections.abc import Sequence
from typing import Any

from ragforge.core.metrics import PipelineMetrics
from ragforge.domain.enums import AnswerStatus, ClaimStatus, SearchStrategy
from ragforge.domain.models import (
    GenerationRequest,
    LLMUsage,
    RAGResponse,
    RetrievedChunk,
    SourceReference,
    TenantContext,
)
from ragforge.ports.reranker import BaseReranker
from ragforge.services.context import ContextSelection, ContextSelector
from ragforge.services.grounding import (
    REFUSAL,
    BaseClaimVerifier,
    LexicalClaimVerifier,
    build_citations,
    parse_answer,
    split_claims,
)
from ragforge.services.llm_router import LLMRouter
from ragforge.services.prompt import PromptBuilder
from ragforge.services.retrieval import RetrievalService

logger = logging.getLogger(__name__)


class RAGGenerationService:
    """Production RAG orchestration service coordinating retrieval, context construction,
    grounded prompt assembly, multi-provider LLM routing, and source attribution.
    """

    def __init__(
        self,
        retrieval_service: RetrievalService,
        llm_router: LLMRouter,
        prompt_builder: PromptBuilder | None = None,
        reranker: BaseReranker | None = None,
        reranking_enabled: bool | None = None,
        candidate_k: int | None = None,
        default_top_k: int = 5,
        default_temperature: float = 0.0,
        default_max_tokens: int | None = 1024,
        hybrid_candidate_k: int = 20,
        rerank_timeout_seconds: float | None = None,
        metrics: PipelineMetrics | None = None,
        claim_verifier: BaseClaimVerifier | None = None,
        withhold_unsupported: bool = False,
    ) -> None:
        """Initialize the RAG generation service.

        Args:
            retrieval_service: Orchestrator for dense vector search and chunk retrieval.
            llm_router: Routing and fallback manager for LLM provider adapters.
            prompt_builder: Deterministic prompt and context construction helper.
            reranker: Optional second-stage reranker port for candidate refinement.
            reranking_enabled: Optional explicit boolean flag controlling whether reranking
                is active (defaults to True if reranker is provided, else False).
            candidate_k: Default candidate retrieval depth when reranking is active.
            default_top_k: Default number of final context chunks to select.
            default_temperature: Default sampling temperature for generation.
            default_max_tokens: Default maximum output tokens to produce.
            hybrid_candidate_k: Candidate pool size retrieved from hybrid channels.
            rerank_timeout_seconds: Longest wait for the reranker before the retrieval order
                is used instead (default: unlimited).
            metrics: Recorder of the latency and outcome of retrieval, reranking and answers.
            claim_verifier: Checks each sentence of a grounded answer against its documents
                (default: by comparing words; needs a grounded prompt).
            withhold_unsupported: Answer with a refusal when no claim has any support.
        """
        self._claim_verifier = claim_verifier or LexicalClaimVerifier()
        self._withhold_unsupported = withhold_unsupported
        self._context_selector = ContextSelector(
            retrieval_service,
            reranker if reranking_enabled is not False else None,
            rerank_candidate_k=candidate_k,
            hybrid_candidate_k=hybrid_candidate_k,
            rerank_timeout_seconds=rerank_timeout_seconds,
            metrics=metrics,
        )
        self._llm_router = llm_router
        self._metrics = metrics
        self._prompt_builder = prompt_builder or PromptBuilder()
        self._default_top_k = default_top_k
        self._default_temperature = default_temperature
        self._default_max_tokens = default_max_tokens

    async def generate_answer(
        self,
        question: str,
        top_k: int | None = None,
        candidate_k: int | None = None,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
        search_strategy: SearchStrategy | None = None,
        *,
        tenant: TenantContext | None = None,
    ) -> RAGResponse:
        """Execute end-to-end RAG answer synthesis for a user question.

        Args:
            question: User inquiry text.
            top_k: Optional number of context chunks to select (defaults to instance setting).
            candidate_k: Optional candidate retrieval count before reranking or slicing.
            filters: Optional metadata filters applied to vector store retrieval.
            score_threshold: Optional minimum cosine similarity score cutoff.
            temperature: Sampling temperature override.
            max_tokens: Maximum completion tokens override.
            model: Optional model identifier override passed to the provider router.
            search_strategy: Optional search strategy (dense, sparse, hybrid).
            tenant: Authenticated tenant context. When given, retrieval and therefore every
                context chunk and citation are confined to that tenant's collection.

        Returns:
            Structured RAGResponse containing the synthesized answer, application-managed
            source citations, provider metadata, and token usage information.

        Raises:
            ValueError: If the question is empty or consists solely of whitespace.
            LLMError: When all eligible LLM providers fail to generate an answer.
        """
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty or whitespace.")
        started = time.perf_counter()

        # 1. Retrieve candidates, rerank them if configured, keep the best
        selection = await self._context_selector.select(
            cleaned_question,
            top_k if top_k is not None else self._default_top_k,
            candidate_k=candidate_k,
            filters=filters,
            score_threshold=score_threshold,
            search_strategy=search_strategy,
            tenant=tenant,
        )
        response = await self.answer_from_context(
            cleaned_question,
            selection,
            top_k=top_k,
            temperature=temperature,
            max_tokens=max_tokens,
            model=model,
        )
        if self._metrics is not None:
            self._metrics.observe_operation(
                "answer",
                time.perf_counter() - started,
                # Prompt version 1 gives no status.
                outcome=response.status.value if response.status is not None else "ok",
                items=len(response.sources),
            )
        return response

    async def answer_from_context(
        self,
        question: str,
        selection: ContextSelection,
        *,
        top_k: int | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> RAGResponse:
        """Generate an answer from already selected context (second half of an answer).

        Raises:
            LLMError: When all eligible LLM providers fail to generate an answer.
        """
        cleaned_question = question.strip()
        effective_temp = temperature if temperature is not None else self._default_temperature
        effective_max_tokens = max_tokens if max_tokens is not None else self._default_max_tokens
        final_chunks, retrieved_items = selection.chunks, selection.candidates
        logger.info(
            "Selected context (question_chars=%d, candidates=%d, context=%d, reranked=%s)",
            len(cleaned_question),
            len(retrieved_items),
            len(final_chunks),
            selection.reranked,
        )

        # 2. Build application-managed source references (preserving provenance and scores)
        sources: list[SourceReference] = []
        for item in final_chunks:
            chunk = item.chunk
            extra = chunk.metadata.extra or {}
            snippet = (
                chunk.content[:250].strip() + "..."
                if len(chunk.content) > 250
                else chunk.content.strip()
            )
            sources.append(
                SourceReference(
                    document_id=chunk.document_id,
                    chunk_id=chunk.id,
                    source_path=extra.get("file_path") or extra.get("source"),
                    document_title=extra.get("document_title") or extra.get("file_name"),
                    section_header=chunk.metadata.section_header,
                    page_number=chunk.metadata.page_number,
                    start_char_idx=chunk.metadata.start_char_idx,
                    end_char_idx=chunk.metadata.end_char_idx,
                    score=round(item.score, 4),
                    rerank_score=(
                        round(item.rerank_score, 4) if item.rerank_score is not None else None
                    ),
                    content_snippet=snippet,
                )
            )

        grounded = self._prompt_builder.grounded
        if grounded and not final_chunks:
            # Nothing was found: a model has nothing to add to that, and might invent it.
            return RAGResponse(
                question=cleaned_question,
                answer=REFUSAL,
                provider="none",
                model="none",
                status=AnswerStatus.INSUFFICIENT,
                usage=LLMUsage(),
                metadata=self._metadata(selection, top_k) | {"abstained": "no_context"},
            )

        # 3. Assemble grounded prompt and deterministic context
        system_prompt = self._prompt_builder.build_system_prompt()
        user_prompt = self._prompt_builder.build_user_prompt(
            question=cleaned_question,
            chunks=final_chunks,
        )

        # 4. Formulate generation request
        gen_request = GenerationRequest(
            prompt=user_prompt,
            system_prompt=system_prompt,
            model=model,
            temperature=effective_temp,
            max_tokens=effective_max_tokens,
            metadata={
                "retrieved_chunks": len(final_chunks),
                "candidate_chunks": len(retrieved_items),
            },
        )

        # 5. Delegate to LLM provider router
        llm_response = await self._llm_router.generate(gen_request)

        # 6. Return comprehensive RAGResponse
        response = RAGResponse(
            question=cleaned_question,
            answer=llm_response.text,
            sources=sources,
            provider=llm_response.provider,
            model=llm_response.model,
            usage=llm_response.usage,
            metadata=self._metadata(selection, top_k),
        )
        return await self._ground(response, final_chunks) if grounded else response

    def _metadata(self, selection: ContextSelection, top_k: int | None) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "retrieved_count": len(selection.candidates),
            "context_count": len(selection.chunks),
            "top_k": top_k if top_k is not None else self._default_top_k,
            "reranked": selection.reranked,
            "prompt_version": self._prompt_builder.version,
        }
        if self._context_selector.reranking:
            metadata["candidate_count"] = len(selection.candidates)
        if selection.rerank_failure is not None:
            metadata["rerank_failure"] = selection.rerank_failure
        return metadata

    async def _ground(self, response: RAGResponse, chunks: Sequence[RetrievedChunk]) -> RAGResponse:
        """Read status and citations of a reply and check its claims."""
        parsed = parse_answer(response.answer, len(chunks))
        response.answer, response.status = parsed.text, parsed.status
        if parsed.invalid:
            logger.warning("Removed %d citation(s) of unknown documents", len(parsed.invalid))
            response.metadata["invalid_citations"] = len(parsed.invalid)
        if parsed.status == AnswerStatus.INSUFFICIENT:
            response.metadata["abstained"] = "insufficient_evidence"
            return response
        response.citations = build_citations(parsed.cited, chunks)
        response.claims = await self._claim_verifier.verify(split_claims(parsed.text), chunks)
        if (
            self._withhold_unsupported
            and response.claims
            and all(
                claim.status in (ClaimStatus.UNSUPPORTED, ClaimStatus.CONTRADICTORY)
                for claim in response.claims
            )
        ):
            logger.warning("Withheld an answer without any supported claim")
            response.answer, response.status = REFUSAL, AnswerStatus.INSUFFICIENT
            response.citations, response.claims = [], []
            response.metadata["abstained"] = "unsupported_answer"
        return response
