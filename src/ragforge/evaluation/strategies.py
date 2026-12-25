"""Named retrieval strategies of ``ragforge evaluate``."""

from ragforge.core.config import Settings
from ragforge.domain.enums import SearchStrategy
from ragforge.domain.exceptions import EvaluationError
from ragforge.evaluation.experiment import RetrievalStrategy

CONFIGURED = "configured"

_DESCRIBED: tuple[tuple[RetrievalStrategy, str], ...] = (
    (
        RetrievalStrategy(name="dense", search=SearchStrategy.DENSE),
        "Vector search only (the default of a new installation)",
    ),
    (
        RetrievalStrategy(name="lexical", search=SearchStrategy.SPARSE),
        "Full-text search only, ranked by word rarity, frequency and proximity",
    ),
    (
        RetrievalStrategy(
            name="lexical-cover-density",
            search=SearchStrategy.SPARSE,
            lexical_ranking="ts_rank_cd",
        ),
        "Full-text search only, ranked by proximity (the default before M2.0)",
    ),
    (
        RetrievalStrategy(name="hybrid"),
        "Both searches, 20 candidates each, fused by reciprocal rank",
    ),
    (
        RetrievalStrategy(name="hybrid-score", fusion="relative_score", hybrid_candidate_k=50),
        "Both searches, 50 candidates each, fused by relative score",
    ),
    (
        RetrievalStrategy(
            name="hybrid-score-rerank",
            fusion="relative_score",
            hybrid_candidate_k=50,
            reranker="cross_encoder",
            rerank_candidate_k=10,
        ),
        "hybrid-score, its best 10 rescored by a cross-encoder (needs the model)",
    ),
    (
        RetrievalStrategy(name="hybrid-rerank-deterministic", reranker="deterministic"),
        "hybrid, reordered by word overlap",
    ),
    (
        RetrievalStrategy(
            name="hybrid-score-multi-query",
            fusion="relative_score",
            hybrid_candidate_k=50,
            query_expansion="sentences",
        ),
        "hybrid-score, long questions also searched by sentence (experiment only)",
    ),
    (
        RetrievalStrategy(
            name="hybrid-score-adaptive",
            fusion="relative_score",
            hybrid_candidate_k=50,
            adaptive_fusion=True,
        ),
        "hybrid-score, channels weighted by the form of the question (experiment only)",
    ),
    (
        RetrievalStrategy(
            name="hybrid-score-distinct",
            fusion="relative_score",
            hybrid_candidate_k=50,
            drop_near_duplicates=True,
        ),
        "hybrid-score without chunks that repeat a better one (experiment only)",
    ),
)
STRATEGIES = {strategy.name: strategy for strategy, _ in _DESCRIBED}
DESCRIPTIONS = {strategy.name: text for strategy, text in _DESCRIBED} | {
    CONFIGURED: "What the RAGFORGE_* settings of this environment select"
}


def configured_strategy(settings: Settings) -> RetrievalStrategy:
    """The strategy a request without its own options gets in production."""
    reranker = settings.reranker_provider.strip().lower() if settings.reranking_enabled else "none"
    return RetrievalStrategy.model_validate(
        {
            "name": CONFIGURED,
            "search": settings.default_search_strategy,
            "fusion": settings.fusion_strategy,
            "rrf_k": settings.rrf_k,
            "rrf_dense_weight": settings.rrf_dense_weight,
            "rrf_lexical_weight": settings.rrf_lexical_weight,
            "lexical_ranking": settings.lexical_ranking,
            "hybrid_candidate_k": settings.hybrid_candidate_k,
            "rerank_candidate_k": settings.rerank_candidate_k,
            "reranker": reranker,
            "reranker_weight": settings.reranker_weight,
            "reranker_model": settings.reranker_model if reranker == "cross_encoder" else None,
        }
    )


def select_strategies(names: list[str], settings: Settings) -> list[RetrievalStrategy]:
    """Strategies by name.

    Raises:
        EvaluationError: a name is unknown.
    """
    known = {**STRATEGIES, CONFIGURED: configured_strategy(settings)}
    unknown = [name for name in names if name not in known]
    if unknown:
        raise EvaluationError(
            f"Unknown strategy '{unknown[0]}'. Available: {', '.join(sorted(known))}."
        )
    selected = [known[name] for name in dict.fromkeys(names)]
    # Reports must name the model that produced them.
    return [
        s.model_copy(update={"reranker_model": settings.reranker_model})
        if s.reranker == "cross_encoder" and s.reranker_model is None
        else s
        for s in selected
    ]
