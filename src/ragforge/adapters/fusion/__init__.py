"""Multi-retriever score and rank fusion adapters."""

from ragforge.adapters.fusion.relative_score import RelativeScoreFusion
from ragforge.adapters.fusion.rrf import ReciprocalRankFusion
from ragforge.ports.fusion import BaseScoreFusion

FUSION_STRATEGIES = ("rrf", "relative_score")


def build_fusion(
    strategy: str, *, rrf_k: int = 60, dense_weight: float = 1.0, lexical_weight: float = 1.0
) -> BaseScoreFusion:
    """Fusion adapter by its configured name.

    Raises:
        ValueError: The name is unknown or a parameter is invalid.
    """
    if strategy == "rrf":
        return ReciprocalRankFusion(
            k=rrf_k, dense_weight=dense_weight, lexical_weight=lexical_weight
        )
    if strategy == "relative_score":
        return RelativeScoreFusion(dense_weight=dense_weight, lexical_weight=lexical_weight)
    raise ValueError(
        f"Unsupported fusion strategy '{strategy}'. Supported: {', '.join(FUSION_STRATEGIES)}."
    )


__all__ = ["FUSION_STRATEGIES", "ReciprocalRankFusion", "RelativeScoreFusion", "build_fusion"]
