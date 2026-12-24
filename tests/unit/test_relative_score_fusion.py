"""Relative score fusion: scaling, weights, ties and provenance."""

from uuid import UUID

import pytest

from ragforge.adapters.fusion import RelativeScoreFusion, build_fusion
from ragforge.api.dependencies import get_fusion
from ragforge.core.config import Settings
from ragforge.domain.models import Chunk, RetrievedChunk


def _channel(kind: str, *scores: tuple[int, float]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=Chunk(
                id=UUID(int=n),
                document_id=UUID(int=n),
                content=str(n),
                chunk_index=0,
                content_hash="h",
                token_count=1,
            ),
            score=score,
            retrieval_type=kind,
            rank=rank,
            **{f"{kind}_score": score},
        )
        for rank, (n, score) in enumerate(scores, start=1)
    ]


def _ids(results: list[RetrievedChunk]) -> list[int]:
    return [r.chunk.id.int for r in results]


def test_scores_are_scaled_per_channel_and_averaged() -> None:
    dense = _channel("dense", (1, 0.9), (2, 0.8), (3, 0.5))
    lexical = _channel("lexical", (2, 12.0), (4, 2.0))
    fused = RelativeScoreFusion().fuse(dense, lexical)
    assert _ids(fused) == [2, 1, 3, 4]
    assert [r.score for r in fused] == pytest.approx([(0.75 + 1) / 2, 0.5, 0.0, 0.0])
    assert [r.rank for r in fused] == [1, 2, 3, 4]
    assert (fused[0].dense_score, fused[0].lexical_score) == (0.8, 12.0)
    assert (fused[1].dense_score, fused[1].lexical_score) == (0.9, None)
    assert fused[0].retrieval_type == "hybrid"


def test_clear_winners_beat_mediocre_results_of_both_channels() -> None:
    """What reciprocal ranks cannot see: 2 and 3 are far behind 1 and 4 in both channels."""
    dense = _channel("dense", (1, 0.9), (2, 0.3), (3, 0.25), (5, 0.1))
    lexical = _channel("lexical", (4, 30.0), (2, 3.0), (3, 2.0), (5, 1.0))
    assert _ids(build_fusion("relative_score").fuse(dense, lexical, top_k=2)) == [1, 4]
    assert _ids(build_fusion("rrf").fuse(dense, lexical, top_k=2)) == [2, 3]


def test_weights_and_limits() -> None:
    dense, lexical = _channel("dense", (1, 0.9), (2, 0.1)), _channel("lexical", (2, 5), (1, 1))
    assert _ids(RelativeScoreFusion(1, 2).fuse(dense, lexical)) == [2, 1]
    assert _ids(RelativeScoreFusion(2, 1).fuse(dense, lexical)) == [1, 2]
    assert _ids(RelativeScoreFusion().fuse(dense, lexical, top_k=1)) == [1]  # tie: chunk id
    for weights in ((-1, 1), (0, 0)):
        with pytest.raises(ValueError):
            RelativeScoreFusion(*weights)
    with pytest.raises(ValueError):
        RelativeScoreFusion().fuse(dense, lexical, top_k=0)


def test_degenerate_channels() -> None:
    fusion = RelativeScoreFusion()
    assert fusion.fuse([], []) == []
    one = fusion.fuse(_channel("dense", (1, 0.0)), [])
    assert [(r.chunk.id.int, r.score) for r in one] == [(1, 0.5)]
    equal = fusion.fuse(_channel("dense", (2, 0.3), (1, 0.3)), [])
    assert _ids(equal) == [1, 2]
    repeated = fusion.fuse(_channel("dense", (1, 0.9), (2, 0.5), (1, 0.1)), [])
    assert _ids(repeated) == [1, 2]


def test_selected_by_configuration() -> None:
    settings = Settings(
        _env_file=None,
        hybrid_enabled=True,
        fusion_strategy="Relative_Score",
        rrf_dense_weight=0.6,
        rrf_lexical_weight=0.4,
    )
    fusion = get_fusion(settings)
    assert isinstance(fusion, RelativeScoreFusion)
    assert (fusion.dense_weight, fusion.lexical_weight) == (0.6, 0.4)
    with pytest.raises(ValueError, match="Supported: rrf"):
        build_fusion("other")
