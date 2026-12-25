"""Fusion by relative score."""

from collections.abc import Sequence
from uuid import UUID

from ragforge.domain.models import RetrievedChunk
from ragforge.ports.fusion import BaseScoreFusion


class RelativeScoreFusion(BaseScoreFusion):
    """Weighted sum of each channel's scores, scaled to 0..1 per query.

    Reciprocal rank fusion only sees positions: a lexical hit that contains every rare word
    of the query counts as much as one that barely matched but also came first. Here the best
    result of a channel gets 1, the worst 0 and the others their place in between, so a clear
    winner stays clear. A chunk that a channel did not return gets 0 from it.

    The worst returned result defines 0, so both channels should return more candidates than
    are needed in the end.
    """

    def __init__(self, dense_weight: float = 1.0, lexical_weight: float = 1.0) -> None:
        """Initialize the fusion.

        Args:
            dense_weight: Weight of the dense channel (>= 0).
            lexical_weight: Weight of the lexical channel (>= 0).

        Raises:
            ValueError: If a weight is negative or both are 0.
        """
        if dense_weight < 0 or lexical_weight < 0 or dense_weight + lexical_weight == 0:
            raise ValueError("Fusion weights must be non-negative and not both 0.")
        self.dense_weight = dense_weight
        self.lexical_weight = lexical_weight

    def weighted(self, dense_factor: float, lexical_factor: float) -> BaseScoreFusion:
        return RelativeScoreFusion(
            self.dense_weight * dense_factor, self.lexical_weight * lexical_factor
        )

    @staticmethod
    def _relative(scores: dict[UUID, float]) -> dict[UUID, float]:
        if not scores:
            return {}
        low, high = min(scores.values()), max(scores.values())
        if high <= low:  # one result, or no preference among them
            return dict.fromkeys(scores, 1.0)
        return {key: (score - low) / (high - low) for key, score in scores.items()}

    def fuse(
        self,
        dense_results: Sequence[RetrievedChunk],
        lexical_results: Sequence[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Fuse both channels; the fused score is between 0 and 1.

        Raises:
            ValueError: If top_k is specified and <= 0.
        """
        if top_k is not None and top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}.")
        dense: dict[UUID, float] = {}
        lexical: dict[UUID, float] = {}
        items: dict[UUID, RetrievedChunk] = {}
        for results, scores, channel in (
            (dense_results, dense, "dense_score"),
            (lexical_results, lexical, "lexical_score"),
        ):
            for item in results:
                own = getattr(item, channel)
                # The first occurrence counts if a channel returned a chunk twice.
                scores.setdefault(item.chunk.id, item.score if own is None else own)
                items.setdefault(item.chunk.id, item)
        total = self.dense_weight + self.lexical_weight
        relative_dense, relative_lexical = self._relative(dense), self._relative(lexical)
        fused = {
            key: (
                self.dense_weight * relative_dense.get(key, 0.0)
                + self.lexical_weight * relative_lexical.get(key, 0.0)
            )
            / total
            for key in items
        }
        order = sorted(items, key=lambda key: (-fused[key], str(key)))[:top_k]
        return [
            RetrievedChunk(
                chunk=items[key].chunk,
                score=fused[key],
                retrieval_type="hybrid",
                rank=rank,
                dense_score=dense.get(key),
                lexical_score=lexical.get(key),
            )
            for rank, key in enumerate(order, start=1)
        ]
