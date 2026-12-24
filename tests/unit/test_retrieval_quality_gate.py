"""CI quality gate: ranking must not get worse unnoticed.

Offline and deterministic: the development questions of the handbook, BM25 in memory and
hashing embeddings. The floors are the values measured when they were set minus 0.02. They
notice a defect in chunking, fusion, depth or ranking; they do not say how good real
embeddings are (docs/evaluation.md). After an intended change, raise or lower them here, with
the reason in the commit.
"""

from collections.abc import Sequence
from typing import Any

import pytest

from ragforge.adapters.embeddings.deterministic import DeterministicEmbeddingProvider
from ragforge.adapters.fusion import ReciprocalRankFusion
from ragforge.core.config import Settings
from ragforge.evaluation import catalog
from ragforge.evaluation.backends import memory_backend
from ragforge.evaluation.experiment import ExperimentReport, run_experiment
from ragforge.evaluation.strategies import STRATEGIES

FLOORS = {
    "lexical": {"recall@5": 0.799, "mrr": 0.808, "ndcg@5": 0.743},
    "hybrid": {"recall@5": 0.757, "mrr": 0.727, "ndcg@5": 0.681},
    "hybrid-score": {"recall@5": 0.770, "mrr": 0.770, "ndcg@5": 0.716},
}


async def _measure(*names: str) -> ExperimentReport:
    evaluation_set = catalog.load("handbook/dev")
    provider = DeterministicEmbeddingProvider(dimension=384)
    settings = Settings(_env_file=None)
    async with memory_backend(evaluation_set.documents, provider, settings) as backend:
        return await run_experiment(
            evaluation_set,
            [STRATEGIES[name] for name in names],
            backend.selector_for,
            backend=backend.description,
            k_values=[5],
            top_k=5,
        )


def _below(report: ExperimentReport) -> list[str]:
    return [
        f"{result.strategy.name} {metric} {result.metrics[metric]:.3f} < {floor}"
        for result in report.strategies
        for metric, floor in FLOORS[result.strategy.name].items()
        if result.metrics[metric] < floor
    ]


async def test_ranking_quality_stays_above_the_floors() -> None:
    report = await _measure(*FLOORS)
    assert _below(report) == []
    for result in report.strategies:
        assert (result.judged, result.failed, result.degraded) == (40, 0, 0)
        assert result.duplicate_rate == 0.0


async def test_the_gate_notices_a_fusion_that_ignores_a_channel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gate that cannot fail protects nothing."""
    original = ReciprocalRankFusion.fuse

    def dense_only(self: Any, *, lexical_results: Sequence[Any], **arguments: Any) -> Any:
        return original(self, lexical_results=[], **arguments)

    monkeypatch.setattr(ReciprocalRankFusion, "fuse", dense_only)
    assert _below(await _measure("hybrid"))
