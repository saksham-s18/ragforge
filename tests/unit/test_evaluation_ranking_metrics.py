"""Graded ranking metrics, summaries and uncertainty, against hand-computed values."""

import math
import random

import pytest

from ragforge.evaluation.metrics import (
    average_precision,
    bootstrap_mean_interval,
    duplicate_rate,
    hit_rate_at_k,
    ndcg_at_k,
    paired_randomization_p_value,
    percentile,
    score_ranking,
)


def test_ndcg_with_graded_judgments() -> None:
    judgments = {"a": 2, "b": 1, "c": 0}
    # Gains 1 and 3 at ranks 1 and 3; ideal: 3 and 1 at ranks 1 and 2.
    expected = (1 + 3 / math.log2(4)) / (3 + 1 / math.log2(3))
    assert ndcg_at_k(["b", "x", "a"], judgments, 5) == pytest.approx(expected)
    assert ndcg_at_k(["a", "b"], judgments, 5) == pytest.approx(1.0)
    assert ndcg_at_k(["c", "x"], judgments, 5) == 0.0


def test_average_precision_counts_missing_documents() -> None:
    judgments = {"a": 1, "b": 1, "c": 1}
    assert average_precision(["a", "x", "b"], judgments) == pytest.approx((1 + 2 / 3) / 3)
    # Three relevant documents cannot be among two results: the best list still gets 1.
    assert average_precision(["a", "b"], judgments, k=2) == pytest.approx(1.0)


def test_repeated_documents_add_nothing() -> None:
    judgments = {"a": 1, "b": 1}
    scores = score_ranking(["a", "a", "a", "b"], judgments, [3, 4])
    assert scores["precision@3"] == pytest.approx(1 / 3)
    assert scores["recall@3"] == 0.5
    assert scores["recall@4"] == 1.0
    assert scores["map"] == pytest.approx((1 + 2 / 4) / 2)
    assert scores["ndcg@3"] < ndcg_at_k(["a", "b"], judgments, 3)
    assert max(scores.values()) <= 1.0


def test_mrr_distinguishes_any_from_best_document() -> None:
    scores = score_ranking(["partial", "best"], {"best": 2, "partial": 1}, [2])
    assert (scores["mrr"], scores["mrr_best"]) == (1.0, 0.5)


def test_empty_ranking_scores_zero() -> None:
    assert set(score_ranking([], {"a": 1}, [1, 5]).values()) == {0.0}


def test_all_metrics_stay_between_zero_and_one() -> None:
    rng = random.Random(3)
    for _ in range(200):
        items = [rng.choice("abcdefgh") for _ in range(rng.randint(0, 8))]
        judgments = {c: rng.randint(0, 3) for c in "abcd"} | {"a": 1}
        for name, value in score_ranking(items, judgments, [1, 3, 10]).items():
            assert 0 <= value <= 1 + 1e-12, (name, items, judgments)


@pytest.mark.parametrize("judgments", [{}, {"a": 0}])
def test_questions_without_relevant_documents_are_refused(judgments: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="without relevant items"):
        score_ranking(["a"], judgments, [1])


def test_invalid_cutoffs_are_refused() -> None:
    with pytest.raises(ValueError, match="k_values"):
        score_ranking(["a"], {"a": 1}, [0])
    assert hit_rate_at_k(["a"], {"a": 1}, 0) == 0.0


def test_duplicate_rate() -> None:
    assert duplicate_rate([]) == 0.0
    assert duplicate_rate(["a", "b"]) == 0.0
    assert duplicate_rate(["a", "a", "b", "a"]) == 0.5


def test_percentile_interpolates() -> None:
    assert percentile([], 50) == 0.0
    assert percentile([7], 99) == 7
    assert percentile([4, 1, 3, 2], 50) == 2.5
    assert percentile(range(101), 95) == 95
    with pytest.raises(ValueError):
        percentile([1], 101)


def test_bootstrap_interval_is_reproducible_and_covers_the_mean() -> None:
    values = [0.0, 1.0] * 20
    low, high = bootstrap_mean_interval(values)
    assert (low, high) == bootstrap_mean_interval(values)
    assert 0.3 < low < 0.5 < high < 0.7
    assert bootstrap_mean_interval([0.4] * 5) == (pytest.approx(0.4), pytest.approx(0.4))
    with pytest.raises(ValueError):
        bootstrap_mean_interval([])


def test_randomization_test_exact_values() -> None:
    # Five wins, no loss: only all-plus and all-minus of 32 assignments are as extreme.
    assert paired_randomization_p_value([1.0] * 5) == pytest.approx(2 / 32)
    assert paired_randomization_p_value([0.0] * 9) == 1.0
    assert paired_randomization_p_value([0.5, -0.5]) == 1.0
    # Unchanged questions carry no evidence either way.
    assert paired_randomization_p_value([1.0] * 5 + [0.0] * 50) == pytest.approx(2 / 32)


def test_randomization_test_sampled_for_many_differences() -> None:
    assert paired_randomization_p_value([0.1] * 40) < 0.001
    balanced = [0.1, -0.1] * 20
    assert paired_randomization_p_value(balanced) > 0.9
    assert paired_randomization_p_value([0.1] * 40) > 0  # an estimate never claims certainty
