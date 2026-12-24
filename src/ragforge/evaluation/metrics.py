"""Information Retrieval (IR) evaluation metrics for RAG retrieval benchmarking.

Provides mathematically rigorous, pure-function implementations of:
- Precision@K
- Recall@K
- Reciprocal Rank (RR) and Mean Reciprocal Rank (MRR)
- Aggregate mean calculations across query distributions
- Graded judgments (``judgments``: item -> grade, 0 = judged irrelevant): Hit Rate@K,
  Average Precision, nDCG@K, and ``score_ranking`` for all of them at once
- Duplicate rate, latency percentiles, bootstrap intervals and a paired randomization test

All functions safely handle edge cases such as empty result sets, missing relevant targets,
K greater than available results, and non-positive K cutoffs without throwing exceptions.
"""

import math
import random
from collections.abc import Hashable, Mapping, Sequence
from statistics import fmean


def precision_at_k[T](
    retrieved: Sequence[T],
    relevant: set[T] | Sequence[T],
    k: int,
) -> float:
    """Compute Precision@K for a retrieved ranking and set of relevant target items.

    Precision@K measures the proportion of retrieved documents in the top-K ranking
    that are relevant:

        Precision@K = (number of relevant items in top K) / K

    Args:
        retrieved: Ordered sequence of retrieved item identifiers (rank 1 to N).
        relevant: Collection or set of ground-truth relevant item identifiers.
        k: Ranking cutoff threshold.

    Returns:
        Precision@K value in the range [0.0, 1.0]. Returns 0.0 if k <= 0, retrieved
        is empty, or no relevant items exist.
    """
    if k <= 0 or not retrieved:
        return 0.0

    rel_set = set(relevant)
    if not rel_set:
        return 0.0

    top_k = retrieved[:k]
    hits = sum(1 for item in top_k if item in rel_set)
    return hits / float(k)


def recall_at_k[T](
    retrieved: Sequence[T],
    relevant: set[T] | Sequence[T],
    k: int,
    total_relevant: int | None = None,
) -> float:
    """Compute Recall@K for a retrieved ranking and set of relevant target items.

    Recall@K measures the proportion of all relevant documents that appear in the
    top-K retrieved results:

        Recall@K = (number of unique relevant items in top K) / (total relevant items)

    Args:
        retrieved: Ordered sequence of retrieved item identifiers (rank 1 to N).
        relevant: Collection or set of ground-truth relevant item identifiers.
        k: Ranking cutoff threshold.
        total_relevant: Optional ground-truth denominator override. If omitted,
            len(set(relevant)) is used.

    Returns:
        Recall@K value in the range [0.0, 1.0]. Returns 0.0 if k <= 0, retrieved
        is empty, or total expected relevant items is 0.
    """
    if k <= 0 or not retrieved:
        return 0.0

    rel_set = set(relevant)
    denominator = total_relevant if total_relevant is not None else len(rel_set)
    if denominator <= 0:
        return 0.0

    top_k = retrieved[:k]
    # Unique relevant items retrieved in top K
    hits = len(set(top_k) & rel_set)
    return min(1.0, hits / float(denominator))


def reciprocal_rank[T](
    retrieved: Sequence[T],
    relevant: set[T] | Sequence[T],
    k: int | None = None,
) -> float:
    """Compute Reciprocal Rank (RR) for a retrieved ranking and relevant targets.

    RR evaluates the rank position of the FIRST relevant item in the ranking:

        RR = 1 / rank_of_first_relevant_item

    If no relevant item is found within the retrieved list (or within top K if specified),
    the score is 0.0.

    Args:
        retrieved: Ordered sequence of retrieved item identifiers (rank 1 to N).
        relevant: Collection or set of ground-truth relevant item identifiers.
        k: Optional cutoff threshold. If specified, only ranks <= k are considered.

    Returns:
        Reciprocal Rank in the range [0.0, 1.0]. Returns 0.0 if no relevant items
        are found or if k <= 0.
    """
    if k is not None and k <= 0:
        return 0.0

    rel_set = set(relevant)
    if not rel_set or not retrieved:
        return 0.0

    candidates = retrieved[:k] if k is not None else retrieved
    for rank, item in enumerate(candidates, start=1):
        if item in rel_set:
            return 1.0 / float(rank)

    return 0.0


def mean_reciprocal_rank(reciprocal_ranks: Sequence[float]) -> float:
    """Compute Mean Reciprocal Rank (MRR) across a collection of per-query RR values.

    Args:
        reciprocal_ranks: Sequence of individual query RR scores.

    Returns:
        Mean RR value in the range [0.0, 1.0]. Returns 0.0 if reciprocal_ranks is empty.
    """
    if not reciprocal_ranks:
        return 0.0
    return sum(reciprocal_ranks) / float(len(reciprocal_ranks))


def mean_precision_at_k(precisions: Sequence[float]) -> float:
    """Compute Mean Precision@K across multiple evaluated queries."""
    if not precisions:
        return 0.0
    return sum(precisions) / float(len(precisions))


def mean_recall_at_k(recalls: Sequence[float]) -> float:
    """Compute Mean Recall@K across multiple evaluated queries."""
    if not recalls:
        return 0.0
    return sum(recalls) / float(len(recalls))


# -------------------------------------------------------------------------
# Binary relevance array variants (e.g. [True, False, False, True, ...])
# -------------------------------------------------------------------------


def precision_at_k_binary(relevance: Sequence[bool | int], k: int) -> float:
    """Compute Precision@K given a pre-computed binary relevance sequence.

    Args:
        relevance: Sequence where True/1 indicates the candidate at that rank is relevant.
        k: Cutoff rank.

    Returns:
        Precision@K score.
    """
    if k <= 0 or not relevance:
        return 0.0
    hits = sum(1 for r in relevance[:k] if r)
    return hits / float(k)


def recall_at_k_binary(
    relevance: Sequence[bool | int],
    total_relevant: int,
    k: int,
) -> float:
    """Compute Recall@K given a pre-computed binary relevance sequence.

    Args:
        relevance: Sequence where True/1 indicates the candidate at that rank is relevant.
        total_relevant: Total number of ground-truth relevant items.
        k: Cutoff rank.

    Returns:
        Recall@K score.
    """
    if k <= 0 or not relevance or total_relevant <= 0:
        return 0.0
    hits = sum(1 for r in relevance[:k] if r)
    return min(1.0, hits / float(total_relevant))


def reciprocal_rank_binary(
    relevance: Sequence[bool | int],
    k: int | None = None,
) -> float:
    """Compute Reciprocal Rank (RR) given a pre-computed binary relevance sequence.

    Args:
        relevance: Sequence where True/1 indicates the candidate at that rank is relevant.
        k: Optional cutoff rank.

    Returns:
        Reciprocal Rank score.
    """
    if k is not None and k <= 0:
        return 0.0
    candidates = relevance[:k] if k is not None else relevance
    for rank, r in enumerate(candidates, start=1):
        if r:
            return 1.0 / float(rank)
    return 0.0


# -------------------------------------------------------------------------
# Graded judgments (item -> grade). The rank of an item is its position in the
# ranking as returned; an item that appears again adds nothing the second time.
# -------------------------------------------------------------------------


def _first_grades[T: Hashable](
    ranked: Sequence[T], judgments: Mapping[T, int], k: int | None
) -> list[int]:
    """Grade per position, 0 for unjudged items and for repetitions."""
    seen: set[T] = set()
    grades: list[int] = []
    for item in ranked if k is None else ranked[: max(k, 0)]:
        grades.append(0 if item in seen else max(judgments.get(item, 0), 0))
        seen.add(item)
    return grades


def _relevant_count[T: Hashable](judgments: Mapping[T, int]) -> int:
    return sum(1 for grade in judgments.values() if grade > 0)


def hit_rate_at_k[T: Hashable](ranked: Sequence[T], judgments: Mapping[T, int], k: int) -> float:
    """1.0 if any relevant item is among the first ``k``, else 0.0."""
    return 1.0 if any(_first_grades(ranked, judgments, k)) else 0.0


def average_precision[T: Hashable](
    ranked: Sequence[T], judgments: Mapping[T, int], k: int | None = None
) -> float:
    """Mean of the precision at the rank of each relevant item; its mean over queries is MAP.

    Relevant items that were not returned count as precision 0, so the divisor is the number
    of relevant items, not of those found. With a cutoff, more than ``k`` relevant items can
    never all be found; the divisor is then ``k``, which keeps 1.0 reachable.
    """
    total = _relevant_count(judgments)
    if k is not None:
        total = min(total, max(k, 0))
    if total == 0:
        return 0.0
    found = 0
    precision_sum = 0.0
    for position, grade in enumerate(_first_grades(ranked, judgments, k), start=1):
        if grade > 0:
            found += 1
            precision_sum += found / position
    return precision_sum / total


def ndcg_at_k[T: Hashable](ranked: Sequence[T], judgments: Mapping[T, int], k: int) -> float:
    """Normalized discounted cumulative gain with gain ``2^grade - 1`` and a log2 discount.

    The ideal ranking lists all judged items by descending grade. For binary judgments the
    value equals that of the linear gain used by trec_eval.
    """

    def dcg(grades: Sequence[int]) -> float:
        return sum(
            (2.0**grade - 1.0) / math.log2(position + 1)
            for position, grade in enumerate(grades, start=1)
        )

    ideal = dcg(sorted((max(g, 0) for g in judgments.values()), reverse=True)[: max(k, 0)])
    return dcg(_first_grades(ranked, judgments, k)) / ideal if ideal > 0 else 0.0


def score_ranking[T: Hashable](
    ranked: Sequence[T], judgments: Mapping[T, int], k_values: Sequence[int]
) -> dict[str, float]:
    """Every ranking metric of one query. The query must have a relevant item.

    ``mrr`` counts any relevant item; ``mrr_best`` only items of the highest grade the query
    has, the difference between "something useful first" and "the best document first".

    Raises:
        ValueError: without a relevant item every metric would be 0 for any system. Such
            queries measure something else (whether nothing is returned) and must not be
            averaged with the others.
    """
    if _relevant_count(judgments) == 0:
        raise ValueError("Ranking metrics are undefined for a query without relevant items.")
    if not k_values or any(k <= 0 for k in k_values):
        raise ValueError(f"k_values must be non-empty positive integers, got {list(k_values)}")
    relevant = {item for item, grade in judgments.items() if grade > 0}
    top = max(judgments.values())
    best = {item for item, grade in judgments.items() if grade == top}
    scores = {
        "mrr": reciprocal_rank(ranked, relevant),
        "mrr_best": reciprocal_rank(ranked, best),
        "map": average_precision(ranked, judgments),
    }
    for k in sorted(set(k_values)):
        grades = _first_grades(ranked, judgments, k)
        scores[f"recall@{k}"] = recall_at_k(ranked, relevant, k)
        scores[f"precision@{k}"] = sum(1 for grade in grades if grade > 0) / k
        scores[f"hit_rate@{k}"] = 1.0 if any(grades) else 0.0
        scores[f"ndcg@{k}"] = ndcg_at_k(ranked, judgments, k)
    return scores


def duplicate_rate[T: Hashable](items: Sequence[T]) -> float:
    """Share of results that repeat an earlier one; 0.0 for an empty list."""
    return 1.0 - len(set(items)) / len(items) if items else 0.0


# -------------------------------------------------------------------------
# Summaries and uncertainty
# -------------------------------------------------------------------------


def percentile(values: Sequence[float], q: float) -> float:
    """Percentile ``q`` (0..100) with linear interpolation between the closest ranks."""
    if not 0 <= q <= 100:
        raise ValueError(f"q must be between 0 and 100, got {q}")
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    lower = math.floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def bootstrap_mean_interval(
    values: Sequence[float], *, confidence: float = 0.95, resamples: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean. Same input and seed, same interval."""
    if not values:
        raise ValueError("At least one value is required.")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}")
    rng = random.Random(seed)  # noqa: S311 - resampling, not security
    means = [fmean(rng.choices(values, k=len(values))) for _ in range(resamples)]
    tail = (1 - confidence) / 2 * 100
    return percentile(means, tail), percentile(means, 100 - tail)


def paired_randomization_p_value(
    differences: Sequence[float], *, resamples: int = 5000, seed: int = 0
) -> float:
    """Two-sided p-value for "both systems are equally good" from per-query differences.

    If the systems were interchangeable, the sign of every difference would be a coin toss.
    The result is the share of random sign assignments with a mean at least as far from 0.
    All assignments are enumerated when there are few enough of them.
    """
    nonzero = [d for d in differences if d != 0]
    if not nonzero:
        return 1.0
    observed = abs(sum(nonzero)) - 1e-12
    if 2 ** len(nonzero) <= resamples:
        extreme = sum(
            abs(sum(d if mask >> i & 1 else -d for i, d in enumerate(nonzero))) >= observed
            for mask in range(2 ** len(nonzero))
        )
        return float(extreme / 2 ** len(nonzero))
    rng = random.Random(seed)  # noqa: S311 - resampling, not security
    extreme = 0
    for _ in range(resamples):
        signs = rng.getrandbits(len(nonzero))
        total = sum(d if signs >> i & 1 else -d for i, d in enumerate(nonzero))
        extreme += abs(total) >= observed
    # The observed assignment is one of the possible ones, so the estimate is never 0.
    return (extreme + 1) / (resamples + 1)
