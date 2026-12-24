"""M1.8 offline tests: lexical ranking configuration and the relevance harness."""

from uuid import uuid4

import pytest
from benchmarks.relevance import (
    TOPICS,
    build_dataset,
    dedupe_documents,
    recall_at_k,
    reciprocal_rank,
)
from sqlalchemy import func, literal_column
from sqlalchemy.dialects import postgresql

from ragforge.adapters.postgres.retrieval import (
    LEXICAL_RANKINGS,
    MAX_QUERY_LEXEMES,
    PostgresTenantChunkAuthority,
    _query_words,
)
from ragforge.core.config import Settings
from ragforge.domain.models import TenantScope
from ragforge.evaluation.metrics import ndcg_at_k


def _sql(ranking: str, **kw: object) -> str:
    authority = PostgresTenantChunkAuthority(lambda: None, lexical_ranking=ranking, **kw)  # type: ignore[arg-type,return-value]
    scope = TenantScope(
        tenant_id=uuid4(),
        collection_id=uuid4(),
        collection_generation=3,
        vector_dimension=8,
        serving_epoch=7,
    )
    if ranking == "weighted":
        stmt = authority._weighted(
            scope, ["a", "b"], 10, "'a'", searched=1, collection_size=9, also="'a' | 'b'"
        )
    else:
        tsq = func.to_tsquery(literal_column("'simple'::regconfig"), "'a' | 'b'")
        stmt = authority._ranked_matches(scope, tsq, 10)
    return str(stmt.compile(dialect=postgresql.dialect()))


@pytest.mark.parametrize("ranking", LEXICAL_RANKINGS)
def test_every_ranking_keeps_the_serving_filters(ranking: str) -> None:
    sql = _sql(ranking)
    filters = (
        "documents.tenant_id",
        "documents.collection_id",
        "document_versions.status",
        "collections.serving_epoch",
        "collections.active_generation",
        "chunks.generation = documents.active_generation",
        "@@",
    )
    for needle in filters:
        assert needle in sql, (ranking, needle)
    if ranking == "two_stage":
        # Both the candidate query and the outer query are tenant/epoch filtered.
        assert sql.count("collections.serving_epoch") == 2
        # The cheap ts_rank pre-selects inside the candidate subquery, ts_rank_cd orders.
        assert "ORDER BY ts_rank(" in sql and "ORDER BY ts_rank_cd(" in sql
        assert sql.rindex("ORDER BY ts_rank_cd(") > sql.index("ORDER BY ts_rank(")
        assert "lexical_candidates" in sql
    elif ranking == "weighted":
        # Both searches and the loading are filtered; one ts_rank per word, proximity after.
        assert sql.count("collections.serving_epoch") == 3
        assert sql.count(" ts_rank(") == 2
        # Only the word that was not searched for has its count extrapolated.
        assert sql.count("nullif(") == 2
        assert "ts_rank_cd(" in sql
    else:
        assert f"{ranking}(" in sql


def test_query_words_are_ordered_by_rarity() -> None:
    words = _query_words(
        [
            ("everywhere", 0.9, 0.001, 10_000),
            ("some", 0.1, 0.001, 10_000),
            ("new", None, 0.001, 1e4),
        ]
    )
    assert [w.lexeme for w in words] == ["new", "some", "everywhere"]
    assert [w.expected_matches for w in words] == [5, 1000, 9000]
    # Never analyzed (no statistics at all): every word is assumed to be rare.
    unknown = _query_words([("a", None, None, 0), ("b", None, None, 0)])
    assert [w.expected_matches for w in unknown] == [1, 1]
    assert len(_query_words([(f"w{i}", None, None, 0) for i in range(500)])) == MAX_QUERY_LEXEMES


def test_ranking_options_are_validated() -> None:
    with pytest.raises(ValueError):
        PostgresTenantChunkAuthority(lambda: None, lexical_ranking="bm25")  # type: ignore[arg-type,return-value]
    with pytest.raises(ValueError):
        PostgresTenantChunkAuthority(lambda: None, rank_normalization=64)  # type: ignore[arg-type,return-value]
    with pytest.raises(ValueError):
        PostgresTenantChunkAuthority(lambda: None, rerank_candidates=0)  # type: ignore[arg-type,return-value]
    settings = Settings(_env_file=None, lexical_ranking="two_stage")  # type: ignore[call-arg]
    assert settings.lexical_rerank_candidates == 200
    with pytest.raises(ValueError):
        Settings(_env_file=None, lexical_ranking="nope")  # type: ignore[call-arg]


def test_metrics_on_known_rankings() -> None:
    judged = {"focus": 2, "overview": 1}
    assert recall_at_k(["x", "focus", "overview"], judged, 10) == 1.0
    assert recall_at_k(["x", "focus", "overview"], judged, 2) == 0.5
    assert reciprocal_rank(["overview", "x", "focus"], judged) == pytest.approx(1 / 3)
    assert reciprocal_rank(["overview"], judged) == 0.0
    assert ndcg_at_k(["focus", "overview"], judged, 10) == pytest.approx(1.0)
    assert ndcg_at_k(["overview", "focus"], judged, 10) < 1.0
    assert ndcg_at_k(["x"], judged, 10) == 0.0
    assert dedupe_documents(["a", "b", "a", "c"]) == ["a", "b", "c"]


def test_relevance_dataset_is_deterministic_and_well_formed() -> None:
    docs, queries = build_dataset()
    docs2, queries2 = build_dataset()
    assert docs == docs2 and queries == queries2
    paths = [d.source_path for d in docs]
    assert len(paths) == len(set(paths))
    assert len(queries) == 2 * len(TOPICS)
    known = set(paths)
    for q in queries:
        assert set(q.judgments) <= known
        assert sorted(q.judgments.values()) == [1, 2]
        # The topic's own distractor is never judged relevant.
        assert not any("distractor" in p for p in q.judgments)
