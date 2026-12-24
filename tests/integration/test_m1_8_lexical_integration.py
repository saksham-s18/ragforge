"""M1.8 live tests: every lexical ranking keeps tenant/generation filtering intact.

Ranking only changes ORDER; these tests pin that the match set, the tenant boundary and
the served generation are identical for ts_rank_cd, ts_rank, two_stage and weighted (with and
without length normalization), and that two_stage reproduces ts_rank_cd exactly while
the match set fits in its candidate pool.
"""

from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import text

from ragforge.adapters.postgres import retrieval
from ragforge.adapters.postgres.retrieval import PostgresTenantChunkAuthority
from ragforge.domain.models import TenantContext
from tests.integration.test_m1_2_hardening_integration import _Env, env
from tests.integration.test_m1_3_tenant_retrieval_integration import _index_all

pytestmark = pytest.mark.integration

__all__ = ["env"]

VARIANTS = [
    ("ts_rank_cd", 0),
    ("ts_rank", 0),
    ("two_stage", 0),
    ("ts_rank_cd", 1),
    ("ts_rank", 1),
    ("two_stage", 1),
    ("weighted", 0),
    ("weighted", 1),
]


async def _search(env: _Env, ctx: TenantContext, query: str, **kw: Any) -> list[Any]:
    authority = PostgresTenantChunkAuthority(env.uow, **kw)
    scope = await authority.resolve_scope(ctx)
    return await authority.lexical_search(scope, query, 50)


@pytest.mark.asyncio
async def test_all_rankings_share_the_tenant_and_generation_filtered_match_set(
    env: _Env,
) -> None:
    ta, tb, ca, cb = uuid4(), uuid4(), uuid4(), uuid4()
    text = "ledger reconciliation protocol"
    for i in range(4):
        await env.ingest_doc(ta, ca, f"a/doc{i}.md", f"{text} alphamarker item{i}")
        await env.ingest_doc(tb, cb, f"b/doc{i}.md", f"{text} betamarker item{i}")
    await _index_all(env)
    # A committed but never activated version: must not be served by any ranking.
    await env.ingest_doc(ta, ca, "a/doc0.md", f"{text} stagedmarker replacement")

    ctx = TenantContext(tenant_id=ta, collection_id=ca)
    reference = await _search(env, ctx, f"{text} stagedmarker betamarker")
    assert len(reference) == 4
    expected = {r.chunk.id for r in reference}
    for ranking, norm in VARIANTS:
        results = await _search(
            env,
            ctx,
            f"{text} stagedmarker betamarker",
            lexical_ranking=ranking,
            rank_normalization=norm,
        )
        assert {r.chunk.id for r in results} == expected, (ranking, norm)
        for r in results:
            assert "alphamarker" in r.chunk.content
            assert str(r.chunk.metadata.extra["file_path"]).startswith("a/")
        assert [r.rank for r in results] == list(range(1, len(results) + 1))
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)
    for ranking, norm in VARIANTS:
        assert (
            await _search(
                env,
                ctx,
                "betamarker stagedmarker",
                lexical_ranking=ranking,
                rank_normalization=norm,
            )
            == []
        )
    await _index_all(env)


@pytest.mark.asyncio
async def test_two_stage_equals_cover_density_within_its_pool_and_bounds_it_beyond(
    env: _Env,
) -> None:
    tid, cid = uuid4(), uuid4()
    # Proximity differs: adjacent terms, terms far apart, repeated scattered terms.
    filler = " ".join(f"filler{i}" for i in range(40))
    contents = [
        "kafka consumer rebalance explained",
        f"kafka {filler} consumer {filler} rebalance",
        f"kafka kafka kafka {filler} consumer consumer {filler} rebalance rebalance",
        "consumer rebalance only",
        "kafka only here",
    ]
    for i, content in enumerate(contents):
        await env.ingest_doc(tid, cid, f"p/doc{i}.md", content)
    await _index_all(env)
    ctx = TenantContext(tenant_id=tid, collection_id=cid)
    query = "kafka consumer rebalance"

    cover = await _search(env, ctx, query, lexical_ranking="ts_rank_cd")
    two = await _search(env, ctx, query, lexical_ranking="two_stage", rerank_candidates=200)
    assert [r.chunk.id for r in two] == [r.chunk.id for r in cover]
    assert [r.score for r in two] == pytest.approx([r.score for r in cover])
    # Every document matching any term is found (the tsquery is an OR of lexemes).
    assert len(cover) == len(contents)

    # A pool smaller than the match set: still a subset of the same match set, ordered
    # by ts_rank_cd, and never more than top_k results.
    small = await _search(env, ctx, query, lexical_ranking="two_stage", rerank_candidates=2)
    assert {r.chunk.id for r in small} <= {r.chunk.id for r in cover}
    scores = [r.score for r in small]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.asyncio
async def test_weighted_ranking_puts_the_only_chunk_with_a_rare_word_first(
    env: _Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M2.0: ts_rank_cd ignores rarity, so repeated common words hid the one right chunk."""
    tid, cid = uuid4(), uuid4()
    common = "quarterly budget report"
    for i in range(12):
        await env.ingest_doc(tid, cid, f"r/doc{i}.md", f"{common} " * 20 + f"variant{i}")
    await env.ingest_doc(tid, cid, "r/target.md", f"{common} mentions zyxwolfram once")
    # Other tenants make this tenant's everyday words rare in the table as a whole. Rarity
    # must be judged by the tenant's own chunks, or its jargon counts like a unique word.
    other, other_collection = uuid4(), uuid4()
    for i in range(80):
        await env.ingest_doc(other, other_collection, f"o/{i}.md", f"notes {i} on gardening")
    await _index_all(env)
    async with env.uow() as uow:
        await uow.session.execute(text("ANALYZE chunks"))
        await uow.commit()
    ctx = TenantContext(tenant_id=tid, collection_id=cid)
    query = f"{common} zyxwolfram"

    async def search(ranking: str, top_k: int = 5) -> list[str]:
        authority = PostgresTenantChunkAuthority(env.uow, lexical_ranking=ranking)
        scope = await authority.resolve_scope(ctx)
        found = await authority.lexical_search(scope, query, top_k)
        assert len({r.chunk.id for r in found}) == len(found)
        return [str(r.chunk.metadata.extra["file_path"]) for r in found]

    assert "r/target.md" not in await search("ts_rank_cd")
    everything = await search("weighted")
    assert everything[0] == "r/target.md" and len(everything) == 5

    # Common words are searched only when the rare one does not fill the result.
    monkeypatch.setattr(retrieval, "_EXPECTED_MATCHES", 10)
    assert await search("weighted", 1) == ["r/target.md"]
    filled = await search("weighted", 13)
    assert filled[0] == "r/target.md" and len(filled) == 13
    # Every word too common: chunks containing all of them first, then the rest.
    monkeypatch.setattr(retrieval, "_EXPECTED_MATCHES", 0)
    assert (await search("weighted"))[0] == "r/target.md"


@pytest.mark.asyncio
async def test_weighted_search_is_planned_for_its_words(env: _Env) -> None:
    """From the sixth call on, PostgreSQL's plan for unknown words took 4 s, not 0.2 s."""
    async with env.session_factory() as session:
        params = {"query": "word", "tenant": uuid4(), "collection": uuid4()}
        await session.execute(
            retrieval._LEXEME_STATISTICS, {**params, "generation": 1, "counted": 10}
        )
        mode = text("SHOW plan_cache_mode")
        assert (await session.execute(mode)).scalar_one() == "force_custom_plan"
        await session.commit()
        # The pooled connection keeps the default for everything else.
        assert (await session.execute(mode)).scalar_one() == "auto"
