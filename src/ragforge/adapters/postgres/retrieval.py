"""PostgreSQL-authoritative tenant retrieval boundary (scope, validation, full-text)."""

import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import and_, func, literal_column, not_, select, text, true, union_all

from ragforge.adapters.postgres.exceptions import translate_postgres_error
from ragforge.adapters.postgres.models import (
    ChunkORM,
    CollectionORM,
    DocumentORM,
    DocumentVersionORM,
)
from ragforge.adapters.postgres.repositories import get_collection, select_active_chunks
from ragforge.adapters.postgres.unit_of_work import PostgresUnitOfWork
from ragforge.domain.enums import DocumentVersionStatus
from ragforge.domain.exceptions import TenantScopeError
from ragforge.domain.models import (
    Chunk,
    ChunkMetadata,
    RetrievedChunk,
    TenantContext,
    TenantScope,
)
from ragforge.ports.retrieval_authority import BaseTenantChunkAuthority

logger = logging.getLogger(__name__)

# Upper bound on query lexemes turned into an OR tsquery (bounds planner/scan cost).
MAX_QUERY_LEXEMES = 64

# Lexical ranking functions (M1.8). Matching (the tenant/collection/generation/epoch
# filters and the OR tsquery) is identical for every choice; only the ORDER differs.
#   ts_rank_cd  cover density: rewards query terms occurring close together.
#   ts_rank     term frequency only: ~8x cheaper on large match sets, ignores proximity.
#   two_stage   ts_rank picks the best ``rerank_candidates`` matches, ts_rank_cd orders
#               them: ts_rank_cd quality at near-ts_rank cost when matches are many.
#   weighted    ts_rank_cd plus each word's ts_rank times its rarity (M2.0). The others treat
#               all words alike, so a chunk full of common query words outranks the only
#               chunk with the rare one. Also searches by the rare words first, which
#               bounds the number of chunks to rank (see ``_weighted_search``). Default.
LEXICAL_RANKINGS = ("ts_rank_cd", "ts_rank", "two_stage", "weighted")
DEFAULT_RERANK_CANDIDATES = 200
# ``weighted``: words are searched, rarest first, while they are expected to match at most
# this many chunks together; a hard limit on the chunks ranked covers wrong estimates.
_EXPECTED_MATCHES = 2_000
_RANKED_MATCHES = 5_000
# The collection size enters a logarithm: counting further would change little.
_COUNTED_CHUNKS = 50_000
# Proximity (0..1) counts this share of the mean word weight of the query. A fixed weight
# would outvote rarity in small collections, where all words are fairly common.
_PROXIMITY_SHARE = 0.5
_RANK_BELOW_ONE = 32  # PostgreSQL rank normalization flag: rank / (rank + 1)

# Word frequencies as sampled by ANALYZE for the planner: the share of chunks (of all
# tenants) containing each of the ~1000 most common words. Two extra array elements follow
# the frequencies; the first is the lowest listed one, an upper bound for unlisted words.
# ``set_config`` (until the end of the transaction) has the search planned for its words:
# after five calls PostgreSQL would switch to a plan for unknown words, 20 times slower.
_LEXEME_STATISTICS = text(
    """
    SELECT l.lexeme,
           s.freqs[array_position(s.words, l.lexeme)] AS frequency,
           s.freqs[cardinality(s.words) + 1] AS lowest_listed,
           (SELECT greatest(reltuples, 0) FROM pg_class WHERE oid = 'chunks'::regclass) AS chunks,
           set_config('plan_cache_mode', 'force_custom_plan', true),
           (SELECT count(*) FROM (
              SELECT 1 FROM chunks WHERE tenant_id = :tenant AND collection_id = :collection
                 AND collection_generation = :generation LIMIT :counted) c) AS collection_size
      FROM unnest(tsvector_to_array(to_tsvector('english', :query))) AS l(lexeme)
      LEFT JOIN (SELECT most_common_elems::text::text[] AS words, most_common_elem_freqs AS freqs
                   FROM pg_stats
                  WHERE schemaname = current_schema() AND tablename = 'chunks'
                    AND attname = 'search_tsv') s ON true
    """
)
# Keys never copied from stored chunk metadata into results (internal identity only).
_INTERNAL_METADATA_KEYS = frozenset(
    {"tenant_id", "collection_id", "collection_generation", "document_generation", "version_id"}
)


def _servable_chunks(scope: TenantScope) -> Any:
    """Active chunks of ``scope`` that may be returned to a client right now.

    Extends the shared active-chunk definition with what serving additionally requires:
    the version is ACTIVE (vectors verified), the collection is not being deleted, and the
    collection epoch still equals the one the request resolved (no mid-request mixing).
    """
    return (
        select_active_chunks(
            scope.tenant_id,
            scope.collection_id,
            DocumentORM.canonical_source_path,
            DocumentORM.title,
        )
        .join(
            DocumentVersionORM,
            and_(
                ChunkORM.tenant_id == DocumentVersionORM.tenant_id,
                ChunkORM.version_id == DocumentVersionORM.id,
            ),
        )
        .where(
            DocumentVersionORM.status == DocumentVersionStatus.ACTIVE.value,
            CollectionORM.status != "deleting",
            CollectionORM.active_generation == scope.collection_generation,
            # Exact epoch, not just the generation number: rejects A -> B -> A switches.
            CollectionORM.serving_epoch == scope.serving_epoch,
        )
    )


@dataclass(frozen=True)
class _QueryWord:
    lexeme: str
    expected_matches: float


def _query_words(rows: Sequence[Any]) -> list[_QueryWord]:
    """Words of a query with the chunks (of all tenants) they should match, rarest first."""
    words = []
    for lexeme, frequency, lowest_listed, chunks, *_ in rows:
        # Unlisted: rarer than the rarest listed word. Never analyzed: assume all are rare.
        share = frequency if frequency is not None else (lowest_listed or 0.0) / 2
        words.append(_QueryWord(lexeme, max(1.0, share * chunks)))
    return sorted(words, key=lambda w: (w.expected_matches, w.lexeme))[:MAX_QUERY_LEXEMES]


def _to_tsquery_text(lexemes: Sequence[str], operator: str = "|") -> str:
    """Quote already-normalized lexemes into a tsquery string (bound as a parameter)."""
    quoted = []
    for lexeme in lexemes[:MAX_QUERY_LEXEMES]:
        escaped = lexeme.replace("\\", "\\\\").replace("'", "''")
        quoted.append(f"'{escaped}'")
    return f" {operator} ".join(quoted)


def _hydrate(row: ChunkORM, source_path: str, title: str) -> Chunk:
    extra = {k: v for k, v in dict(row.extra or {}).items() if k not in _INTERNAL_METADATA_KEYS}
    extra["file_path"] = source_path
    extra["document_title"] = title
    return Chunk(
        id=row.id,
        document_id=row.document_id,
        chunk_index=row.chunk_index,
        content=row.content,
        token_count=row.token_count,
        content_hash=row.content_hash,
        metadata=ChunkMetadata(
            page_number=row.page_number,
            section_header=row.section_header,
            start_char_idx=row.start_char_idx,
            end_char_idx=row.end_char_idx,
            extra=extra,
        ),
    )


class PostgresTenantChunkAuthority(BaseTenantChunkAuthority):
    """Answers "what may this tenant retrieve" from PostgreSQL only."""

    def __init__(
        self,
        uow_factory: Callable[[], PostgresUnitOfWork],
        *,
        lexical_ranking: str = "weighted",
        rank_normalization: int = 0,
        rerank_candidates: int = DEFAULT_RERANK_CANDIDATES,
    ) -> None:
        if lexical_ranking not in LEXICAL_RANKINGS:
            raise ValueError(f"lexical_ranking must be one of {LEXICAL_RANKINGS}")
        if not 0 <= rank_normalization <= 63:
            raise ValueError("rank_normalization is a PostgreSQL bit mask in 0..63")
        if rerank_candidates < 1:
            raise ValueError("rerank_candidates must be positive")
        self._uow_factory = uow_factory
        self._lexical_ranking = lexical_ranking
        self._rank_normalization = rank_normalization
        self._rerank_candidates = rerank_candidates

    async def resolve_scope(self, context: TenantContext) -> TenantScope:
        async with self._uow_factory() as uow:
            col = await get_collection(
                uow.session, tenant_id=context.tenant_id, collection_id=context.collection_id
            )
            space = (
                await uow.embedding_spaces.get_generation_space(
                    col.tenant_id, col.id, col.active_generation
                )
                if col is not None
                else None
            )
            await uow.commit()
        if col is None or col.status == "deleting":
            # Same outcome whether it is missing or owned by someone else.
            raise TenantScopeError("Collection not found for the authenticated tenant.")
        return TenantScope(
            tenant_id=col.tenant_id,
            collection_id=col.id,
            collection_generation=col.active_generation,
            # The serving generation's embedding space decides the query geometry.
            vector_dimension=space.dimension if space is not None else col.vector_dimension,
            embedding_space=space,
            serving_epoch=col.serving_epoch,
        )

    async def authorize_candidates(
        self,
        scope: TenantScope,
        candidates: Sequence[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        ids = list(dict.fromkeys(c.chunk.id for c in candidates))
        if not ids:
            return []
        try:
            async with self._uow_factory() as uow:
                rows = (
                    await uow.session.execute(_servable_chunks(scope).where(ChunkORM.id.in_(ids)))
                ).all()
                await uow.commit()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="retrieval.authorize") from exc

        servable: dict[UUID, Chunk] = {row[0].id: _hydrate(row[0], row[1], row[2]) for row in rows}
        authorized: list[RetrievedChunk] = []
        seen: set[UUID] = set()
        for cand in candidates:
            chunk = servable.get(cand.chunk.id)
            if chunk is None or chunk.id in seen:
                continue
            seen.add(chunk.id)
            authorized.append(cand.model_copy(update={"chunk": chunk}))
        dropped = len(candidates) - len(authorized)
        if dropped:
            # Counts only: never log identifiers or content of rejected candidates.
            logger.debug("Authority dropped %d non-servable retrieval candidate(s).", dropped)
        return authorized

    async def servable_documents(self, scope: TenantScope, paths: Iterable[str]) -> set[str]:
        """Those of ``paths`` with at least one chunk that ``scope`` serves right now."""
        served = _servable_chunks(scope).with_only_columns(DocumentORM.canonical_source_path)
        wanted = DocumentORM.canonical_source_path.in_(sorted(paths))
        try:
            async with self._uow_factory() as uow:
                found = set((await uow.session.scalars(served.where(wanted).distinct())).all())
                await uow.commit()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="retrieval.served") from exc
        return found

    async def lexical_search(
        self,
        scope: TenantScope,
        query: str,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if top_k <= 0 or not query.strip():
            return []
        if self._lexical_ranking == "weighted":
            return await self._weighted_search(scope, query, top_k)
        try:
            async with self._uow_factory() as uow:
                lexemes: list[str] | None = (
                    await uow.session.execute(
                        select(
                            func.tsvector_to_array(
                                func.to_tsvector(literal_column("'english'::regconfig"), query)
                            )
                        )
                    )
                ).scalar_one()
                if not lexemes:
                    await uow.commit()
                    return []
                # Lexemes are already stemmed with the same 'english' config used for
                # search_tsv, so they are matched with the non-normalizing 'simple' config.
                tsquery = func.to_tsquery(
                    literal_column("'simple'::regconfig"), _to_tsquery_text(lexemes)
                )
                stmt = self._ranked_matches(scope, tsquery, top_k)
                rows = (await uow.session.execute(stmt)).all()
                await uow.commit()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="retrieval.lexical_search") from exc

        return self._lexical_results(rows)

    @staticmethod
    def _lexical_results(rows: Sequence[Any]) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk=_hydrate(row[0], row[1], row[2]),
                score=float(row[3]),
                retrieval_type="lexical",
                rank=position,
                lexical_score=float(row[3]),
            )
            for position, row in enumerate(rows, start=1)
        ]

    async def _weighted_search(
        self, scope: TenantScope, query: str, top_k: int
    ) -> list[RetrievedChunk]:
        """Best chunks by proximity plus summed (term frequency x inverse document frequency).

        1. Chunks containing one of the rarest query words, as many words as are expected
           to match ``_EXPECTED_MATCHES`` chunks together. If even the rarest word is more
           common than that, chunks containing all words.
        2. Only if that yields fewer than ``top_k``: also chunks containing any query word.

        The planner's word frequencies cover all tenants, so they only choose which words to
        search first. Scores use the frequencies in the tenant's own collection: what is
        rare elsewhere may be in every chunk of this tenant, and a score must not reveal
        what other tenants store. Beyond the limits, PostgreSQL picks which matches are
        ranked, so a query of only very common words may return different, similarly weak
        matches from run to run.
        """
        try:
            async with self._uow_factory() as uow:
                statistics = await uow.session.execute(
                    _LEXEME_STATISTICS,
                    {
                        "query": query,
                        "tenant": scope.tenant_id,
                        "collection": scope.collection_id,
                        "generation": scope.collection_generation,
                        "counted": _COUNTED_CHUNKS,
                    },
                )
                word_rows = statistics.all()
                words = _query_words(word_rows)
                if not words:
                    await uow.commit()
                    return []
                chosen, expected = [], 0.0
                for word in words:
                    expected += word.expected_matches
                    if expected > _EXPECTED_MATCHES:
                        break
                    chosen.append(word.lexeme)
                everything = [word.lexeme for word in words]
                first = _to_tsquery_text(chosen) if chosen else _to_tsquery_text(everything, "&")
                size = word_rows[0].collection_size
                stmt = self._weighted(
                    scope, everything, top_k, first, searched=len(chosen), collection_size=size
                )
                rows = (await uow.session.execute(stmt)).all()
                if len(rows) < top_k and len(chosen) < len(words):
                    stmt = self._weighted(
                        scope,
                        everything,
                        top_k,
                        first,
                        searched=len(chosen),
                        collection_size=size,
                        also=_to_tsquery_text(everything),
                    )
                    rows = (await uow.session.execute(stmt)).all()
                await uow.commit()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="retrieval.lexical_search") from exc
        return self._lexical_results(rows)

    def _weighted(
        self,
        scope: TenantScope,
        lexemes: Sequence[str],
        top_k: int,
        tsquery: str,
        *,
        searched: int,
        collection_size: int,
        also: str | None = None,
    ) -> Any:
        """Rank the matches of ``tsquery``, completed by matches of ``also``.

        ``tsquery`` finds every chunk with one of the first ``searched`` lexemes.
        """
        simple: Any = literal_column("'simple'::regconfig")
        search_tsv = ChunkORM.search_tsv
        first = search_tsv.op("@@")(func.to_tsquery(simple, tsquery))
        matching = _servable_chunks(scope).with_only_columns(ChunkORM.id, search_tsv)
        found: Any = matching.where(first).limit(max(top_k, _RANKED_MATCHES))
        if also is not None:
            others = search_tsv.op("@@")(func.to_tsquery(simple, also))
            more = matching.where(others, not_(first)).limit(max(top_k, _EXPECTED_MATCHES))
            found = union_all(found, more)
        matches = found.subquery("lexical_matches")
        # The concatenation decompresses the vector once for all words; OFFSET 0 keeps the
        # planner from repeating it in every ts_rank call.
        vectors = (
            select(
                matches.c.id,
                matches.c.search_tsv.op("||")(literal_column("''::tsvector")).label("tsv"),
            )
            .offset(literal_column("0"))
            .subquery("lexical_vectors")
        )
        # One column per word: its frequency rank in the chunk, 0 where it does not occur.
        ranks = (
            select(
                vectors.c.id,
                *(
                    func.ts_rank(
                        vectors.c.tsv,
                        func.to_tsquery(simple, _to_tsquery_text([lexeme])),
                        self._rank_normalization,
                    ).label(f"rank_{i}")
                    for i, lexeme in enumerate(lexemes)
                ),
            )
            .cte("lexical_ranks")
            .prefix_with("MATERIALIZED")
        )
        columns = [ranks.c[f"rank_{i}"] for i in range(len(lexemes))]
        half: Any = literal_column("0.5")

        def weight(index: int, rank: Any) -> Any:
            """BM25 inverse document frequency: close to 0 for a word in every chunk."""
            containing: Any = func.count().filter(rank > 0)
            if index >= searched:
                # Not searched for, so only seen beside other words: extrapolate its share.
                containing = collection_size * containing / func.nullif(func.count(), 0)
            return func.ln(1 + func.greatest(collection_size - containing, 0) / (containing + half))

        weights = select(
            *(weight(i, c).label(f"weight_{i}") for i, c in enumerate(columns))
        ).subquery("lexical_weights")
        weight_columns: list[Any] = list(weights.c)
        rarity: Any = sum(
            (w * c for w, c in zip(weight_columns, columns, strict=True)), literal_column("0.0")
        )
        mean_weight: Any = sum(weight_columns, literal_column("0.0")) / len(lexemes)
        candidates = (
            select(ranks.c.id, rarity.label("rarity"), mean_weight.label("mean_weight"))
            .join(weights, true())
            .order_by(rarity.desc(), ranks.c.id.asc())
            .limit(max(top_k, self._rerank_candidates))
            .subquery("lexical_candidates")
        )
        # Proximity decides between chunks of similar rarity: without it, the best document
        # comes first less often than with ts_rank_cd (benchmarks: ``quality``). ts_rank_cd
        # grows with every repetition; unbounded, repeated common words beat a unique word.
        score = candidates.c.rarity + _PROXIMITY_SHARE * candidates.c.mean_weight * func.ts_rank_cd(
            search_tsv,
            func.to_tsquery(simple, _to_tsquery_text(lexemes)),
            self._rank_normalization | _RANK_BELOW_ONE,
        )
        best = (
            select(candidates.c.id, score.label("rank"))
            .join(ChunkORM, ChunkORM.id == candidates.c.id)
            .order_by(score.desc(), candidates.c.id.asc())
            .limit(top_k)
            .subquery("lexical_best")
        )
        # Re-joined through the servable filter only to load content, titles and paths.
        return (
            _servable_chunks(scope)
            .join(best, best.c.id == ChunkORM.id)
            .add_columns(best.c.rank)
            .order_by(best.c.rank.desc(), ChunkORM.id.asc())
        )

    def _rank(self, function: str, tsquery: Any) -> Any:
        rank_fn = func.ts_rank_cd if function == "ts_rank_cd" else func.ts_rank
        return rank_fn(ChunkORM.search_tsv, tsquery, self._rank_normalization)

    def _ranked_matches(self, scope: TenantScope, tsquery: Any, top_k: int) -> Any:
        """Servable chunks matching ``tsquery``, best first (chunk id breaks ties)."""
        matches = _servable_chunks(scope).where(ChunkORM.search_tsv.op("@@")(tsquery))
        if self._lexical_ranking != "two_stage":
            rank = self._rank(self._lexical_ranking, tsquery)
            return (
                matches.add_columns(rank.label("rank"))
                .order_by(rank.desc(), ChunkORM.id.asc())
                .limit(top_k)
            )
        # Stage 1 bounds the expensive cover-density pass to the best candidates by the
        # cheap frequency rank; the candidate ids are re-joined through the same servable
        # filter, so stage 2 can never surface a chunk stage 1 was not allowed to see.
        prefilter = self._rank("ts_rank", tsquery)
        candidates = (
            matches.with_only_columns(ChunkORM.id)
            .order_by(prefilter.desc(), ChunkORM.id.asc())
            .limit(max(top_k, self._rerank_candidates))
            .subquery("lexical_candidates")
        )
        rank = self._rank("ts_rank_cd", tsquery)
        return (
            _servable_chunks(scope)
            .where(ChunkORM.id.in_(select(candidates.c.id)))
            .add_columns(rank.label("rank"))
            .order_by(rank.desc(), ChunkORM.id.asc())
            .limit(top_k)
        )
