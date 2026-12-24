"""Deterministic synthetic corpus and query set.

Everything derives from one seed through ``random.Random`` (never the global RNG), so a
given configuration always yields byte-identical documents, ids and queries. Every
document carries one unique *anchor* token; queries built from it have exactly one
relevant document, which gives an exact correctness oracle for retrieval benchmarks.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from uuid import UUID, uuid5

from benchmarks.config import DatasetConfig

BENCH_NAMESPACE = UUID("6f1b9a52-0c1d-4c4e-9a3a-5b0e1f6c7d10")
_SYLLABLES = (
    "ka ri to ma ne so lu vi de ra po zen tal mor quin bex dar fel gor hap jun kel lom nar "
    "pel rus sil tor ulm var wex yor zan bri cla dro fen gra hil jor kra lin mav nol pra"
).split()


@dataclass(frozen=True)
class SyntheticDocument:
    tenant_index: int
    collection_index: int
    document_index: int
    source_path: str
    title: str
    content: str
    anchor: str

    @property
    def words(self) -> int:
        return len(self.content.split())


@dataclass(frozen=True)
class SyntheticQuery:
    tenant_index: int
    collection_index: int
    text: str
    # The single document that contains the query's anchor token (exact oracle).
    expected_source_path: str


def _vocabulary(rng: random.Random, size: int) -> list[str]:
    words: list[str] = []
    seen: set[str] = set()
    while len(words) < size:
        word = "".join(rng.choice(_SYLLABLES) for _ in range(rng.randint(2, 4)))
        if word not in seen:
            seen.add(word)
            words.append(word)
    return words


def _zipf_weights(size: int, exponent: float = 1.07) -> list[float]:
    return [1.0 / math.pow(rank, exponent) for rank in range(1, size + 1)]


def documents_per_tenant(cfg: DatasetConfig) -> list[int]:
    """Documents per collection for each tenant (uniform, or Zipf-skewed)."""
    if cfg.tenant_skew <= 0 or cfg.tenants == 1:
        return [cfg.documents_per_collection] * cfg.tenants
    weights = _zipf_weights(cfg.tenants, cfg.tenant_skew)
    scale = cfg.documents_per_collection / weights[0]
    return [max(1, round(w * scale)) for w in weights]


def anchor_token(tenant: int, collection: int, document: int, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{tenant}:{collection}:{document}".encode()).hexdigest()
    # Letters only: survives the english text-search configuration unchanged.
    return "anc" + "".join(chr(ord("a") + int(c, 16) % 26) for c in digest[:12])


class SyntheticCorpus:
    """Generates documents lazily and reproducibly."""

    def __init__(self, cfg: DatasetConfig) -> None:
        self.cfg = cfg
        rng = random.Random(cfg.seed)
        self.vocabulary = _vocabulary(rng, cfg.vocabulary_size)
        self._weights = _zipf_weights(len(self.vocabulary))
        self.per_tenant = documents_per_tenant(cfg)

    def tenant_slug(self, tenant: int) -> str:
        return f"bench-t{tenant:03d}-s{self.cfg.seed}"

    def collection_name(self, collection: int) -> str:
        return f"bench_c{collection:02d}"

    def document(
        self, tenant: int, collection: int, index: int, revision: int = 0
    ) -> SyntheticDocument:
        # One independent RNG stream per (document, revision): order-independent output.
        rng = random.Random(f"{self.cfg.seed}:{tenant}:{collection}:{index}:{revision}")
        length = int(
            min(
                self.cfg.words_max,
                max(
                    self.cfg.words_min,
                    rng.lognormvariate(math.log(self.cfg.words_median), self.cfg.words_sigma),
                ),
            )
        )
        body = rng.choices(self.vocabulary, weights=self._weights, k=length)
        anchor = anchor_token(tenant, collection, index, self.cfg.seed)
        # Anchor near the start and in the middle (reachable from one chunk at least).
        body.insert(min(5, len(body)), anchor)
        body.insert(len(body) // 2, anchor)
        paragraphs = []
        step = max(40, length // max(1, rng.randint(2, 6)))
        for start in range(0, len(body), step):
            words = body[start : start + step]
            paragraphs.append(" ".join(words).capitalize() + ".")
        if revision:
            paragraphs.append(f"Revision marker rev{revision}x{anchor}.")
        return SyntheticDocument(
            tenant_index=tenant,
            collection_index=collection,
            document_index=index,
            source_path=f"bench/t{tenant:03d}/c{collection:02d}/doc{index:06d}.md",
            title=f"Synthetic document {tenant}-{collection}-{index}",
            content="\n\n".join(paragraphs),
            anchor=anchor,
        )

    def documents(self, tenant: int, collection: int) -> list[SyntheticDocument]:
        return [self.document(tenant, collection, i) for i in range(self.per_tenant[tenant])]

    def queries(self, tenant: int, collection: int) -> list[SyntheticQuery]:
        rng = random.Random(f"{self.cfg.seed}:queries:{tenant}:{collection}")
        count = self.per_tenant[tenant]
        out: list[SyntheticQuery] = []
        for _ in range(self.cfg.queries_per_collection):
            index = rng.randrange(count)
            doc = self.document(tenant, collection, index)
            # Context words drawn from the target document itself (as a user who has read
            # it would phrase a question); the anchor keeps the oracle exact.
            words = [w for w in doc.content.lower().replace(".", " ").split() if w != doc.anchor]
            filler = rng.sample(words, k=min(3, len(words)))
            out.append(
                SyntheticQuery(
                    tenant_index=tenant,
                    collection_index=collection,
                    text=" ".join([doc.anchor, *filler]),
                    expected_source_path=doc.source_path,
                )
            )
        return out

    def describe(self) -> dict[str, object]:
        """Dataset characteristics recorded with every result."""
        sample = [
            self.document(t, c, i)
            for t in range(self.cfg.tenants)
            for c in range(self.cfg.collections_per_tenant)
            for i in range(min(self.per_tenant[t], 50))
        ]
        words = sorted(d.words for d in sample)
        return {
            "seed": self.cfg.seed,
            "tenants": self.cfg.tenants,
            "collections_per_tenant": self.cfg.collections_per_tenant,
            "documents_per_collection_by_tenant": self.per_tenant,
            "total_documents": sum(self.per_tenant) * self.cfg.collections_per_tenant,
            "vocabulary_size": len(self.vocabulary),
            "sampled_words_per_document": {
                "min": words[0],
                "median": words[len(words) // 2],
                "max": words[-1],
                "sample_size": len(words),
            },
        }


def bench_uuid(*parts: object) -> UUID:
    return uuid5(BENCH_NAMESPACE, ":".join(str(p) for p in parts))
