"""Judgments below the document level: does a chunk contain the needed passage?

In a corpus of a few long documents almost every search finds the right document. What a
language model needs is the paragraph or table row, and what a reader needs is its page.
"""

from collections.abc import Sequence
from statistics import fmean

from ragforge.domain.models import EvidenceFact, RetrievedChunk
from ragforge.evaluation.catalog import normalize_question


def found_facts(chunks: Sequence[RetrievedChunk], facts: Sequence[EvidenceFact]) -> list[set[int]]:
    """Per chunk, the facts that it states completely. Markup and punctuation do not count."""
    wanted = [
        [(p.document, f" {normalize_question(p.text)} ") for p in fact.any_of] for fact in facts
    ]
    result = []
    for item in chunks:
        extra = item.chunk.metadata.extra or {}
        document = str(extra.get("file_path") or item.chunk.document_id)
        text = f" {normalize_question(item.chunk.content)} "
        result.append(
            {
                number
                for number, passages in enumerate(wanted)
                if any(path == document and passage in text for path, passage in passages)
            }
        )
    return result


def score_passages(
    found: Sequence[set[int]], facts: int, k_values: Sequence[int]
) -> dict[str, float]:
    """``passage_recall@k``: share of the facts in the first k chunks. ``passage_mrr``."""
    first = next((rank for rank, numbers in enumerate(found, start=1) if numbers), None)
    scores = {"passage_mrr": 1 / first if first else 0.0}
    for k in sorted(set(k_values)):
        scores[f"passage_recall@{k}"] = len(set().union(*found[:k])) / facts
    return scores


def page_accuracy(chunks: Sequence[RetrievedChunk], facts: Sequence[EvidenceFact]) -> float | None:
    """Share of the chunks with evidence whose page range includes the page it is printed on.

    None if no such chunk was found or the documents have no pages.
    """
    correct = []
    for item, numbers in zip(chunks, found_facts(chunks, facts), strict=True):
        extra = item.chunk.metadata.extra or {}
        first = item.chunk.metadata.page_number
        document = str(extra.get("file_path") or item.chunk.document_id)
        text = f" {normalize_question(item.chunk.content)} "
        printed = {
            page
            for number in numbers
            for p in facts[number].any_of
            if p.document == document and f" {normalize_question(p.text)} " in text
            for page in p.pages
        }
        if printed:
            last = int(extra.get("page_end") or first or 0)
            correct.append(first is not None and any(first <= page <= last for page in printed))
    return fmean(correct) if correct else None
