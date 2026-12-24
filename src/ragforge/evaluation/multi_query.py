"""Experiment: search a long question also sentence by sentence.

Not part of production: it did not improve ranking on the development questions and
multiplies the query embeddings (docs/evaluation.md). It stays here so that the result can be
reproduced and other expansions compared under the same conditions.
"""

import asyncio
import re
from dataclasses import replace
from typing import Any
from uuid import UUID

from ragforge.domain.models import RetrievedChunk
from ragforge.services.context import ContextSelection, ContextSelector

MAX_QUERIES = 6


def split_question(question: str) -> list[str]:
    """The question itself, then its sentences if it has several."""
    whole = " ".join(question.split())
    sentences = [s for s in re.split(r"(?<=[.?!])\s+", whole) if s]
    return [whole, *sentences[: MAX_QUERIES - 1]] if len(sentences) > 1 else [whole]


class MultiQuerySelector:
    """Adds the mean score of the single sentences to the score of the whole question."""

    def __init__(self, selector: ContextSelector) -> None:
        self._selector = selector

    async def select(self, question: str, top_k: int, **options: Any) -> ContextSelection:
        queries = split_question(question)
        if len(queries) == 1:
            return await self._selector.select(question, top_k, **options)
        whole, *parts = await asyncio.gather(
            *(self._selector.select(query, top_k, **options) for query in queries)
        )
        totals: dict[UUID, float] = {}
        items: dict[UUID, RetrievedChunk] = {}
        for selection, weight in [(whole, 1.0), *((part, 1 / len(parts)) for part in parts)]:
            for item in selection.candidates:
                totals[item.chunk.id] = totals.get(item.chunk.id, 0.0) + weight * item.score
                items.setdefault(item.chunk.id, item)
        order = sorted(items, key=lambda key: (-totals[key], str(key)))
        merged = [
            items[key].model_copy(update={"score": totals[key], "rank": rank})
            for rank, key in enumerate(order, start=1)
        ]
        return replace(whole, chunks=merged[:top_k], candidates=merged)
