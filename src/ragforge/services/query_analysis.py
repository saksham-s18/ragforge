"""What a question looks like, and what follows from that for hybrid search.

Dense search understands paraphrases but blurs identifiers; full-text search is the other way
round. The analysis is a handful of rules on the question's own text: deterministic, free, and
independent of any document. It changes how much each channel counts, never what a tenant may
see. Only ``ragforge evaluate`` uses it: on the measured question sets it changed nothing.
"""

import re
from dataclasses import dataclass
from enum import StrEnum

_QUOTED = re.compile(r"[\"\u201c\u201d]([^\"\u201c\u201d]{2,80})[\"\u201c\u201d]")
# HLD-4012, PR.DS-11, 800-63B, v2.1, foo_bar, getUser: words nobody paraphrases.
_IDENTIFIER = re.compile(
    r"(?<![\w.])(?=[\w./-]*\d)(?=[\w./-]*[A-Za-z_./-])[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)*"
    r"(?![\w])"
    r"|\b[A-Za-z]+_[A-Za-z0-9_]+\b"
    r"|\b[a-z]+[A-Z][A-Za-z0-9]+\b"
    r"|\b[A-Z]{2,} \d+(?:\.\d+)+\b"
)
_ORDINAL = re.compile(r"\d+(?:st|nd|rd|th|s)", re.I)
_WORD = re.compile(r"\w+")
_ASKING = frozenset(
    "am are can could did do does how is may must should was were what when where which who "
    "whose why will would".split()
)


class QueryKind(StrEnum):
    IDENTIFIER = "identifier"
    KEYWORDS = "keywords"
    QUESTION = "question"
    NARRATIVE = "narrative"


@dataclass(frozen=True)
class QueryProfile:
    kind: QueryKind
    identifiers: tuple[str, ...] = ()
    quoted: tuple[str, ...] = ()
    words: int = 0

    @property
    def channel_weights(self) -> tuple[float, float]:
        """Factors for the dense and the lexical channel."""
        return _WEIGHTS[self.kind]


_WEIGHTS = {
    QueryKind.IDENTIFIER: (1.0, 1.5),
    QueryKind.KEYWORDS: (1.0, 1.0),
    QueryKind.QUESTION: (1.0, 1.0),
    QueryKind.NARRATIVE: (1.5, 1.0),
}
# From this length on, a text describes a situation; most of its words are not in the answer.
_NARRATIVE_WORDS = 25


def analyze_query(text: str) -> QueryProfile:
    """Classify a question by its form."""
    words = _WORD.findall(text)
    identifiers = tuple(
        dict.fromkeys(
            found
            for found in _IDENTIFIER.findall(text)
            if not _ORDINAL.fullmatch(found) and not found.replace(".", "").isdigit()
        )
    )
    quoted = tuple(dict.fromkeys(q.strip() for q in _QUOTED.findall(text) if q.strip()))
    if len(words) >= _NARRATIVE_WORDS:
        kind = QueryKind.NARRATIVE
    elif identifiers or quoted:
        kind = QueryKind.IDENTIFIER
    elif len(words) <= 4 and not _ASKING & {w.casefold() for w in words}:
        kind = QueryKind.KEYWORDS
    else:
        kind = QueryKind.QUESTION
    return QueryProfile(kind, identifiers, quoted, len(words))
