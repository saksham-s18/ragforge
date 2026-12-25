"""What an answer claims, which documents it cites for that, and whether they say so.

Every check here compares words, numbers and negation. It needs no model and no network and
always gives the same result, which makes it a warning light, not a proof: it does not
understand paraphrases (they come out as ``weak``) and cannot know whether a document is
right.
"""

import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from ragforge.domain.enums import AnswerStatus, ClaimStatus
from ragforge.domain.models import AnswerCitation, AnswerClaim, RetrievedChunk

# Share of a sentence's content words that one passage must contain to support it.
SUPPORT_THRESHOLD = 0.7
REFUSAL = "I do not have sufficient information in the provided documents to answer this question."

# Language models like typographic hyphens and apostrophes, documents rarely have them.
_PLAIN = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2212": "-", "\u2019": "'", "\u00ad": None})
_WORD = re.compile(r"[^\W_]+(?:[-_.:/][^\W_]+)*", re.UNICODE)
# "home-office" and "12-hour" are the words of "home office" and "12 hour"; "PR.DS-11" is one name.
_COMPOUND = re.compile(r"(?:\d+|[^\W\d_]+)(?:-[^\W\d_]+)+")
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAUSE = re.compile(r"[,;:]\s|\s(?:and|but|because|therefore)\s")
_CITATION = re.compile(r"\[\s*(?:Document|Doc|Source)?\s*(\d+(?:\s*[,;]\s*\d+)*)\s*\]", re.I)
_LATE_CITATION = re.compile(rf"([.!?])((?:\s*{_CITATION.pattern})+)", re.I)
_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")
_REFUSAL = re.compile(
    r"\b(?:do(?:es)? not|don't|doesn't) (?:have|contain|provide|include) (?:sufficient|enough|any)"
    r"[\w ]{0,30} information\b|\b(?:insufficient|not enough) information\b"
    r"|\b(?:do|does) not have sufficient information\b",
    re.I,
)
# "The documents do not contain the limit for 2025": about the documents, not from them.
_GAP = re.compile(
    r"\b(?:documents?|context|excerpts?|sources?)\b[^.]{0,40}"
    r"\b(?:do(?:es)? not|don't|doesn't)\s+(?:\w+\s+){0,2}"
    r"(?:contain|provide|include|mention|state|specify|give|say)\b",
    re.I,
)
_NEGATION = re.compile(r"\b(?:not|no|never|cannot|without|nobody|nothing|none)\b|n't\b", re.I)
_STOP_WORDS = frozenset(
    "a an and any are as at be been but by can could did do does each for from had has have he "
    "her his how i if in into is it its may might more most must my of on or our shall she should "
    "so some such than that the their them then there these they this those to too under until "
    "very was we were what when where which while who whom why will with would you your "
    "not no never cannot without nobody nothing none".split()
)


def _stem(word: str) -> str:
    for suffix in ("ingly", "edly", "ing", "ies", "ed", "es", "ly", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word[:-1] if word.endswith("e") and len(word) > 4 else word


def content_words(text: str) -> list[str]:
    words = (
        part.casefold()
        for word in _WORD.findall(text.translate(_PLAIN))
        for part in (word.split("-") if _COMPOUND.fullmatch(word) else (word,))
    )
    return [w if any(c.isdigit() for c in w) else _stem(w) for w in words if w not in _STOP_WORDS]


def _exact_terms(words: Sequence[str]) -> set[str]:
    """Numbers and identifiers: a sentence that gets one wrong is wrong."""
    return {w for w in words if any(c.isdigit() for c in w)}


def split_claims(answer: str) -> list[tuple[str, list[int]]]:
    """Sentences of an answer with the numbers of the documents each one cites.

    A sentence without a citation that says what the documents lack is not a claim.
    """
    # "Fact. [1]" cites for the sentence before it.
    text = _LATE_CITATION.sub(lambda m: f"{m.group(2)}{m.group(1)}", answer)
    claims = []
    for part in SENTENCE.split(text):
        cited = [int(n) for match in _CITATION.finditer(part) for n in re.findall(r"\d+", match[1])]
        sentence = " ".join(_BULLET.sub("", _CITATION.sub("", part)).split())
        if content_words(sentence) and (cited or not _GAP.search(sentence.translate(_PLAIN))):
            claims.append((sentence, list(dict.fromkeys(cited))))
    return claims


def is_refusal(answer: str) -> bool:
    """Whether the answer says that the context does not contain the information."""
    return bool(_REFUSAL.search(answer.translate(_PLAIN)))


def _negated(text: str) -> bool:
    return bool(_NEGATION.search(text.translate(_PLAIN)))


def supports(passage: str, claim: str) -> bool:
    """Whether ``passage`` contains the words, every number and the polarity of ``claim``."""
    words = set(content_words(claim))
    available = set(content_words(passage))
    if not words or not _exact_terms(sorted(words)) <= available:
        return False
    if len(words & available) / len(words) < SUPPORT_THRESHOLD:
        return False
    # Compared with the clause that says nearly the same: in "sealed at night and cannot
    # change" the "cannot" does not deny that it is sealed.
    shared, _, closest = max(
        (len(words & set(content_words(part))), -len(part), part)
        for sentence in SENTENCE.split(passage)
        for part in (sentence, *_CLAUSE.split(sentence))
    )
    same_statement = shared / len(words) >= SUPPORT_THRESHOLD
    return not same_statement or _negated(claim) == _negated(closest)


# Share of the words from which on a passage is about the same thing as a claim.
_WEAK_THRESHOLD = 0.4
_STATUS = "|".join(AnswerStatus)
# The agreed line, wherever it stands. Models also add the explanation that the prompt gives in
# brackets, a reason or a citation; what follows the status may be anything but another word.
_STATUS_LINE = re.compile(
    rf"^[ \t*_`>#-]*STATUS[ \t*_`]*[:=]?[ \t*_`(\[\"']*((?i:{_STATUS}))(?![\w-])"
    r"(?:[ \t]*\([^()]{0,300}\)[ \t*_`.]*$|(?![ \t]*\w).*$)",
    re.M,
)
# At the end of a reply also in other spelling, or behind the last sentence.
_STATUS_AT_END = re.compile(
    rf"(?<![\s*_`])[\s*_`]*\bSTATUS\s*[:=][\s*_`]*({_STATUS})[\s*_`.]*(?:\([^()]{{0,300}}\)[\s*_`.]*)?\Z",
    re.I,
)
# A last line that was meant to be the status but names none.
_STATUS_UNKNOWN = re.compile(r"(?:\A|\n)[ \t*_`>#-]*STATUS[ \t*_`]*[:=][^\n]*\Z")
_FOREIGN_CITATION = re.compile(r"\u3010\s*(?:Document\s*)?(\d+)[^\u3011\n]{0,40}\u3011", re.I)
_ANSWER_CITATION = re.compile(rf"(?:(?<!\s)[^\S\n]+|(?<=\n)[^\S\n]+)?{_CITATION.pattern}", re.I)


@dataclass(frozen=True)
class ParsedAnswer:
    """A model's reply without its status line, citations written as ``[1]``."""

    text: str
    status: AnswerStatus
    # Numbers in the order in which they are first cited.
    cited: tuple[int, ...] = ()
    # Numbers the model cited although no such document was given to it.
    invalid: tuple[int, ...] = ()


def _split_status(text: str) -> tuple[str, AnswerStatus | None]:
    """Text without its status lines, and what the last of them says (None: nothing usable)."""
    if lines := list(_STATUS_LINE.finditer(text)):
        text = re.sub(r"\n{3,}", "\n\n", _STATUS_LINE.sub("", text)).strip()
        return text, AnswerStatus(lines[-1][1].lower())
    if match := _STATUS_AT_END.search(text):
        return text[: match.start()].rstrip(), AnswerStatus(match[1].lower())
    return _STATUS_UNKNOWN.sub("", text).rstrip(), None


def parse_answer(reply: str, documents: int) -> ParsedAnswer:
    """Separate a reply into text, status and citations of the ``documents`` it was given."""
    # Some models are trained to cite as \u3010 1\u2020source \u3011.
    text = _FOREIGN_CITATION.sub(r"[\1]", reply).strip()
    # An identifier written with a typographic hyphen would not be found when copied.
    text = text.replace("\u2011", "-")
    text, status = _split_status(text)
    if not text:
        status = AnswerStatus.INSUFFICIENT  # a status without an answer
    elif status is None:
        status = AnswerStatus.INSUFFICIENT if is_refusal(text) else AnswerStatus.ANSWERED
    cited: dict[int, None] = {}
    invalid: dict[int, None] = {}

    def rewrite(match: re.Match[str]) -> str:
        numbers = [int(n) for n in re.findall(r"\d+", match[1])]
        valid = [n for n in numbers if 1 <= n <= documents]
        cited.update(dict.fromkeys(valid))
        invalid.update(dict.fromkeys(n for n in numbers if n not in valid))
        return (" " + "".join(f"[{n}]" for n in valid)) if valid else ""

    text = _ANSWER_CITATION.sub(rewrite, text)
    text = re.sub(r"\] \[(?=\d+\])", "][", text).strip()
    return ParsedAnswer(text or REFUSAL, status, tuple(cited), tuple(invalid))


def passage_of(item: RetrievedChunk) -> str:
    """Text a claim may rest on: the chunk and the title of its document."""
    title = (item.chunk.metadata.extra or {}).get("document_title") or ""
    return f"{title}\n{item.chunk.content}"


def build_citations(
    numbers: Sequence[int], chunks: Sequence[RetrievedChunk]
) -> list[AnswerCitation]:
    """Where the cited documents come from.

    Taken from the retrieved chunks, never from the model: a citation cannot name anything
    that was not found for this tenant and question.
    """
    citations = []
    for number in numbers:
        chunk = chunks[number - 1].chunk
        extra = chunk.metadata.extra or {}
        citations.append(
            AnswerCitation(
                number=number,
                document_id=chunk.document_id,
                chunk_id=chunk.id,
                document_title=extra.get("document_title") or extra.get("file_name"),
                source_path=extra.get("file_path") or extra.get("source"),
                page_number=chunk.metadata.page_number,
                page_end=extra.get("page_end"),
                section_path=extra.get("section_path")
                or ([chunk.metadata.section_header] if chunk.metadata.section_header else []),
            )
        )
    return citations


class BaseClaimVerifier(ABC):
    """Judges the claims of an answer against the documents it was generated from."""

    @abstractmethod
    async def verify(
        self, claims: Sequence[tuple[str, list[int]]], chunks: Sequence[RetrievedChunk]
    ) -> list[AnswerClaim]:
        """One verdict per claim; ``claims`` are sentences with the documents they cite."""


class LexicalClaimVerifier(BaseClaimVerifier):
    """Compares words, numbers and negation of a claim with the documents."""

    async def verify(
        self, claims: Sequence[tuple[str, list[int]]], chunks: Sequence[RetrievedChunk]
    ) -> list[AnswerClaim]:
        passages = [passage_of(item) for item in chunks]
        return [self._judge(text, cited, passages) for text, cited in claims]

    @staticmethod
    def _judge(text: str, cited: list[int], passages: list[str]) -> AnswerClaim:
        cited = [n for n in cited if 1 <= n <= len(passages)]
        evidence = [n for n, passage in enumerate(passages, 1) if supports(passage, text)]
        joined = "\n".join(passages[n - 1] for n in cited)
        if not evidence and len(cited) > 1 and supports(joined, text):
            evidence = cited  # one sentence drawn from several documents
        if evidence:
            # Without a citation, or with a wrong one, the reader cannot check the claim.
            found = bool(set(evidence) & set(cited))
            status = ClaimStatus.SUPPORTED if found else ClaimStatus.WEAK
            return AnswerClaim(text=text, citations=cited, evidence=evidence, status=status)
        against = cited or list(range(1, len(passages) + 1))
        denying = [n for n in against if _denies(passages[n - 1], text)]
        if denying:
            status, evidence = ClaimStatus.CONTRADICTORY, denying
        elif any(_similar(passages[n - 1], text) for n in against):
            status = ClaimStatus.WEAK
        else:
            status = ClaimStatus.UNSUPPORTED
        return AnswerClaim(text=text, citations=cited, evidence=evidence, status=status)


def _similar(passage: str, claim: str) -> bool:
    words = set(content_words(claim))
    available = set(content_words(passage))
    exact = _exact_terms(sorted(words))
    return exact <= available and len(words & available) >= _WEAK_THRESHOLD * max(len(words), 1)


def _denies(passage: str, claim: str) -> bool:
    """Whether a sentence says the same with another number or the opposite polarity."""
    words = set(content_words(claim))
    exact = _exact_terms(sorted(words))
    plain = words - exact
    if len(plain) < 3:
        return False
    for sentence in SENTENCE.split(passage):
        for part in (sentence, *_CLAUSE.split(sentence)):
            available = set(content_words(part))
            if len(plain & available) < 0.8 * len(plain):
                continue
            numbers = _exact_terms(sorted(available))
            if exact and not exact <= available and numbers and len(numbers) <= len(exact):
                return True
            if exact <= available and _negated(claim) != _negated(part):
                return True
    return False


__all__ = [
    "REFUSAL",
    "SENTENCE",
    "SUPPORT_THRESHOLD",
    "BaseClaimVerifier",
    "LexicalClaimVerifier",
    "ParsedAnswer",
    "build_citations",
    "content_words",
    "is_refusal",
    "parse_answer",
    "passage_of",
    "split_claims",
    "supports",
]
