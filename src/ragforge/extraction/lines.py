"""Positioned lines of a page to blocks: reading order, paragraphs, headings, page furniture.

Shared by PDF text and OCR, which both deliver text fragments with coordinates.
"""

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from statistics import median

_NUMBERED = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,4})\.?\s+[^\W\d_]")
_LISTED = re.compile(
    r"^\s*(?:[-\u2022\u2023\u25aa\u25cf\u25e6\u2013*]|\(?[a-z0-9]{1,2}[.)])\s+\S", re.I
)
# Word processors print second-level bullets as the letter "o".
_BULLET = re.compile(r"^\s*(?:[-\u2022\u2023\u25aa\u25cf\u25e6\u2013*]\s+|o\s+(?=[A-Z0-9]))")
# Dots that lead to the page number in a table of contents.
_LEADER = re.compile(r"(?:\s*\.){4,}")
_DIGITS = re.compile(r"\d+")
_TERMINAL = (".", "!", "?", ":", ";", '"', "\u201d")
# Top and bottom share of a page where running headers and footers are looked for.
_MARGIN = 0.12


@dataclass
class Line:
    text: str
    x0: float
    x1: float
    top: float
    bottom: float
    size: float
    bold: bool = False
    font: str = ""
    # Index of the table on the page that this placeholder line stands for.
    table: int | None = None

    @property
    def height(self) -> float:
        return self.bottom - self.top


@dataclass
class PageLines:
    number: int
    width: float
    height: float
    lines: list[Line] = field(default_factory=list)


def reading_order(lines: Sequence[Line], depth: int = 0) -> list[Line]:
    """Order of a page that may have columns.

    Lines that cross the best column boundary (titles, wide tables) divide the page into
    bands. A band with text columns is read column by column, everything else line by line.
    """
    ordered = sorted(lines, key=lambda line: (round(line.top), line.x0))
    if len(ordered) < 8 or depth > 3:
        return ordered
    left, right = min(li.x0 for li in ordered), max(li.x1 for li in ordered)
    width = right - left
    # A boundary runs just left of where some lines begin.
    candidates = {li.x0 - 1 for li in ordered if 0.15 < (li.x0 - left) / (width or 1) < 0.85}
    if not candidates:
        return ordered
    boundary = min(
        sorted(candidates),
        key=lambda x: (
            sum(li.x0 < x < li.x1 for li in ordered),
            abs(x - (left + right) / 2),
        ),
    )
    if not all(
        _is_column(side)
        for side in (
            [li for li in ordered if li.x1 <= boundary],
            [li for li in ordered if li.x0 >= boundary],
        )
    ):
        return ordered
    result: list[Line] = []
    band: list[Line] = []
    for line in [*ordered, None]:
        if line is not None and not line.x0 < boundary < line.x1:
            band.append(line)
            continue
        sides = [li for li in band if li.x1 <= boundary], [li for li in band if li.x0 >= boundary]
        if all(len(side) > 1 for side in sides):
            result += reading_order(sides[0], depth + 1) + reading_order(sides[1], depth + 1)
        else:
            result += band
        band = []
        if line is not None:
            result.append(line)
    return result


def _is_column(lines: Sequence[Line]) -> bool:
    """Running text fills its column; labels and their values do not."""
    if len(lines) < 4:
        return False
    width = max(li.x1 for li in lines) - min(li.x0 for li in lines)
    # The side of a page with three or four columns still holds several of them.
    return (
        width > 0
        and median(li.x1 - li.x0 for li in lines) >= 0.28 * width
        and median(len(li.text) for li in lines) >= 18
    )


def _signature(line: Line) -> str:
    return _DIGITS.sub("#", " ".join(line.text.casefold().split()))


def remove_page_furniture(pages: Sequence[PageLines]) -> int:
    """Remove headers and footers repeated across pages; returns how many lines went.

    Digits do not count, so "Page 3 of 9" repeats. A line must recur in the margins of at
    least three pages and a third of all pages.
    """

    def marginal(page: PageLines) -> list[Line]:
        return [
            line
            for line in page.lines
            if line.table is None
            and (line.bottom < page.height * _MARGIN or line.top > page.height * (1 - _MARGIN))
        ]

    seen: Counter[str] = Counter()
    for page in pages:
        seen.update({_signature(line) for line in marginal(page)})
    repeated = {s for s, n in seen.items() if n >= 3 and n * 3 >= len(pages)}
    removed = 0
    for page in pages:
        drop = {id(line) for line in marginal(page) if _signature(line) in repeated}
        # Bare page numbers, also in documents too short to show a repetition.
        drop |= {id(li) for li in marginal(page) if _signature(li) in ("#", "page #", "- # -")}
        removed += len(drop)
        page.lines = [line for line in page.lines if id(line) not in drop]
    return removed


def body_style(pages: Sequence[PageLines]) -> tuple[float, str]:
    """Most common text size and font, weighted by the number of characters."""
    sizes: Counter[float] = Counter()
    fonts: Counter[str] = Counter()
    for page in pages:
        for line in page.lines:
            sizes[round(line.size * 2) / 2] += len(line.text)
            fonts[line.font] += len(line.text)
    return (sizes.most_common(1)[0][0], fonts.most_common(1)[0][0]) if sizes else (0.0, "")


def _same_baseline(lines: Sequence[Line]) -> list[Line]:
    """Join neighbouring fragments of one printed line that did not turn out to be columns."""
    joined: list[Line] = []
    for line in lines:
        last = joined[-1] if joined else None
        if (
            last is not None
            and last.table is None
            and line.table is None
            and line.x0 >= last.x1
            and abs((line.top + line.bottom) - (last.top + last.bottom)) <= 0.6 * line.height
        ):
            joined[-1] = replace(
                last,
                text=f"{last.text} {line.text}",
                x1=line.x1,
                top=min(last.top, line.top),
                bottom=max(last.bottom, line.bottom),
                size=max((last, line), key=lambda li: len(li.text)).size,
                bold=last.bold and line.bold,
            )
        else:
            joined.append(line)
    return joined


@dataclass
class TextBlock:
    kind: str  # heading, paragraph, item, table
    text: str
    page: int
    level: int = 0
    table: int | None = None
    # A heading in larger print, not only in bold.
    large: bool = False


def _is_heading(line: Line, body: float, font: str, outline: Mapping[str, int]) -> bool:
    text = line.text.strip()
    if len(text) > 160 or not any(c.isalpha() for c in text) or _BULLET.match(text):
        return False
    if " ".join(text.casefold().split()) in outline:
        return True
    if line.size >= body * 1.15:
        return True
    numbered = _NUMBERED.match(text)
    if numbered and "." in numbered[1] and line.font != font and len(text) <= 100:
        return not text.endswith((".", ",", ";"))
    return (
        line.bold
        and line.size >= body * 0.95
        and len(text) <= 100
        and not text.endswith((".", ",", ";", ":"))
    )


def _join(text: str, more: str) -> str:
    """Append a line; a word hyphenated at the line end becomes whole again."""
    if text.endswith("-") and len(text) > 1 and text[-2].isalpha() and more[:1].islower():
        return text[:-1] + more
    return f"{text} {more}" if text else more


def page_blocks(
    page: PageLines,
    body: float,
    font: str,
    sizes: Sequence[float],
    outline: Mapping[str, int],
) -> list[TextBlock]:
    """Headings, paragraphs, list items and table placeholders of a page in reading order."""
    lines = _same_baseline(reading_order(page.lines))
    gaps = [
        b.top - a.bottom
        for a, b in zip(lines, lines[1:], strict=False)
        if 0 <= b.top - a.bottom < 3 * max(a.height, 1)
    ]
    usual_gap = median(gaps) if gaps else 0.0
    blocks: list[TextBlock] = []
    previous: Line | None = None
    for line in lines:
        text = " ".join(_LEADER.sub(" \u2026 ", line.text).split())
        if line.table is not None:
            blocks.append(TextBlock("table", "", page.number, table=line.table))
            previous = None
            continue
        if not text:
            continue
        heading = _is_heading(line, body, font, outline)
        listed = bool(_LISTED.match(text) or _BULLET.match(text)) and not heading
        last = blocks[-1] if blocks else None
        close = previous is not None and (
            -0.5 * line.height
            <= line.top - previous.bottom
            <= max(usual_gap * 1.6, 0.35 * line.height) + 0.5
        )
        same_style = previous is not None and abs(line.size - previous.size) < 0.6
        if heading:
            numbered = _NUMBERED.match(text)
            if (
                last is not None
                and last.kind == "heading"
                and close
                and same_style
                and previous is not None
                and previous.bold == line.bold
                and not numbered
            ):
                last.text = _join(last.text, text)  # a heading over two lines
            else:
                larger = [s for s in sizes if s > line.size + 0.25]
                level = outline.get(text.casefold(), min(len(larger) + 1, 4))
                if numbered:
                    level = numbered[1].count(".") + 1
                large = line.size >= body * 1.15
                blocks.append(TextBlock("heading", text, page.number, level, large=large))
        elif listed:
            blocks.append(TextBlock("item", _BULLET.sub("", text), page.number))
        elif last is not None and last.kind in ("paragraph", "item") and close and same_style:
            last.text = _join(last.text, text)
        else:
            blocks.append(TextBlock("paragraph", text, page.number))
        previous = line
    return _without_run_in_headings(blocks)


def _without_run_in_headings(blocks: Sequence[TextBlock]) -> list[TextBlock]:
    """Bold openings that fill a line look like headings until the sentence goes on."""
    result: list[TextBlock] = []
    for block in blocks:
        last = result[-1] if result else None
        if (
            last is not None
            and last.kind == "heading"
            and not last.large
            and block.kind == "paragraph"
            and block.text[:1].islower()
        ):
            last.kind, last.level, last.text = "paragraph", 0, _join(last.text, block.text)
        else:
            result.append(block)
    return result


def heading_sizes(pages: Sequence[PageLines], body: float) -> list[float]:
    """Distinct sizes above the body text, largest first."""
    sizes = {round(li.size * 2) / 2 for page in pages for li in page.lines if li.table is None}
    return sorted((s for s in sizes if s >= body * 1.15), reverse=True)


def continues(before: TextBlock, after: TextBlock) -> bool:
    """Whether a paragraph goes on after a page break."""
    return (
        before.kind == after.kind == "paragraph"
        and not before.text.rstrip().endswith(_TERMINAL)
        and after.text[:1].islower()
    )


__all__ = [
    "Line",
    "PageLines",
    "TextBlock",
    "body_style",
    "continues",
    "heading_sizes",
    "page_blocks",
    "reading_order",
    "remove_page_furniture",
]
