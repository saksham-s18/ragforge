"""Results of an extraction and the builder every parser writes its blocks to."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ragforge.domain.layout import (
    BlockKind,
    DocumentLayout,
    LayoutBlock,
    PageStart,
    TableInfo,
)

# Part of the content hash of extracted documents: raise it when a parser starts to produce
# other output, so that unchanged files are indexed again.
EXTRACTION_VERSION = 1

# Not storable in PostgreSQL text, or invisible to a reader but not to a model: bidirectional
# overrides, zero-width spaces and Unicode tags are used to hide instructions in documents.
_UNWANTED = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u2060\ufeff\u202a-\u202e\u2066-\u2069"
    "\ud800-\udfff\U000e0000-\U000e007f]"
)
_SPACES = re.compile(r"[^\S\n]+")
_MAX_TABLE_COLUMNS = 64
_MAX_CAPTION = 300


class ExtractionLimits(BaseModel):
    """Bounds of one extraction."""

    model_config = ConfigDict(frozen=True)

    max_file_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    max_pages: int = Field(default=500, gt=0)
    max_chars: int = Field(default=2_000_000, gt=0)
    # Paragraphs, headings, lists and tables. Each costs the process that receives the result
    # about 1 KB, and that process has no memory limit of its own.
    max_blocks: int = Field(default=50_000, gt=0)
    # Unpacked size of a DOCX (a ZIP archive): stops decompression bombs before parsing.
    max_unpacked_bytes: int = Field(default=200 * 1024 * 1024, gt=0)
    timeout_seconds: float = Field(default=120.0, gt=0)
    max_memory_bytes: int = Field(default=192 * 1024 * 1024, gt=0)
    ocr_enabled: bool = False
    ocr_max_pages: int = Field(default=20, gt=0)


def check_size(characters: int, blocks: int, limits: ExtractionLimits) -> None:
    """Refuse a result that is too large to hand on."""
    if characters > limits.max_chars:
        raise ExtractionFailure(
            "too_large", f"The document has more than {limits.max_chars} characters of text."
        )
    if blocks > limits.max_blocks:
        raise ExtractionFailure(
            "too_large", f"The document has more than {limits.max_blocks} paragraphs and tables."
        )


class ExtractionReport(BaseModel):
    """What was found and what was not, for diagnostics; never document text."""

    format: str
    pages: int | None = None
    headings: int = 0
    paragraphs: int = 0
    lists: int = 0
    tables: int = 0
    characters: int = 0
    ocr_pages: list[int] = Field(default_factory=list)
    ocr_mean_confidence: float | None = None
    # Pages that show an image instead of text and were not recognized.
    pages_without_text: list[int] = Field(default_factory=list)
    repeated_lines_removed: int = 0
    warnings: list[str] = Field(default_factory=list)


class ExtractedDocument(BaseModel):
    text: str
    layout: DocumentLayout
    title: str | None = None
    # Author and dates as the file states them; untrusted like the text.
    properties: dict[str, str] = Field(default_factory=dict)
    report: ExtractionReport


class ExtractionFailure(Exception):
    """A document cannot be extracted; ``kind`` is one of the runner's error codes."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


def clean(text: str) -> str:
    """Text without control and invisible characters, and with single spaces."""
    return _SPACES.sub(" ", _UNWANTED.sub("", text.replace("\r\n", "\n").replace("\r", "\n")))


def one_line(text: str) -> str:
    return " ".join(clean(text).split())


def render_table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    """Markdown table; every row has the width of the header."""

    def line(cells: Sequence[str]) -> str:
        return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"

    lines = [line(header), "|" + "---|" * len(header)]
    return "\n".join(lines + [line(row) for row in rows])


def _is_numeric(cell: str) -> bool:
    digits = sum(c.isdigit() for c in cell)
    return digits > 0 and digits >= sum(c.isalpha() for c in cell)


def _split_stacked_values(row: Sequence[str]) -> list[Sequence[str]]:
    """Rows printed without a rule between them: cells with the same number of value lines."""
    lines = [[part for part in cell.split("\n") if part.strip()] for cell in row]
    stacked = [cell for cell in lines if len(cell) > 1]
    count = len(stacked[0]) if stacked else 0
    if len(stacked) < 2 or any(
        len(cell) != count or not all(map(_is_numeric, cell)) for cell in stacked
    ):
        return [row]
    return [[cell[i] if len(cell) > 1 else "".join(cell) for cell in lines] for i in range(count)]


def _merge_spanned_columns(rows: list[list[str]]) -> list[list[str]]:
    """Join neighbouring columns that never disagree and at least once say the same.

    They come from cells spanning a column that other rows or stray lines divide.
    """
    column = 1
    while column < len(rows[0]):
        pairs = [(row[column - 1], row[column]) for row in rows]
        if all(a == b or not a or not b for a, b in pairs) and any(a and a == b for a, b in pairs):
            rows = [[*r[: column - 1], r[column - 1] or r[column], *r[column + 1 :]] for r in rows]
        else:
            column += 1
    return rows


def split_title_and_notes(
    rows: Sequence[Sequence[str]],
) -> tuple[list[str], list[Sequence[str]], list[str]]:
    """Titles above the header and notes below the last row, printed as cells of the table."""

    def single(row: Sequence[str]) -> bool:
        return sum(bool(cell.strip()) for cell in row) == 1

    remaining = [row for row in rows if any(cell.strip() for cell in row)]
    titles: list[str] = []
    notes: list[str] = []
    while len(remaining) > 2 and single(remaining[0]):
        titles.append(one_line(" ".join(remaining.pop(0))))
    while len(remaining) > 2 and single(remaining[-1]) and len("".join(remaining[-1])) > 80:
        notes.insert(0, one_line(" ".join(remaining.pop())))
    return titles, remaining, notes


def normalize_table(
    rows: Sequence[Sequence[str]], header_rows: int = 0
) -> tuple[list[str], list[list[str]]] | None:
    """Header and rows of equal width, or None when there is nothing tabular.

    ``header_rows`` as marked in the source. Without a mark, the first row is the header
    unless it consists of numbers; then the columns are numbered.
    """
    rows = [part for row in rows for part in _split_stacked_values(row)]
    cleaned = [[one_line(cell) for cell in row][:_MAX_TABLE_COLUMNS] for row in rows]
    cleaned = [row for row in cleaned if any(row)]
    width = max((len(row) for row in cleaned), default=0)
    if width < 2 or not cleaned:
        return None
    cleaned = [row + [""] * (width - len(row)) for row in cleaned]
    used = [i for i in range(width) if any(row[i] for row in cleaned)]
    cleaned = [[row[i] for i in used] for row in cleaned]
    if len(used) < 2:
        return None
    cleaned = _merge_spanned_columns(cleaned)
    if len(cleaned[0]) < 2:
        return None
    used = list(range(len(cleaned[0])))
    if not header_rows:
        filled = [cell for cell in cleaned[0] if cell]
        header_rows = int(sum(map(_is_numeric, filled)) * 2 <= len(filled) and len(cleaned) > 1)
    header_rows = min(header_rows, len(cleaned) - 1)
    if header_rows <= 0:
        return [f"Column {i}" for i in range(1, len(used) + 1)], cleaned
    header = []
    for column in range(len(used)):
        # Stacked headers ("Revenue" above "2025") become one name per column.
        parts = dict.fromkeys(row[column] for row in cleaned[:header_rows] if row[column])
        header.append(" ".join(parts) or f"Column {column + 1}")
    return header, cleaned[header_rows:]


@dataclass
class LayoutBuilder:
    """Collects blocks in reading order and renders the canonical text."""

    limits: ExtractionLimits = field(default_factory=ExtractionLimits)
    _parts: list[str] = field(default_factory=list)
    _blocks: list[LayoutBlock] = field(default_factory=list)
    _pages: list[PageStart] = field(default_factory=list)
    _length: int = 0
    _page: int | None = None

    def start_page(self, number: int) -> None:
        self._page = number

    def _add(
        self, kind: BlockKind, text: str, level: int = 0, table: TableInfo | None = None
    ) -> None:
        if not text.strip():
            return
        separator = 2 if self._parts else 0
        start = self._length + separator
        self._length = start + len(text)
        check_size(self._length, len(self._blocks) + 1, self.limits)
        if self._page is not None and (not self._pages or self._pages[-1].number != self._page):
            self._pages.append(PageStart(offset=start if self._parts else 0, number=self._page))
        self._parts.append(text)
        self._blocks.append(
            LayoutBlock(kind=kind, start=start, end=self._length, level=level, table=table)
        )

    def heading(self, text: str, level: int) -> None:
        title = one_line(text)
        if title:
            level = min(max(level, 1), 6)
            self._add(BlockKind.HEADING, f"{'#' * level} {title}", level)

    def paragraph(self, text: str) -> None:
        lines = (line.strip() for line in clean(text).split("\n"))
        self._add(BlockKind.PARAGRAPH, "\n".join(line for line in lines if line))

    def list_items(self, items: Sequence[tuple[int, str]]) -> None:
        """Items as (nesting depth from 0, text)."""
        lines = [f"{'  ' * depth}- {one_line(text)}" for depth, text in items if one_line(text)]
        self._add(BlockKind.LIST, "\n".join(lines))

    def code(self, text: str) -> None:
        body = _UNWANTED.sub("", text).strip("\n")
        if body.strip():
            self._add(BlockKind.CODE, f"```\n{body}\n```")

    def table(
        self, rows: Sequence[Sequence[str]], *, header_rows: int = 0, caption: str | None = None
    ) -> bool:
        """Add a table; False if the cells do not form one."""
        titles, rows, notes = split_title_and_notes(rows)
        normalized = normalize_table(rows, max(header_rows - len(titles), 0))
        if normalized is None:
            return False
        header, body = normalized
        if titles and caption is None:
            caption = titles.pop(0)
        for text in titles:
            self.paragraph(text)
        title = one_line(caption)[:_MAX_CAPTION] if caption else None
        rendered = render_table(header, body)
        self._add(
            BlockKind.TABLE,
            f"{title}\n\n{rendered}" if title else rendered,
            table=TableInfo(caption=title, header=tuple(header), rows=len(body), page=self._page),
        )
        for text in notes:
            self.paragraph(text)
        return True

    def build(
        self,
        document_format: str,
        *,
        title: str | None = None,
        properties: dict[str, str] | None = None,
        **report: Any,
    ) -> ExtractedDocument:
        kinds = [block.kind for block in self._blocks]
        text = "\n\n".join(self._parts)
        if title is None:
            first = next((b for b in self._blocks if b.kind == BlockKind.HEADING), None)
            title = text[first.start : first.end].lstrip("# ") if first else None
        return ExtractedDocument(
            text=text,
            layout=DocumentLayout(blocks=tuple(self._blocks), pages=tuple(self._pages)),
            title=title,
            properties={k: one_line(v)[:300] for k, v in (properties or {}).items() if v},
            report=ExtractionReport(
                format=document_format,
                headings=kinds.count(BlockKind.HEADING),
                paragraphs=kinds.count(BlockKind.PARAGRAPH),
                lists=kinds.count(BlockKind.LIST),
                tables=kinds.count(BlockKind.TABLE),
                characters=len(text),
                **report,
            ),
        )


__all__ = [
    "EXTRACTION_VERSION",
    "ExtractedDocument",
    "ExtractionFailure",
    "ExtractionLimits",
    "ExtractionReport",
    "LayoutBuilder",
    "check_size",
    "clean",
    "normalize_table",
    "one_line",
    "render_table",
]
