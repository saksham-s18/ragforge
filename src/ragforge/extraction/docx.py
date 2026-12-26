"""DOCX: headings, paragraphs, lists and tables in document order.

A DOCX file has no fixed pages (the word processor decides them), so none are reported.
"""

import io
import re
import zipfile
from collections.abc import Iterator
from typing import Any

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph
from lxml import etree

from ragforge.extraction.model import (
    ExtractedDocument,
    ExtractionFailure,
    ExtractionLimits,
    LayoutBuilder,
)

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"
_RUN, _TEXT, _TAB = f"{_W}r", f"{_W}t", f"{_W}tab"
_BREAKS = (f"{_W}br", f"{_W}cr")
_IGNORED = (f"{_W}del", f"{_W}moveFrom", _FALLBACK, f"{_W}pPr")
_HEADING = re.compile(r"heading (\d)$", re.I)
_MAX_ENTRIES = 10_000


def _check_archive(data: bytes, limits: ExtractionLimits) -> None:
    """Refuse decompression bombs from the archive's directory, before unpacking anything."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
    except (zipfile.BadZipFile, ValueError, OSError) as exc:
        raise ExtractionFailure("invalid", "The file is not a readable DOCX document.") from exc
    if len(entries) > _MAX_ENTRIES or sum(e.file_size for e in entries) > limits.max_unpacked_bytes:
        raise ExtractionFailure("too_large", "The unpacked DOCX document is too large.")


def _text(element: Any) -> str:
    """Visible text of a paragraph, with inserted and without deleted or hidden text.

    ``Paragraph.text`` of python-docx leaves out tracked insertions and content controls.
    """
    parts: list[str] = []

    def walk(node: Any) -> None:
        for child in node:
            tag = child.tag
            if tag in _IGNORED:
                continue
            if tag == _RUN:
                properties = child.find(f"{_W}rPr")
                if properties is not None and _on(properties.find(f"{_W}vanish")):
                    continue
            if tag == _TEXT:
                parts.append(child.text or "")
            elif tag == _TAB:
                parts.append(" ")
            elif tag in _BREAKS:
                parts.append("\n")
            elif isinstance(tag, str):
                walk(child)

    walk(element)
    return "".join(parts)


def _on(toggle: Any) -> bool:
    return toggle is not None and toggle.get(f"{_W}val", "true") not in ("0", "false", "off")


class _StyleNames:
    """Name of a paragraph's style.

    python-docx searches the whole style table for every paragraph, and for the default style
    it reads every style's type: 85 % of the time of an extraction. The answer depends only
    on the style id, so each id is looked up once.
    """

    def __init__(self) -> None:
        self._names: dict[str | None, str] = {}

    def of(self, paragraph: Paragraph) -> str:
        style_id = paragraph._p.style
        name = self._names.get(style_id)
        if name is None:
            name = self._names[style_id] = self._look_up(paragraph)
        return name

    @staticmethod
    def _look_up(paragraph: Paragraph) -> str:
        try:
            style = paragraph.style
        except (KeyError, AttributeError):
            return ""
        return (style.name or "") if style is not None else ""


def _level(paragraph: Paragraph, style: str) -> int:
    """Heading level from the style or the outline level, 0 for body text."""
    if match := _HEADING.search(style):
        return int(match[1])
    if style == "Title":
        return 1
    outline = paragraph._p.find(f"{_W}pPr/{_W}outlineLvl")
    if outline is not None:
        value = outline.get(f"{_W}val", "9")
        return int(value) + 1 if value.isdigit() and int(value) < 6 else 0
    return 0


def _list_depth(paragraph: Paragraph, style: str) -> int | None:
    numbering = paragraph._p.find(f"{_W}pPr/{_W}numPr")
    if numbering is not None:
        depth = numbering.find(f"{_W}ilvl")
        value = depth.get(f"{_W}val", "0") if depth is not None else "0"
        return min(int(value), 8) if value.isdigit() else 0
    return 0 if style.startswith("List") else None


def _rows(table: Table) -> tuple[list[list[str]], int]:
    """Cells row by row and the number of marked header rows."""
    rows, header_rows, marked = [], 0, True
    for row in table.rows:
        # python-docx repeats a merged cell for every position it covers, which gives each row
        # its own complete values. One cell across the whole table is a title or a note.
        covered = [cell._tc for cell in row.cells]
        cells = [" ".join(_text(p) for p in cell.iter(f"{_W}p")) for cell in covered]
        if covered and all(cell is covered[0] for cell in covered):
            cells[1:] = [""] * (len(cells) - 1)
        properties = row._tr.trPr
        marked = marked and properties is not None and _on(properties.find(f"{_W}tblHeader"))
        header_rows += marked
        rows.append(cells)
    return rows, header_rows


def extract_docx(data: bytes, limits: ExtractionLimits) -> ExtractedDocument:
    _check_archive(data, limits)
    try:
        document = docx.Document(io.BytesIO(data))
    except MemoryError:
        raise
    except Exception as exc:
        if getattr(exc, "code", None) == etree.ErrorTypes.ERR_NO_MEMORY:
            raise MemoryError from exc  # libxml2 reports it like a syntax error
        raise ExtractionFailure("invalid", "The file is not a readable DOCX document.") from exc
    builder = LayoutBuilder(limits)
    items: list[tuple[int, str]] = []
    caption: str | None = None
    warnings: set[str] = set()
    styles = _StyleNames()

    def content() -> Iterator[Any]:
        yield from document.iter_inner_content()

    for element in content():
        if isinstance(element, Paragraph):
            text = _text(element._p)
            if not text.strip():
                continue
            style = styles.of(element)
            depth = _list_depth(element, style)
            level = _level(element, style)
            if depth is not None and not level:
                items.append((depth, text))
                continue
            builder.list_items(items)
            items = []
            if caption is not None:
                builder.paragraph(caption)
                caption = None
            if level:
                builder.heading(text, level)
            elif style == "Caption" and text.lower().startswith("table"):
                caption = text
            else:
                builder.paragraph(text)
        else:
            builder.list_items(items)
            items = []
            rows, header_rows = _rows(element)
            if not builder.table(rows, header_rows=header_rows, caption=caption):
                # A single column is a text frame, not a table.
                if caption is not None:
                    builder.paragraph(caption)
                builder.paragraph("\n".join(" ".join(row) for row in rows))
            caption = None
    builder.list_items(items)
    if caption is not None:
        builder.paragraph(caption)
    if document.element.body.find(f".//{_W}drawing") is not None:
        warnings.add("the document contains images; their content is not extracted")
    core = document.core_properties
    return builder.build(
        "docx",
        title=core.title or None,
        properties={
            "author": core.author or "",
            "modified": core.modified.date().isoformat() if core.modified else "",
        },
        warnings=sorted(warnings),
    )


__all__ = ["extract_docx"]
