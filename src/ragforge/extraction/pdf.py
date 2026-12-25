"""PDF: text with its reading order, headings, tables and page numbers.

A PDF stores positioned characters, not structure. Everything here except the characters and
their positions is inferred: headings from size and weight, tables from ruling lines,
paragraphs from line spacing.
"""

import io
from collections import Counter
from collections.abc import Sequence
from contextlib import suppress
from statistics import fmean
from typing import Any

import pdfplumber
from pdfminer.pdfdocument import PDFNoOutlines, PDFPasswordIncorrect
from pdfminer.psparser import PSException
from pdfplumber.utils.exceptions import PdfminerException
from pdfplumber.utils.text import extract_words

from ragforge.extraction.lines import (
    Line,
    PageLines,
    body_style,
    continues,
    heading_sizes,
    page_blocks,
    remove_page_furniture,
)
from ragforge.extraction.model import (
    ExtractedDocument,
    ExtractionFailure,
    ExtractionLimits,
    LayoutBuilder,
    normalize_table,
    one_line,
)
from ragforge.extraction.ocr import BaseOcrEngine, RapidOcrEngine

_OCR_SCALE = 200 / 72  # 200 dpi: enough for 10 pt print
_MAX_PIXELS = 25_000_000
# A page with fewer characters than this and an image over a good part of it is a scan.
_SCAN_CHARS = 40
_SCAN_IMAGE_SHARE = 0.4
_MAX_CHARS_PER_PAGE = 100_000
_Table = tuple[list[list[str]], str | None]


def _visible(page: Any) -> Any:
    """The page without text outside its borders and without text set at an angle.

    Publishers put notices sideways into the margin; read in place, they cut every line.
    """
    x0, top, x1, bottom = page.bbox
    if any(
        c["x1"] <= x0 or c["x0"] >= x1 or c["bottom"] <= top or c["top"] >= bottom
        for c in page.chars
    ):
        page = page.within_bbox(page.bbox, strict=False)
    upright = sum(bool(c["upright"]) for c in page.chars)
    keep = upright * 2 >= len(page.chars)
    if upright in (0, len(page.chars)):
        return page
    return page.filter(lambda o: o["object_type"] != "char" or bool(o["upright"]) == keep)


def _turned(characters: Sequence[dict[str, Any]], page: Any) -> list[dict[str, Any]]:
    """Characters of a page that is printed sideways, as if the page were turned to read it."""
    result = []
    for c in characters:
        if c["matrix"][1] > 0:  # runs up the page
            box = (page.height - c["bottom"], c["x0"], page.height - c["top"], c["x1"])
        else:
            box = (c["top"], page.width - c["x1"], c["bottom"], page.width - c["x0"])
        x0, top, x1, bottom = box
        result.append(
            {**c, "x0": x0, "x1": x1, "top": top, "bottom": bottom, "doctop": top, "upright": True}
        )
    return result


def _is_sideways(page: Any) -> bool:
    return bool(page.chars) and not any(c["upright"] for c in page.chars)


def _lines(page: Any) -> list[Line]:
    """Words joined to line fragments; a wide gap starts a new fragment (next column)."""
    words = extract_words(
        _turned(page.chars, page) if _is_sideways(page) else page.chars,
        use_text_flow=False,
        keep_blank_chars=False,
        x_tolerance_ratio=0.15,
        return_chars=True,
    )
    rows: list[list[dict[str, Any]]] = []
    for word in sorted(words, key=lambda w: ((w["top"] + w["bottom"]) / 2, w["x0"])):
        middle = (word["top"] + word["bottom"]) / 2
        if rows:
            last = rows[-1][-1]
            offset = abs(middle - (last["top"] + last["bottom"]) / 2)
            if offset <= 0.4 * (word["bottom"] - word["top"]):
                rows[-1].append(word)
                continue
        rows.append([word])
    lines = []
    for row in rows:
        row.sort(key=lambda w: w["x0"])
        parts: list[list[dict[str, Any]]] = [[row[0]]]
        for word in row[1:]:
            gap = word["x0"] - parts[-1][-1]["x1"]
            size = min(max(float(c["size"]) for c in w["chars"]) for w in (parts[-1][-1], word))
            if gap > max(0.9 * size, 6):
                parts.append([word])
            else:
                parts[-1].append(word)
        lines += [_line(part) for part in parts]
    return lines


def _line(words: Sequence[dict[str, Any]]) -> Line:
    characters = [c for word in words for c in word["chars"]]
    fonts = Counter(str(c["fontname"]) for c in characters)
    return Line(
        " ".join(_word_text(word["chars"]) for word in words),
        words[0]["x0"],
        words[-1]["x1"],
        min(w["top"] for w in words),
        max(w["bottom"] for w in words),
        size=_text_size(characters),
        # A bold phrase that starts a paragraph is not a heading: all of the line counts.
        bold=sum(_is_bold(str(c["fontname"])) for c in characters) >= 0.95 * len(characters),
        font=fonts.most_common(1)[0][0],
    )


def _text_size(characters: Sequence[dict[str, Any]]) -> float:
    """Size of the text of a line.

    A bullet, a drop cap or a "TIP" sign beside the text is often larger and must not decide;
    the capitals of small caps, about every eighth letter, do.
    """
    sizes = [float(c["size"]) for c in characters if str(c["text"]).isalnum()]
    sizes = sorted(sizes or [float(c["size"]) for c in characters], reverse=True)
    return sizes[len(sizes) // 8]


def _word_text(characters: Sequence[dict[str, Any]]) -> str:
    """Text of a word; a raised footnote number is separated from the word it follows."""
    text = "".join(str(c["text"]) for c in characters)
    size = max(float(c["size"]) for c in characters)
    end = len(characters)
    while (
        end and characters[end - 1]["text"].isdigit() and characters[end - 1]["size"] < 0.8 * size
    ):
        end -= 1
    if 0 < end < len(characters) and not characters[end - 1]["text"].isdigit():
        word = "".join(str(c["text"]) for c in characters[:end])
        return f"{word} {text[len(word) :]}"
    return text


def _is_bold(font: str) -> bool:
    name = font.casefold()
    return any(mark in name for mark in ("bold", "black", "heavy", "semibd", "demi"))


def _tables(page: Any) -> list[tuple[tuple[float, float, float, float], list[list[str]]]]:
    """Tables drawn with ruling lines, and those with rules only between rows."""
    if not page.lines and not page.rects and not page.curves:
        return []
    words = page.extract_words(x_tolerance_ratio=0.15)
    found = _usable_tables(page.find_tables(), words)
    rules = {
        round(e["top"])
        for e in page.horizontal_edges
        if e["x1"] - e["x0"] > 0.3 * float(page.width)
    }
    if not found and len(rules) >= 3:
        settings = {
            "vertical_strategy": "text",
            "horizontal_strategy": "lines",
            "min_words_vertical": 3,
        }
        found = _usable_tables(page.find_tables(settings), words, min_rows=3)
    return found


def _usable_tables(
    tables: Sequence[Any], words: Sequence[dict[str, Any]], min_rows: int = 1
) -> list[tuple[tuple[float, float, float, float], list[list[str]]]]:
    found = []
    for table in tables:
        if _cuts_words(table, words):
            continue
        rows = _cells(table)
        if _plausible(rows, min_rows):
            found.append((table.bbox, rows))
    return found


def _cuts_words(table: Any, words: Sequence[dict[str, Any]]) -> bool:
    """Whether column borders run through words: then they are not column borders."""
    x0, top, x1, bottom = table.bbox
    inside = [
        w
        for w in words
        if w["x0"] < x1 and w["x1"] > x0 and top <= w["top"] and w["bottom"] <= bottom
    ]
    cut = 0
    for word in inside:
        middle = (word["top"] + word["bottom"]) / 2
        cut += any(
            c[1] <= middle <= c[3]
            and any(word["x0"] + 1 < x < word["x1"] - 1 for x in (c[0], c[2]))
            for c in table.cells
        )
    return cut > 0.02 * len(inside)


def _cells(table: Any) -> list[list[str]]:
    """Text of every cell; a cell that spans rows or columns counts for each of them."""
    texts = table.extract()
    text_of = {
        cell: (text or "")
        for row, values in zip(table.rows, texts, strict=True)
        for cell, text in zip(row.cells, values, strict=True)
        if cell is not None
    }
    width = max(len(row.cells) for row in table.rows)
    columns = [
        min(
            (r.cells[i] for r in table.rows if i < len(r.cells) and r.cells[i]),
            key=lambda c: c[2] - c[0],
            default=None,
        )
        for i in range(width)
    ]
    result = []
    for row in table.rows:
        present = next((c for c in row.cells if c is not None), None)
        if present is None:
            continue
        y = min(c[3] for c in row.cells if c is not None) - 1
        covering = []
        for index, cell in enumerate(row.cells):
            column = columns[index]
            if cell is None and column is not None:
                x = (column[0] + column[2]) / 2
                cell = next((c for c in text_of if c[0] <= x <= c[2] and c[1] <= y <= c[3]), None)
            covering.append(cell)
        if len({c for c in covering if c is not None}) == 1:
            # One cell across the whole table is a title or a note.
            covering = [covering[0], *[None] * (len(covering) - 1)]
        result.append([text_of.get(c, "") if c is not None else "" for c in covering])
    return result


def _plausible(rows: Sequence[Sequence[str]], min_rows: int) -> bool:
    """Reject boxes around text and charts: a table has rows, columns and short cells."""
    normalized = normalize_table(rows)
    if normalized is None:
        return False
    header, body = normalized
    cells = [cell for row in [header, *body] for cell in row]
    filled = [cell for cell in cells if cell]
    return (
        len(body) >= min_rows
        and sum(map(len, filled)) >= 20
        and len(filled) >= 0.4 * len(cells)
        and sum(len(c) > 600 for c in filled) <= 0.1 * len(filled)
    )


def _caption(lines: list[Line], box: tuple[float, float, float, float]) -> str | None:
    """Take a "Table 3. ..." line directly above or below the table out of ``lines``."""
    for line in sorted(lines, key=lambda li: min(abs(li.bottom - box[1]), abs(li.top - box[3]))):
        distance = min(abs(line.bottom - box[1]), abs(line.top - box[3]))
        if distance > 40:
            return None
        if line.text.casefold().startswith("table "):
            lines.remove(line)
            return line.text
    return None


def _is_scan(page: Any) -> bool:
    if len(page.chars) >= _SCAN_CHARS:
        return False
    area = float(page.width) * float(page.height)
    covered = sum(max(0, i["x1"] - i["x0"]) * max(0, i["bottom"] - i["top"]) for i in page.images)
    return area > 0 and covered / area >= _SCAN_IMAGE_SHARE


def _outline(pdf: Any) -> dict[str, int]:
    """Titles and levels of the document's own table of contents: reliable headings."""
    titles: dict[str, int] = {}
    with suppress(PDFNoOutlines, PSException, KeyError, TypeError, ValueError, RecursionError):
        for position, (level, title, *_rest) in enumerate(pdf.doc.get_outlines()):
            if position >= 5_000:
                break
            titles.setdefault(one_line(str(title)).casefold(), int(level))
    titles.pop("", None)
    return titles


def _render(data: bytes, index: int) -> tuple[Any, float]:
    import pypdfium2

    document = pypdfium2.PdfDocument(data)
    try:
        page = document[index]
        width, height = page.get_size()
        scale = min(_OCR_SCALE, (_MAX_PIXELS / max(width * height, 1)) ** 0.5)
        return page.render(scale=scale).to_numpy().copy(), scale
    finally:
        document.close()


def extract_pdf(
    data: bytes, limits: ExtractionLimits, ocr: BaseOcrEngine | None = None
) -> ExtractedDocument:
    try:
        pdf = pdfplumber.open(io.BytesIO(data))
    except (PdfminerException, PSException, ValueError, KeyError, TypeError) as exc:
        cause = exc.args[0] if exc.args else exc
        if isinstance(cause, PDFPasswordIncorrect) or isinstance(exc, PDFPasswordIncorrect):
            raise ExtractionFailure("encrypted", "The PDF is protected by a password.") from exc
        raise ExtractionFailure("invalid", "The file is not a readable PDF document.") from exc
    with pdf:
        count = len(pdf.pages)
        if count > limits.max_pages:
            raise ExtractionFailure(
                "too_large", f"The PDF has {count} pages, allowed are {limits.max_pages}."
            )
        pages: list[PageLines] = []
        tables: dict[tuple[int, int], _Table] = {}
        warnings: list[str] = []
        ocr_pages: list[int] = []
        without_text: list[int] = []
        confidences: list[float] = []
        failed: list[int] = []
        for number, page in enumerate(pdf.pages, start=1):
            current = PageLines(number, float(page.width), float(page.height))
            pages.append(current)
            try:
                if len(page.chars) > _MAX_CHARS_PER_PAGE:
                    raise ExtractionFailure("too_large", f"Page {number} has too much text.")
                if _is_scan(page):
                    if limits.ocr_enabled and len(ocr_pages) < limits.ocr_max_pages:
                        ocr = ocr or RapidOcrEngine()
                        image, scale = _render(data, number - 1)
                        current.lines, scores = ocr.recognize(image, scale)
                        confidences += scores
                        ocr_pages.append(number)
                    if not current.lines:
                        without_text.append(number)
                    continue
                visible = _visible(page)
                sideways = _is_sideways(visible)
                if sideways:
                    current.width, current.height = current.height, current.width
                # Ruling lines are not turned with the text: such tables become plain lines.
                boxes = [] if sideways else _tables(visible)
                region = visible
                for box, _ in boxes:
                    region = region.outside_bbox(_clip(box, page.bbox), strict=False)
                current.lines = _lines(region)
                for index, (box, rows) in enumerate(boxes):
                    tables[number, index] = (rows, _caption(current.lines, box))
                    x0, top, x1, bottom = box
                    current.lines.append(Line("", x0, x1, top, bottom, size=0, table=index))
            except ExtractionFailure:
                raise
            except (PdfminerException, PSException, ValueError, KeyError, TypeError) as exc:
                # One damaged page must not cost the rest of the document.
                failed.append(number)
                warnings.append(f"page {number} could not be read ({type(exc).__name__})")
            finally:
                page.close()  # parsed objects of a page take megabytes
        if failed and len(failed) == count:
            raise ExtractionFailure("invalid", "No page of the PDF could be read.")
        if without_text:
            warnings.append(
                f"{len(without_text)} page(s) are images without text"
                + ("" if limits.ocr_enabled else "; enable OCR to read them")
            )
        outline = _outline(pdf)
        metadata = pdf.metadata or {}
    removed = remove_page_furniture(pages)
    body, font = body_style(pages)
    sizes = heading_sizes(pages, body)
    builder = LayoutBuilder(limits.max_chars)
    items: list[tuple[int, str]] = []
    blocks = [page_blocks(page, body, font, sizes, outline) for page in pages]
    for earlier, later in zip(blocks, blocks[1:], strict=False):
        # A sentence cut by the page break is easier to cite from one block. It is attributed
        # to the page where it begins.
        if earlier and later and continues(earlier[-1], later[0]):
            earlier[-1].text = f"{earlier[-1].text} {later.pop(0).text}"
    for page_content in blocks:
        for block in page_content:
            if block.kind != "item" and items:
                builder.list_items(items)
                items = []
            builder.start_page(block.page)
            if block.kind == "heading":
                builder.heading(block.text, block.level)
            elif block.kind == "item":
                items.append((0, block.text))
            elif block.kind == "table" and block.table is not None:
                rows, caption = tables[block.page, block.table]
                builder.table(rows, caption=caption)
            else:
                builder.paragraph(block.text)
        builder.list_items(items)  # keeps items on their own page
        items = []
    return builder.build(
        "pdf",
        title=_title(metadata.get("Title")),
        properties={
            "author": str(metadata.get("Author") or ""),
            "modified": _date(metadata.get("ModDate") or metadata.get("CreationDate")),
        },
        pages=count,
        ocr_pages=ocr_pages,
        ocr_mean_confidence=round(fmean(confidences), 3) if confidences else None,
        pages_without_text=without_text,
        repeated_lines_removed=removed,
        warnings=warnings,
    )


def _clip(box: Sequence[float], page: Sequence[float]) -> tuple[float, float, float, float]:
    return (
        max(box[0], page[0]),
        max(box[1], page[1]),
        min(box[2], page[2]),
        min(box[3], page[3]),
    )


def _title(value: Any) -> str | None:
    """Title from the metadata unless it is a file name left by the authoring program."""
    title = one_line(str(value or ""))
    unusable = len(title) < 3 or title.casefold().startswith(("microsoft word", "untitled"))
    named_file = title.casefold().endswith((".doc", ".docx", ".pdf", ".indd", ".qxd", ".dvi"))
    return None if unusable or named_file else title


def _date(value: Any) -> str:
    """``D:20240131120000`` as 2024-01-31."""
    digits = "".join(c for c in str(value or "") if c.isdigit())[:8]
    return f"{digits[:4]}-{digits[4:6]}-{digits[6:]}" if len(digits) == 8 else ""


__all__ = ["extract_pdf"]
