"""HTML: the visible main content by its semantic elements.

Nothing is fetched and nothing is executed: links, images, frames, styles and scripts are only
names in a parsed tree. Text a reader would not see is dropped, because it is the usual place
to hide instructions for a language model.
"""

import re
from typing import Any

from lxml import etree
from lxml import html as lxml_html

from ragforge.extraction.markdown import decode
from ragforge.extraction.model import (
    ExtractedDocument,
    ExtractionFailure,
    ExtractionLimits,
    LayoutBuilder,
    one_line,
)

_DROPPED = frozenset(
    "script style noscript template nav aside form button input select textarea svg canvas math "
    "iframe object embed video audio dialog menu head".split()
)
_LANDMARKS = frozenset({"navigation", "banner", "contentinfo", "search", "complementary"})
_BLOCKS = frozenset(
    "address article blockquote body center dd details div dl dt fieldset figcaption figure footer "
    "header hr html li main ol p section summary ul table pre h1 h2 h3 h4 h5 h6".split()
)
_HIDDEN_STYLE = re.compile(
    r"display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0(?:\.0+)?\s*(?:;|$)"
    r"|font-size\s*:\s*0",
    re.I,
)
_HEADING = re.compile(r"h([1-6])$")
_MAX_SPAN = 50
_MAX_DEPTH = 200


def _hidden(node: Any) -> bool:
    return (
        node.get("hidden") is not None
        or node.get("aria-hidden") == "true"
        or node.get("role") in _LANDMARKS
        or bool(_HIDDEN_STYLE.search(node.get("style") or ""))
    )


def _skipped(node: Any) -> bool:
    return not isinstance(node.tag, str) or node.tag in _DROPPED or _hidden(node)


def _visible_text(node: Any, depth: int = 0) -> str:
    """Inline text of a node; block elements inside it are separated by spaces."""
    if depth > _MAX_DEPTH:
        return ""
    parts = [node.text or ""]
    for child in node:
        if not _skipped(child):
            space = " " if child.tag in _BLOCKS or child.tag in ("br", "td", "th") else ""
            parts += [space, _visible_text(child, depth + 1), space]
        parts.append(child.tail or "")
    return "".join(parts)


def _main_content(body: Any) -> Any:
    """The element marked as main content, if it holds most of the page's text."""
    total = len(one_line(_visible_text(body)))
    for path in (".//main", ".//*[@role='main']", ".//article"):
        found = [node for node in body.iterfind(path) if not _skipped(node)]
        if len(found) == 1 and len(one_line(_visible_text(found[0]))) * 2 >= total:
            return found[0]
    return body


def _span(cell: Any, name: str) -> int:
    value = cell.get(name, "1")
    return min(max(int(value), 1), _MAX_SPAN) if value.isdigit() else 1


def _table(node: Any) -> tuple[list[list[str]], int, str | None]:
    """Cells with spans filled in, number of header rows, caption."""
    rows: list[list[str]] = []
    header_rows, in_header = 0, True
    pending: dict[int, tuple[int, str]] = {}  # column -> rows left, text (rowspan)
    for row in node.iter("tr"):
        if next(row.iterancestors("table"), None) is not node:
            continue  # belongs to a nested table
        cells: list[str] = []
        elements = [c for c in row if c.tag in ("td", "th") and not _hidden(c)]

        def fill(cells: list[str]) -> None:
            while len(cells) in pending:
                left, text = pending.pop(len(cells))
                if left > 1:
                    pending[len(cells)] = (left - 1, text)
                cells.append(text)

        for cell in elements:
            fill(cells)
            text = one_line(_visible_text(cell))
            for _ in range(_span(cell, "colspan")):
                if (rowspan := _span(cell, "rowspan")) > 1:
                    pending[len(cells)] = (rowspan - 1, text)
                cells.append(text)
        fill(cells)
        in_thead = row.getparent() is not None and row.getparent().tag == "thead"
        in_header = in_header and (
            in_thead or (bool(elements) and all(c.tag == "th" for c in elements))
        )
        header_rows += in_header
        rows.append(cells)
    caption = node.find("caption")
    return rows, header_rows, _visible_text(caption) if caption is not None else None


class _Walker:
    def __init__(self, builder: LayoutBuilder) -> None:
        self._builder = builder
        self._inline: list[str] = []

    def flush(self) -> None:
        text = one_line("".join(self._inline))
        self._inline = []
        self._builder.paragraph(text)

    def _items(self, node: Any, level: int) -> list[tuple[int, str]]:
        items: list[tuple[int, str]] = []
        for item in node:
            if _skipped(item):
                continue
            if item.tag in ("ul", "ol"):
                items += self._items(item, level + 1)
                continue
            own = [item.text or ""]
            nested: list[tuple[int, str]] = []
            for child in item:
                if _skipped(child):
                    pass
                elif child.tag in ("ul", "ol") and level < 8:
                    nested += self._items(child, level + 1)
                else:
                    own += [" ", _visible_text(child), " "]
                own.append(child.tail or "")
            items += [(level, "".join(own)), *nested]
        return items

    def walk(self, node: Any, depth: int = 0) -> None:
        if depth > _MAX_DEPTH:
            self._inline.append(_visible_text(node))
            return
        self._inline.append(node.text or "")
        for child in node:
            self._element(child, depth)
            self._inline.append(child.tail or "")

    def _element(self, node: Any, depth: int) -> None:
        if _skipped(node):
            return
        tag = node.tag
        if tag == "br":
            self._inline.append(" ")
            return
        if tag not in _BLOCKS:
            self.walk(node, depth + 1)
            return
        self.flush()
        if match := _HEADING.match(tag):
            self._builder.heading(_visible_text(node), int(match[1]))
        elif tag in ("ul", "ol"):
            self._builder.list_items(self._items(node, 0))
        elif tag == "pre":
            self._builder.code("".join(node.itertext()))
        elif tag == "table":
            rows, header_rows, caption = _table(node)
            layout = node.get("role") in ("presentation", "none") or any(
                child is not node for child in node.iter("table")
            )
            if layout or not self._builder.table(rows, header_rows=header_rows, caption=caption):
                self.walk(node, depth + 1)
                self.flush()
        else:
            self.walk(node, depth + 1)
            self.flush()


def extract_html(data: bytes, limits: ExtractionLimits) -> ExtractedDocument:
    declared = re.search(rb"<meta[^>]+charset=[\"']?([\w-]+)", data[:4096], re.I)
    text, warnings = decode(data)
    if warnings and declared:
        try:
            text, warnings = data.decode(declared[1].decode("ascii"), "replace"), []
        except LookupError:
            pass
    text = re.sub(r"^\s*<\?xml[^>]*\?>", "", text.replace("\x00", ""))
    parser = lxml_html.HTMLParser(no_network=True, huge_tree=False, remove_comments=True)
    try:
        root = lxml_html.document_fromstring(text, parser=parser)
    except (etree.ParserError, etree.XMLSyntaxError, ValueError) as exc:
        if getattr(exc, "code", None) == etree.ErrorTypes.ERR_NO_MEMORY:
            raise MemoryError from exc  # libxml2 reports it like a syntax error
        raise ExtractionFailure("invalid", "The file is not a readable HTML document.") from exc
    title = root.findtext(".//title")
    body = root.find("body")
    builder = LayoutBuilder(limits.max_chars)
    if body is not None:
        walker = _Walker(builder)
        walker.walk(_main_content(body))
        walker.flush()
    return builder.build("html", title=one_line(title) if title else None, warnings=warnings)


__all__ = ["extract_html"]
