"""Markdown and plain text: the text stays as it is, only its structure is recognized."""

import re

from markdown_it import MarkdownIt

from ragforge.domain.layout import BlockKind, DocumentLayout, LayoutBlock, TableInfo
from ragforge.extraction.model import ExtractedDocument, ExtractionReport, one_line

_KINDS = {
    "paragraph_open": BlockKind.PARAGRAPH,
    "blockquote_open": BlockKind.PARAGRAPH,
    "html_block": BlockKind.PARAGRAPH,
    "bullet_list_open": BlockKind.LIST,
    "ordered_list_open": BlockKind.LIST,
    "table_open": BlockKind.TABLE,
    "fence": BlockKind.CODE,
    "code_block": BlockKind.CODE,
    "heading_open": BlockKind.HEADING,
}
_PARAGRAPH = re.compile(r"\S(?:.*?\S)?(?=\s*\n\s*\n|\s*\Z)", re.S)
# markdown-it does not treat these as line ends, str.splitlines does.
_LINE_END = re.compile(r"\r\n|\n|\r")


def markdown_layout(text: str) -> DocumentLayout:
    """Top-level blocks of a Markdown text with offsets into exactly this text."""
    starts = [0, *(m.end() for m in _LINE_END.finditer(text))]
    starts.append(len(text))

    def offset(line: int) -> int:
        return starts[min(line, len(starts) - 1)]

    blocks: list[LayoutBlock] = []
    tokens = MarkdownIt("commonmark").enable("table").parse(text)
    for index, token in enumerate(tokens):
        if token.level != 0 or token.map is None or token.type not in _KINDS:
            continue
        start, end = offset(token.map[0]), offset(token.map[1])
        while end > start and text[end - 1].isspace():
            end -= 1
        while start < end and text[start] in " \t\r\n":
            start += 1
        if start >= end:
            continue
        kind = _KINDS[token.type]
        table = None
        if kind == BlockKind.TABLE:
            closing = next(i for i in range(index, len(tokens)) if tokens[i].type == "table_close")
            inside = tokens[index:closing]
            head = next(i for i, t in enumerate(inside) if t.type == "thead_close")
            table = TableInfo(
                header=tuple(one_line(t.content) for t in inside[:head] if t.type == "inline"),
                rows=sum(t.type == "tr_open" for t in inside[head:]),
            )
        blocks.append(
            LayoutBlock(
                kind=kind,
                start=start,
                end=end,
                level=int(token.tag[1]) if kind == BlockKind.HEADING else 0,
                table=table,
            )
        )
    return DocumentLayout(blocks=tuple(blocks))


def text_layout(text: str) -> DocumentLayout:
    """Paragraphs of a plain text, separated by blank lines."""
    return DocumentLayout(
        blocks=tuple(
            LayoutBlock(kind=BlockKind.PARAGRAPH, start=m.start(), end=m.end())
            for m in _PARAGRAPH.finditer(text)
        )
    )


def decode(data: bytes) -> tuple[str, list[str]]:
    """Text of a file and warnings about its encoding."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", "replace"), []
    try:
        return data.decode("utf-8-sig"), []
    except UnicodeDecodeError:
        return data.decode("cp1252", "replace"), ["not UTF-8; read as Windows-1252"]


def extract_text(data: bytes, *, markdown: bool) -> ExtractedDocument:
    text, warnings = decode(data)
    text = text.replace("\x00", "")
    layout = markdown_layout(text) if markdown else text_layout(text)
    kinds = [block.kind for block in layout.blocks]
    first = next((b for b in layout.blocks if b.kind == BlockKind.HEADING), None)
    return ExtractedDocument(
        text=text,
        layout=layout,
        title=one_line(text[first.start : first.end].strip("#=- \n")) if first else None,
        report=ExtractionReport(
            format="markdown" if markdown else "text",
            headings=kinds.count(BlockKind.HEADING),
            paragraphs=kinds.count(BlockKind.PARAGRAPH),
            lists=kinds.count(BlockKind.LIST),
            tables=kinds.count(BlockKind.TABLE),
            characters=len(text),
            warnings=warnings,
        ),
    )


__all__ = ["decode", "extract_text", "markdown_layout", "text_layout"]
