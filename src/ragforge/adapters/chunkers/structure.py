"""Chunking along the structure of an extracted document."""

import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any
from uuid import uuid5

from ragforge.adapters.chunkers.text import (
    RAGFORGE_CHUNK_NAMESPACE,
    DeterministicChunker,
    approximate_token_count,
)
from ragforge.domain.exceptions import ChunkingError
from ragforge.domain.layout import BlockKind, DocumentLayout, TableInfo
from ragforge.domain.models import Chunk, ChunkMetadata, Document
from ragforge.ports.chunkers import BaseChunker

_SENTENCE_END = re.compile(r"(?<=[.!?;:])[\"'\u201d\u2019)]*\s+|\n+")
_SPACE = re.compile(r"\s+")
_MAX_CONTEXT = 300
_MAX_NAME = 120
_Heading = tuple[int, str]


@dataclass
class _Piece:
    """``text[start:end]`` of the document, the content of one chunk."""

    start: int
    end: int
    # Headings above ``start``; those inside the piece are part of its text.
    above: tuple[_Heading, ...]
    # Headings the content stands under, those of the piece itself included.
    section: tuple[_Heading, ...]
    # Level of the heading that the piece starts with.
    level: int | None = None
    # Only parts of a divided table: caption and header repeated above the rows.
    lead: str = ""
    table: TableInfo | None = None
    rows: tuple[int, int] | None = None


class StructureChunker(BaseChunker):
    """Chunks that end where sections, paragraphs and tables end.

    - A chunk never crosses into a section above its own; short sections are joined with the
      ones that follow them.
    - Every chunk starts with the document title and the headings it stands under, so that
      it can be found and understood on its own.
    - A table is a chunk of its own. A long one is divided between rows, and each part
      repeats the caption and the header.
    - Paragraphs longer than a chunk are divided between sentences, with a small overlap.

    Documents without layout are chunked by :class:`DeterministicChunker`.
    """

    CHUNKER_VERSION = 1

    def __init__(
        self,
        chunk_size: int = 1200,
        chunk_overlap: int = 150,
        *,
        table_aware: bool = True,
        context: bool = True,
    ) -> None:
        if chunk_size < 100:
            raise ChunkingError(f"chunk_size must be at least 100, got {chunk_size}")
        if not 0 <= chunk_overlap <= chunk_size // 2:
            raise ChunkingError(
                f"chunk_overlap must be between 0 and half of chunk_size, got {chunk_overlap}"
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.table_aware = table_aware
        self.context = context
        self._plain = DeterministicChunker()

    def fingerprint_payload(self) -> dict[str, Any]:
        return {
            "chunker": f"{type(self).__module__}.{type(self).__qualname__}",
            "version": self.CHUNKER_VERSION,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "table_aware": self.table_aware,
            "context": self.context,
        }

    def chunk(self, document: Document) -> Sequence[Chunk]:
        if document.layout is None:
            return self._plain.chunk(document)
        text = document.raw_content or ""
        pieces = self._join_short(self._pieces(text, document.layout))
        chunks: list[Chunk] = []
        for piece in pieces:
            chunk = self._build(document, text, document.layout, piece, len(chunks))
            if chunk is not None:
                chunks.append(chunk)
        return chunks

    def _pieces(self, text: str, layout: DocumentLayout) -> list[_Piece]:
        pieces: list[_Piece] = []
        stack: list[_Heading] = []
        # Start of headings that wait for their content, and what they stand under.
        waiting: tuple[int, tuple[_Heading, ...], int] | None = None
        for block in layout.blocks:
            if block.kind == BlockKind.HEADING:
                while stack and stack[-1][0] >= block.level:
                    stack.pop()
                waiting = waiting or (block.start, tuple(stack), block.level)
                title = " ".join(text[block.start : block.end].strip("#=- \n\t").split())
                stack.append((block.level, title or "-"))
                continue
            section = tuple(stack)
            last = pieces[-1] if pieces else None
            is_table = block.kind == BlockKind.TABLE and self.table_aware
            if waiting is not None:
                start, above, level = waiting
                piece = _Piece(start, block.end, above, section, level)
            elif (
                last is not None
                and not is_table
                and last.table is None
                and block.end - last.start <= self.chunk_size
            ):
                last.end = block.end
                continue
            else:
                piece = _Piece(block.start, block.end, section, section)
            waiting = None
            if is_table:
                piece.table = block.table or TableInfo(header=(), rows=0)
                piece.rows = (1, piece.table.rows)
            if piece.end - piece.start <= self.chunk_size:
                pieces.append(piece)
            elif is_table:
                pieces += self._table_parts(text, block.start, piece)
            else:
                pieces += self._parts(text, piece)
        if waiting is not None:  # headings at the very end
            pieces.append(
                _Piece(waiting[0], layout.blocks[-1].end, waiting[1], tuple(stack), waiting[2])
            )
        return pieces

    def _parts(self, text: str, piece: _Piece) -> list[_Piece]:
        """Divide a piece that is too long; later parts stand under all of its headings."""
        (_, first), *rest = self._spans(text, piece.start, piece.end, self.chunk_size)
        return [
            replace(piece, end=first),
            *(replace(piece, start=a, end=b, above=piece.section, level=None) for a, b in rest),
        ]

    def _table_parts(self, text: str, table_start: int, piece: _Piece) -> list[_Piece]:
        lines: list[tuple[int, int]] = []
        position = table_start
        for line in text[table_start : piece.end].split("\n"):
            lines.append((position, position + len(line)))
            position += len(line) + 1
        separator = next(
            (i for i, (a, b) in enumerate(lines) if b > a and set(text[a:b]) <= set("|-: ")), None
        )
        if separator is None or separator + 1 >= len(lines):
            return self._parts(text, piece)
        # Bounded, or a crafted header would be copied in full for every row.
        lead = text[table_start : lines[separator][1]][: self.chunk_size // 2]
        room = self.chunk_size - len(lead)
        groups: list[tuple[int, int, int, int]] = []  # start, end, first and last row
        for row, (a, b) in enumerate(lines[separator + 1 :], start=1):
            if groups and b - groups[-1][0] <= room:
                groups[-1] = (groups[-1][0], b, groups[-1][2], row)
            else:
                groups.append((a, b, row, row))
        return [
            replace(
                piece, start=a, end=b, above=piece.section, level=None, lead=lead, rows=(low, high)
            )
            for start, end, low, high in groups
            for a, b in self._spans(text, start, end, room)
        ]

    def _spans(self, text: str, start: int, end: int, limit: int) -> list[tuple[int, int]]:
        """Divide a long passage between sentences, else words, with overlap."""
        if end - start <= limit:
            return [(start, end)]
        stops = [m.end() for m in _SENTENCE_END.finditer(text, start, end)] + [end]
        spans: list[tuple[int, int]] = []
        begin = start
        index = 0
        while begin < end:
            stop = begin
            while index < len(stops) and stops[index] - begin <= limit:
                stop = stops[index]
                index += 1
            if stop <= begin:
                # One sentence longer than a chunk.
                stop = min(begin + limit, end)
                spaces = [m.end() for m in _SPACE.finditer(text, begin + limit // 2, stop)]
                stop = spaces[-1] if spaces and stop < end else stop
            spans.append((begin, stop))
            if stop >= end:
                break
            # Repeat the last sentences if they are short enough.
            repeated = [s for s in stops[max(0, index - 20) : index] if begin < s < stop]
            begin = next((s for s in repeated if stop - s <= self.chunk_overlap), stop)
            while index and stops[index - 1] > begin:
                index -= 1
        return spans

    def _join_short(self, pieces: Iterable[_Piece]) -> list[_Piece]:
        """Join a short piece with the next section unless that one is higher up."""
        joined: list[_Piece] = []
        for piece in pieces:
            last = joined[-1] if joined else None
            if (
                last is not None
                and last.table is None
                and piece.table is None
                and last.end - last.start < self.chunk_size // 4
                and piece.end - last.start <= self.chunk_size
                and piece.level is not None
                and piece.level >= (last.level or 1)
                and len(piece.above) >= len(last.above)
            ):
                last.end = piece.end
            else:
                joined.append(piece)
        return joined

    def _build(
        self, document: Document, text: str, layout: DocumentLayout, piece: _Piece, index: int
    ) -> Chunk | None:
        raw = text[piece.start : piece.end]
        body = raw.strip()
        if not body:
            return None
        start = piece.start + len(raw) - len(raw.lstrip())
        end = start + len(body)
        if piece.lead:
            body = f"{piece.lead}\n{body}"
        path = [title[:_MAX_NAME] for _, title in piece.section]
        content = body
        if self.context:
            title = document.title[:_MAX_NAME]
            parts = [name[:_MAX_NAME] for _, name in piece.above]
            if title != (parts or path or [""])[0]:
                parts.insert(0, title)
            while len(parts) > 2 and sum(map(len, parts)) > _MAX_CONTEXT:
                del parts[1]
            if parts:
                content = f"{' > '.join(parts)}\n\n{body}"
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        extra: dict[str, Any] = {
            "document_title": document.title,
            "source_type": str(document.source_type),
            "kind": "table" if piece.table else "text",
            # Where the document's own words begin in ``content``.
            "context_chars": len(content) - len(body),
        }
        if document.file_path is not None:
            extra["file_path"] = document.file_path
        if path:
            extra["section_path"] = path
        modified = document.metadata.get("document_modified")
        if modified:
            extra["document_modified"] = str(modified)
        page = layout.page_at(start)
        last_page = layout.page_at(end - 1)
        if page is not None and last_page is not None and last_page != page:
            extra["page_end"] = last_page
        if piece.table is not None:
            extra["table"] = {
                "caption": piece.table.caption,
                "columns": [name[:_MAX_NAME] for name in piece.table.header],
                "rows": list(piece.rows) if piece.rows else None,
            }
        return Chunk(
            id=uuid5(
                RAGFORGE_CHUNK_NAMESPACE, f"urn:ragforge:chunk:{document.id}:{index}:{digest}"
            ),
            document_id=document.id,
            chunk_index=index,
            content=content,
            token_count=approximate_token_count(content),
            content_hash=digest,
            metadata=ChunkMetadata(
                page_number=page,
                section_header=path[-1] if path else None,
                start_char_idx=start,
                end_char_idx=end,
                extra=extra,
            ),
        )


__all__ = ["StructureChunker"]
