"""Structure of an extracted document, as offsets into its canonical text.

Every format is reduced to one canonical Markdown-like text plus this description. Offsets
instead of copies keep one source of truth: whatever a chunk contains can be traced back to a
position, and from there to a page and a section.
"""

from bisect import bisect_right
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class BlockKind(StrEnum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    TABLE = "table"
    CODE = "code"


class TableInfo(BaseModel):
    """What a table block contains, beyond its rendered text."""

    model_config = ConfigDict(frozen=True)

    caption: str | None = None
    header: tuple[str, ...]
    rows: int
    page: int | None = None


class LayoutBlock(BaseModel):
    """One block: ``text[start:end]`` of the canonical text."""

    model_config = ConfigDict(frozen=True)

    kind: BlockKind
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    # Headings only: 1 (top) to 6.
    level: int = 0
    table: TableInfo | None = None


class PageStart(BaseModel):
    """Page ``number`` begins at ``offset`` of the canonical text."""

    model_config = ConfigDict(frozen=True)

    offset: int = Field(ge=0)
    number: int = Field(ge=1)


class DocumentLayout(BaseModel):
    """Blocks in reading order and, for paged formats, where each page starts."""

    model_config = ConfigDict(frozen=True)

    blocks: tuple[LayoutBlock, ...] = ()
    pages: tuple[PageStart, ...] = ()

    def page_at(self, offset: int) -> int | None:
        """Page that contains ``offset``; None for formats without pages."""
        position = bisect_right(self.pages, offset, key=lambda p: p.offset)
        return self.pages[position - 1].number if position else None


__all__ = ["BlockKind", "DocumentLayout", "LayoutBlock", "PageStart", "TableInfo"]
