"""Chunks along sections, paragraphs and tables (M2.4)."""

import random
from uuid import UUID

import pytest

from ragforge.adapters.chunkers import DeterministicChunker, StructureChunker
from ragforge.domain.enums import MimeType
from ragforge.domain.exceptions import ChunkingError
from ragforge.domain.models import Chunk, Document
from ragforge.extraction.formats import extract
from ragforge.extraction.markdown import markdown_layout
from ragforge.extraction.model import ExtractionLimits
from tests.document_files import handbook_pdf


def document(text: str, title: str = "Guide") -> Document:
    return Document(
        id=UUID(int=1),
        title=title,
        source_type=MimeType.MARKDOWN,
        content_hash="",
        raw_content=text,
        layout=markdown_layout(text),
        file_path="guide.md",
    )


def chunks(text: str, size: int = 400, overlap: int = 80, title: str = "Guide") -> list[Chunk]:
    return list(StructureChunker(size, overlap).chunk(document(text, title)))


def words(count: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    sentences = []
    while sum(map(len, sentences)) < count:
        sentences.append(f"Sentence {rng.randrange(10_000)} explains the {rng.randrange(99)} rule.")
    return " ".join(sentences)


def test_pages_sections_and_tables_reach_the_chunks() -> None:
    extracted = extract(handbook_pdf(), MimeType.PDF, ExtractionLimits())
    found = StructureChunker(400, 80).chunk(
        Document(
            title="Acme Handbook",
            source_type=MimeType.PDF,
            content_hash="",
            raw_content=extracted.text,
            layout=extracted.layout,
        )
    )
    table = next(c for c in found if c.metadata.extra["kind"] == "table")
    assert table.metadata.page_number == 2
    assert table.metadata.extra["section_path"] == ["Billing", "Refunds"]
    assert table.metadata.extra["table"] == {
        "caption": "Table 1. Plans and prices",
        "columns": ["Plan", "Monthly price", "Storage"],
        "rows": [1, 3],
    }
    assert table.content.startswith("Acme Handbook > Billing > Refunds\n\nTable 1.")
    security = next(c for c in found if "AES-256" in c.content)
    assert (security.metadata.page_number, security.metadata.section_header) == (3, "Security")


def test_chunks_stay_inside_their_section() -> None:
    text = f"# One\n\n{words(300, 1)}\n\n# Two\n\n{words(300, 2)}\n\n## Two A\n\n{words(300, 3)}"
    found = chunks(text)
    assert [c.metadata.extra["section_path"] for c in found] == [["One"], ["Two"], ["Two", "Two A"]]
    assert [c.content.split("\n\n")[0] for c in found] == ["Guide", "Guide", "Guide > Two"]


def test_short_sections_are_joined_with_the_next_ones() -> None:
    text = "# Limits\n\nShort.\n\n## Size\n\n10 MB.\n\n## Time\n\n30 s.\n\n# Other\n\nNew topic."
    found = chunks(text)
    assert len(found) == 1
    # A higher section never joins the end of a lower one.
    text = "# A\n\n" + words(200) + "\n\n## A.1\n\nShort.\n\n# B\n\nShort."
    assert [c.metadata.section_header for c in chunks(text)] == ["A", "A.1", "B"]


def test_headings_without_text_are_kept() -> None:
    found = chunks("# Part\n\n## Chapter\n\nText.\n\n# Appendix")
    assert "# Part\n\n## Chapter\n\nText." in found[0].content
    assert "# Appendix" in found[-1].content


def test_long_paragraphs_are_divided_between_sentences_with_overlap() -> None:
    found = chunks("# Rules\n\n" + words(2_000))
    assert len(found) > 4
    bodies = [c.content[c.metadata.extra["context_chars"] :] for c in found]
    assert all(body.endswith("rule.") for body in bodies)
    assert all(len(body) <= 400 for body in bodies)
    for before, after in zip(bodies, bodies[1:], strict=False):
        assert after.split(". ")[0] in before
    assert found[2].content.startswith("Guide > Rules\n\nSentence")


def test_offsets_name_the_text_of_the_document() -> None:
    text = "# Rules\n\n" + words(1_500) + "\n\n- a\n- b\n"
    covered = 0
    for chunk in chunks(text):
        start, end = chunk.metadata.start_char_idx, chunk.metadata.end_char_idx
        assert start is not None and end is not None
        assert text[start:end] == chunk.content[chunk.metadata.extra["context_chars"] :]
        assert start <= covered + 2
        covered = end
    assert covered == len(text.rstrip())


def test_long_tables_repeat_header_and_caption() -> None:
    rows = "\n".join(f"| item {i} | {i * 7} EUR |" for i in range(60))
    found = chunks(f"# Prices\n\n| Name | Price |\n|---|---|\n{rows}")
    assert len(found) > 3
    assert all("| Name | Price |\n|---|---|\n" in c.content for c in found)
    ranges = [c.metadata.extra["table"]["rows"] for c in found]
    assert ranges[0][0] == 1 and ranges[-1][1] == 60
    assert all(b[0] == a[1] + 1 for a, b in zip(ranges, ranges[1:], strict=False))
    assert sum(c.content.count(" EUR |") for c in found) == 60


def test_a_crafted_table_header_is_not_multiplied() -> None:
    header = "| " + "h" * 5_000 + " | b |"
    rows = "\n".join(f"| {i} | {'v' * 300} |" for i in range(500))
    found = chunks(f"{header}\n|---|---|\n{rows}")
    assert sum(len(c.content) for c in found) < 4 * len(rows)


def test_ids_are_deterministic_and_depend_on_content() -> None:
    text = "# A\n\n" + words(900)
    assert [c.id for c in chunks(text)] == [c.id for c in chunks(text)]
    assert chunks(text)[0].id != chunks(text, title="Other")[0].id


def test_a_word_longer_than_a_chunk_is_cut() -> None:
    assert [len(c.content) for c in chunks("x" * 1_000, title="G")] == [403, 403, 203]


def test_documents_without_layout_are_chunked_as_before() -> None:
    plain = document(words(3_000)).model_copy(update={"layout": None})
    assert StructureChunker().chunk(plain) == DeterministicChunker().chunk(plain)


def test_invalid_sizes_are_refused() -> None:
    with pytest.raises(ChunkingError):
        StructureChunker(50)
    with pytest.raises(ChunkingError):
        StructureChunker(400, 300)
    assert (
        StructureChunker(400).fingerprint_payload() != StructureChunker(500).fingerprint_payload()
    )
