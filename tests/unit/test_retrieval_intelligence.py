"""Question analysis, near-duplicates, passage judgments and corpora made of files (M2.3)."""

import hashlib
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from ragforge.adapters.fusion import ReciprocalRankFusion
from ragforge.adapters.fusion.relative_score import RelativeScoreFusion
from ragforge.domain.exceptions import DatasetValidationError, DocumentNotFoundError
from ragforge.domain.models import (
    Chunk,
    ChunkMetadata,
    EvidenceFact,
    EvidencePassage,
    RetrievedChunk,
)
from ragforge.evaluation import catalog
from ragforge.evaluation.passages import found_facts, page_accuracy, score_passages
from ragforge.extraction.formats import detect_format, extract
from ragforge.extraction.lines import _BULLET
from ragforge.extraction.model import ExtractionLimits
from ragforge.services.context import without_near_duplicates
from ragforge.services.query_analysis import QueryKind, analyze_query
from tests.document_files import handbook_pdf, pdf

LONG = (
    "Employees who travel for work book trains in second class and keep the receipts for ten "
    "years, because the tax office may ask for them at any time and without notice."
)


def _item(content: str, path: str = "a.pdf", page: int | None = None, **extra: Any) -> Any:
    chunk = Chunk(
        id=uuid4(),
        document_id=uuid4(),
        content=content,
        chunk_index=0,
        content_hash="h",
        token_count=1,
        metadata=ChunkMetadata(page_number=page, extra={"file_path": path, **extra}),
    )
    return RetrievedChunk(chunk=chunk, score=0.5, retrieval_type="dense", rank=9)


@pytest.mark.parametrize(
    ("question", "kind"),
    [
        ("What does PR.DS-11 require?", QueryKind.IDENTIFIER),
        ("Is SP 800-63B still valid?", QueryKind.IDENTIFIER),
        ('Where is "place of business" defined?', QueryKind.IDENTIFIER),
        ("refund deadline", QueryKind.KEYWORDS),
        ("How long do I have to ask for a refund?", QueryKind.QUESTION),
        ("What changed on the 1st of March 2025?", QueryKind.QUESTION),
        (LONG, QueryKind.NARRATIVE),
        ("", QueryKind.KEYWORDS),
    ],
)
def test_the_form_of_a_question_is_recognized(question: str, kind: QueryKind) -> None:
    assert analyze_query(question).kind == kind


@pytest.mark.parametrize("fusion", [ReciprocalRankFusion(), RelativeScoreFusion()])
def test_channel_weights_apply_to_a_copy(fusion: Any) -> None:
    dense, lexical = [_item("d")], [_item("l")]
    for items, kind in ((dense, "dense"), (lexical, "lexical")):
        items[0] = items[0].model_copy(update={"retrieval_type": kind, "rank": 1})
    favoured = fusion.weighted(1.0, 5.0).fuse(dense, lexical, top_k=2)
    assert favoured[0].chunk.content == "l"
    assert fusion.weighted(5.0, 1.0).fuse(dense, lexical, top_k=2)[0].chunk.content == "d"
    plain = fusion.fuse(dense, lexical, top_k=2)
    assert plain[0].score == pytest.approx(plain[1].score), "the original keeps its weights"


def test_repeated_paragraphs_are_dropped_but_not_different_numbers() -> None:
    other_year = LONG.replace("ten years", "10 years"), LONG.replace("ten years", "6 years")
    items = [_item(LONG), _item(LONG + " Yes."), _item(other_year[0]), _item(other_year[1])]
    kept = without_near_duplicates(items)
    assert [k.chunk.content for k in kept] == [LONG, *other_year]
    assert [k.rank for k in kept] == [1, 2, 3]
    assert len(without_near_duplicates([_item("Yes."), _item("Yes.")])) == 2, "too short to judge"


FACTS = [
    EvidenceFact(any_of=[EvidencePassage(document="a.pdf", text="within 14 days", pages=[3])]),
    EvidenceFact(
        any_of=[
            EvidencePassage(document="a.pdf", text="costs $29", pages=[4]),
            EvidencePassage(document="b.pdf", text="29 dollars", pages=[1]),
        ]
    ),
]


def test_passages_are_judged_by_document_text_and_page() -> None:
    chunks = [
        _item("Refunds are possible within 14 weeks."),
        _item("**Refund**: within  14 days.", page=2, page_end=3),
        _item("within 14 days", path="b.pdf", page=3),
        _item("It is 29 dollars.", path="b.pdf", page=7),
    ]
    found = found_facts(chunks, FACTS)
    assert found == [set(), {0}, set(), {1}]
    assert score_passages(found, 2, [1, 2, 4]) == {
        "passage_mrr": 0.5,
        "passage_recall@1": 0.0,
        "passage_recall@2": 0.5,
        "passage_recall@4": 1.0,
    }
    assert page_accuracy(chunks, FACTS) == 0.5, "one chunk names the wrong page"
    assert page_accuracy(chunks[:1], FACTS) is None


# --- corpora made of files ------------------------------------------------------------------


def _sources(directory: Path, data: bytes, sha256: str | None = None) -> Path:
    (directory / "h.pdf").write_bytes(data)
    entry = {
        "path": "docs/h.pdf",
        "file": "h.pdf",
        "url": "https://example.org/h.pdf",
        "sha256": sha256 or hashlib.sha256(data).hexdigest(),
        "title": "Handbook",
        "license": "CC0-1.0",
    }
    path = directory / "sources.json"
    path.write_text(json.dumps([entry]), encoding="utf-8")
    return path


def test_files_become_a_corpus_with_pages(tmp_path: Path) -> None:
    target = catalog.import_files(
        _sources(tmp_path, handbook_pdf()), tmp_path, tmp_path / "out/corpus.jsonl"
    )
    [document] = catalog.load_corpus(target)
    assert document.path == "docs/h.pdf" and "AES-256" in document.content
    assert document.layout is not None


def test_another_version_of_a_file_is_refused(tmp_path: Path) -> None:
    sources = _sources(tmp_path, handbook_pdf(), sha256="0" * 64)
    with pytest.raises(DatasetValidationError, match="not the version"):
        catalog.import_files(sources, tmp_path, tmp_path / "corpus.jsonl")
    (tmp_path / "h.pdf").unlink()
    with pytest.raises(DocumentNotFoundError, match=r"example\.org"):
        catalog.import_files(sources, tmp_path, tmp_path / "corpus.jsonl")
    assert not (tmp_path / "corpus.jsonl").exists()


def test_questions_about_real_documents_are_consistent() -> None:
    """The corpus is generated from downloads; the questions must be valid without it."""
    root = Path(__file__).resolve().parents[2] / "benchmarks/usgov"
    sources = {s["path"]: s for s in json.loads((root / "sources.json").read_text("utf-8"))}
    questions: list[set[str]] = []
    for split in ("dev", "test"):
        cases = json.loads((root / f"{split}.json").read_text("utf-8"))["cases"]
        assert len(cases) == 31
        for case in cases:
            assert set(case.get("relevance", {})) <= set(sources), case["id"]
            assert case.get("answerable", True) == bool(case.get("evidence")), case["id"]
            for fact in case.get("evidence", []):
                assert {p["document"] for p in fact["any_of"]} <= set(case["relevance"])
        questions.append({c["question"] for c in cases})
    assert not questions[0] & questions[1]
    assert all(s["url"].startswith("https://") and len(s["sha256"]) == 64 for s in sources.values())


# --- pages that real files contain ----------------------------------------------------------


def test_a_page_printed_sideways_is_read() -> None:
    def sideways(page: Any) -> None:
        page.rotate(90)
        page.setFont("Helvetica", 10)
        for number, line in enumerate(["Function Govern sets the policy.", "It is reviewed."]):
            page.drawString(100, -100 - number * 14, line)

    data = pdf([sideways])
    text = extract(data, detect_format("a.pdf", data), ExtractionLimits()).text
    assert "Function Govern sets the policy." in text
    assert text.index("Govern") < text.index("reviewed")


@pytest.mark.parametrize(
    ("line", "bullet"),
    [("o Second level", True), ("o 3 items", True), ("• x", True), ("o'clock", False),
     ("of the year", False), ("o lower case", False)],
)  # fmt: skip
def test_bullets_of_the_second_level(line: str, bullet: bool) -> None:
    assert bool(_BULLET.match(line)) is bullet
