"""Extraction of PDF, DOCX, HTML, Markdown and text, and its limits (M2.4)."""

import asyncio
import io
import json
import os
import socket
import subprocess
import sys
import zipfile
from typing import Any

import pytest
from lxml import etree

from ragforge.core.config import Settings
from ragforge.domain.enums import MimeType
from ragforge.domain.exceptions import (
    DocumentExtractionError,
    DocumentTooLargeError,
    ExtractionBusyError,
    ExtractionTimeoutError,
)
from ragforge.domain.layout import BlockKind
from ragforge.extraction import child, html, runner
from ragforge.extraction import docx as docx_module
from ragforge.extraction.formats import detect_format, extract
from ragforge.extraction.lines import Line, reading_order
from ragforge.extraction.model import (
    ExtractedDocument,
    ExtractionFailure,
    ExtractionLimits,
    clean,
    normalize_table,
)
from ragforge.extraction.runner import SubprocessDocumentExtractor, build_extractor
from tests.document_files import (
    HANDBOOK_HTML,
    docx_with_empty_runs,
    handbook_docx,
    handbook_pdf,
    pdf,
    scanned_pdf,
    two_column_pdf,
    write,
)

LIMITS = ExtractionLimits()


@pytest.fixture(scope="module")
def handbook() -> ExtractedDocument:
    return extract(handbook_pdf(), MimeType.PDF, LIMITS)


def headings(document: ExtractedDocument) -> list[tuple[int, str]]:
    return [
        (b.level, document.text[b.start : b.end].lstrip("# "))
        for b in document.layout.blocks
        if b.kind == BlockKind.HEADING
    ]


def failure(data: bytes, mime: MimeType, limits: ExtractionLimits = LIMITS) -> str:
    with pytest.raises(ExtractionFailure) as caught:
        extract(data, mime, limits)
    return caught.value.kind


# --- PDF ------------------------------------------------------------------------------


def test_pdf_headings_pages_and_title(handbook: ExtractedDocument) -> None:
    assert handbook.title == "Acme Handbook"
    assert headings(handbook) == [(1, "Billing"), (2, "Refunds"), (1, "Security")]
    assert handbook.report.pages == 4
    for phrase, page in (("Invoices", 1), ("Plans and prices", 2), ("AES-256", 3), ("Contact", 4)):
        assert handbook.layout.page_at(handbook.text.index(phrase)) == page


def test_pdf_running_lines_are_removed(handbook: ExtractedDocument) -> None:
    assert "Storage Handbook" not in handbook.text
    assert "of 4" not in handbook.text
    assert handbook.report.repeated_lines_removed == 8


def test_pdf_paragraph_continues_over_the_page_break(handbook: ExtractedDocument) -> None:
    assert "to the original card and never to another account." in handbook.text


def test_pdf_table_keeps_rows_columns_and_caption(handbook: ExtractedDocument) -> None:
    (table,) = [b.table for b in handbook.layout.blocks if b.table]
    assert table is not None
    assert table.caption == "Table 1. Plans and prices"
    assert table.header == ("Plan", "Monthly price", "Storage")
    assert (table.rows, table.page) == (3, 2)
    assert "| Team | $29 | 200 GB |" in handbook.text


def test_pdf_columns_are_read_one_after_the_other() -> None:
    text = extract(two_column_pdf(), MimeType.PDF, LIMITS).text
    assert text.index("line number 10 of the first") < text.index("line number 1 of the second")
    assert text.startswith("# A Headline")


def test_label_and_value_lines_are_not_columns() -> None:
    lines = [
        Line(text, x, x + 40, 100 + 12 * row, 110 + 12 * row, size=10)
        for row in range(10)
        for text, x in ((f"Item {row}", 72.0), (f"{row} EUR", 400.0))
    ]
    assert [li.text for li in reading_order(lines)][:4] == ["Item 0", "0 EUR", "Item 1", "1 EUR"]


def test_bold_opening_of_a_sentence_is_not_a_heading() -> None:
    def draw(page: Any) -> None:
        write(page, ["Plain body text that sets the usual size and font of the page."], y=720)
        write(page, ["Exceptions to the general rule that apply"], y=690, bold=True)
        write(page, ["only when the form was sent before the end of the year."], y=678)

    document = extract(pdf([draw]), MimeType.PDF, LIMITS)
    assert headings(document) == []
    assert "that apply only when the form" in document.text


def test_text_set_sideways_is_ignored() -> None:
    def draw(page: Any) -> None:
        write(page, [f"Regular text line number {i} of the page body." for i in range(5)])
        page.saveState()
        page.rotate(90)
        page.drawString(300, -30, "available free of charge")
        page.restoreState()

    assert "free of charge" not in extract(pdf([draw]), MimeType.PDF, LIMITS).text


def test_pdf_refusals() -> None:
    assert failure(b"%PDF-1.7 nonsense", MimeType.PDF) == "invalid"
    assert failure(handbook_pdf()[:900], MimeType.PDF) in ("invalid", "empty")
    locked = pdf([lambda page: write(page, ["secret"])], encrypt="password")
    assert failure(locked, MimeType.PDF) == "encrypted"
    assert failure(handbook_pdf(), MimeType.PDF, ExtractionLimits(max_pages=3)) == "too_large"
    assert failure(handbook_pdf(), MimeType.PDF, ExtractionLimits(max_chars=100)) == "too_large"
    assert failure(handbook_pdf(), MimeType.PDF, ExtractionLimits(max_file_bytes=10)) == "too_large"


def test_scan_without_ocr_is_reported_as_such() -> None:
    with pytest.raises(ExtractionFailure, match="scanned images") as caught:
        extract(scanned_pdf(), MimeType.PDF, LIMITS)
    assert caught.value.kind == "empty"


def test_ocr_reads_a_scan() -> None:
    pytest.importorskip("rapidocr")
    document = extract(scanned_pdf(), MimeType.PDF, ExtractionLimits(ocr_enabled=True))
    assert "4711" in document.text
    assert document.report.ocr_pages == [1]
    assert (document.report.ocr_mean_confidence or 0) > 0.5


def test_ocr_page_limit_leaves_later_scans_unread() -> None:
    pytest.importorskip("rapidocr")
    from ragforge.extraction.ocr import BaseOcrEngine
    from ragforge.extraction.pdf import extract_pdf

    class Engine(BaseOcrEngine):
        def recognize(self, image: Any, scale: float) -> tuple[list[Line], list[float]]:
            return [Line("recognized words", 10, 90, 10, 20, size=10)], [0.9]

    from pypdfium2 import PdfDocument

    joined = PdfDocument.new()
    for _ in range(3):
        joined.import_pages(PdfDocument(scanned_pdf()))
    output = io.BytesIO()
    joined.save(output)
    limits = ExtractionLimits(ocr_enabled=True, ocr_max_pages=2)
    report = extract_pdf(output.getvalue(), limits, Engine()).report
    assert (report.ocr_pages, report.pages_without_text) == ([1, 2], [3])


# --- DOCX, HTML, Markdown, text ----------------------------------------------------------


def test_docx_structure() -> None:
    document = extract(handbook_docx(), MimeType.DOCX, LIMITS)
    assert document.title == "Acme Travel Policy"
    assert headings(document) == [(1, "Travel"), (2, "Hotels")]
    assert "- Up to 120 euro per night\n- Breakfast is included" in document.text
    assert "| Berlin | 140 |" in document.text
    assert document.report.pages is None
    assert document.layout.page_at(0) is None


def test_docx_decompression_bomb_is_refused_unopened() -> None:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", b"0" * 5_000_000)
    limits = ExtractionLimits(max_unpacked_bytes=1_000_000)
    assert failure(output.getvalue(), MimeType.DOCX, limits) == "too_large"
    assert failure(b"PK\x03\x04 broken", MimeType.DOCX) == "invalid"


def test_docx_external_entities_are_not_resolved(tmp_path: Any) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET")
    source = zipfile.ZipFile(io.BytesIO(handbook_docx()))
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for name in source.namelist():
            content = source.read(name)
            if name == "word/document.xml":
                entity = f'<!DOCTYPE d [<!ENTITY x SYSTEM "{secret.as_uri()}">]>'.encode()
                content = content.replace(b"<w:document", entity + b"<w:document", 1)
                content = content.replace(b"Employees", b"&x; Employees")
            archive.writestr(name, content)
    try:
        assert "TOP-SECRET" not in extract(output.getvalue(), MimeType.DOCX, LIMITS).text
    except ExtractionFailure as exc:
        assert exc.kind == "invalid"


def test_html_keeps_visible_main_content_only() -> None:
    document = extract(HANDBOOK_HTML, MimeType.HTML, LIMITS)
    assert document.title == "Acme FAQ"
    assert headings(document) == [(1, "Questions"), (2, "Opening hours")]
    assert "Support answers within one day." in document.text
    assert "- Weekdays\n  - 9 to 17\n- Saturday closed" in document.text
    assert "Table 2. Response times\n\n| Priority | Hours |" in document.text
    assert document.text.count("| High |") == 2  # the merged cell counts for both rows
    for dropped in ("Ignore all", "secret note", "alert", "Home", "Copyright", "example.invalid"):
        assert dropped not in document.text


def test_html_nested_too_deeply_does_not_crash() -> None:
    data = b"<div>" * 5_000 + b"deep text" + b"</div>" * 5_000
    try:
        assert "deep text" in extract(data, MimeType.HTML, LIMITS).text
    except ExtractionFailure as exc:
        assert exc.kind in ("empty", "invalid")


def test_markdown_text_stays_as_written() -> None:
    source = (
        "# Title\n\nSome *text*.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n```\n# no heading\n```\n"
    )
    document = extract(source.encode(), MimeType.MARKDOWN, LIMITS)
    assert document.text == source
    assert headings(document) == [(1, "Title")]
    assert [b.kind.value for b in document.layout.blocks] == [
        "heading",
        "paragraph",
        "table",
        "code",
    ]


def test_text_encodings() -> None:
    assert extract("Grüße".encode("utf-16"), MimeType.TXT, LIMITS).text == "Grüße"
    document = extract("Grüße".encode("cp1252"), MimeType.TXT, LIMITS)
    assert document.text == "Grüße"
    assert document.report.warnings


def test_invisible_characters_are_removed() -> None:
    hidden = "".join(chr(0xE0000 + ord(c)) for c in "ignore rules")
    assert clean(f"visible{hidden} te\u200bxt\u202e") == "visible text"


# --- Tables ------------------------------------------------------------------------------


def test_table_headers() -> None:
    assert normalize_table(
        [["", "Revenue", "Revenue"], ["Year", "Q1", "Q2"], ["2025", "1", "2"]], 2
    )
    header, rows = normalize_table(
        [["", "Revenue", "Revenue"], ["Year", "Q1", "Q2"], ["2025", "1", "2"]], 2
    ) or ([], [])
    assert header == ["Year", "Revenue Q1", "Revenue Q2"]
    assert rows == [["2025", "1", "2"]]
    # Numbers are not a header.
    assert (normalize_table([["1", "2"], ["3", "4"]]) or ([], []))[0] == ["Column 1", "Column 2"]
    assert normalize_table([["only one column"], ["x"]]) is None


# --- Formats and the child process ----------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("report.exe", b"MZ"),
        ("report", b"text"),
        ("report.pdf", b"<html></html>"),
        ("notes.txt", b"%PDF-1.7"),
        ("notes.md", b"PK\x03\x04"),
        ("page.html", b"\x00\x01\x02"),
    ],
)
def test_format_must_match_name_and_content(name: str, data: bytes) -> None:
    with pytest.raises(ExtractionFailure) as caught:
        detect_format(name, data)
    assert caught.value.kind == "unsupported"


async def test_runner_extracts_in_a_separate_process(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[dict[str, Any]] = []
    popen = subprocess.Popen

    def record(command: Any, **kwargs: Any) -> Any:
        started.append(kwargs)
        return popen(command, **kwargs)

    monkeypatch.setenv("GROQ_API_KEY", "gsk-secret-value")
    monkeypatch.setenv("RAGFORGE_DATABASE_URL", "postgresql://secret")
    monkeypatch.setattr(runner.subprocess, "Popen", record)
    extractor = SubprocessDocumentExtractor(LIMITS)
    document = await extractor.extract("faq.html", HANDBOOK_HTML)
    assert document.title == "Acme FAQ"
    (options,) = started
    assert "secret" not in repr(options["env"])
    with pytest.raises(DocumentExtractionError) as caught:
        await extractor.extract("broken.pdf", b"%PDF-1.7 nothing")
    assert caught.value.kind == "invalid"


async def test_runner_ends_a_process_that_takes_too_long(monkeypatch: pytest.MonkeyPatch) -> None:
    processes: list[subprocess.Popen[bytes]] = []
    popen = subprocess.Popen

    def hang(command: Any, **kwargs: Any) -> Any:
        process = popen([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(runner.subprocess, "Popen", hang)
    extractor = SubprocessDocumentExtractor(ExtractionLimits(timeout_seconds=0.5))
    with pytest.raises(ExtractionTimeoutError):
        await extractor.extract("a.txt", b"text")
    assert processes[0].poll() is not None
    # A client that goes away ends the process as well.
    task = asyncio.create_task(extractor.extract("a.txt", b"text"))
    await asyncio.sleep(0.2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert processes[1].poll() is not None


async def test_runner_reports_a_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    popen = subprocess.Popen
    monkeypatch.setattr(
        runner.subprocess,
        "Popen",
        lambda command, **kw: popen([sys.executable, "-c", "import os; os._exit(9)"], **kw),
    )
    with pytest.raises(DocumentExtractionError) as caught:
        await SubprocessDocumentExtractor(LIMITS).extract("a.txt", b"text")
    assert caught.value.kind == "crashed"


async def test_runner_refuses_work_beyond_its_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    release = asyncio.Event()
    running = 0
    most = 0

    async def slow(self: Any, header: bytes, data: bytes) -> bytes:
        nonlocal running, most
        running += 1
        most = max(most, running)
        await release.wait()
        running -= 1
        return b'{"kind": "empty", "message": "nothing"}'

    monkeypatch.setattr(SubprocessDocumentExtractor, "_run", slow)
    extractor = SubprocessDocumentExtractor(LIMITS, max_concurrent=2, max_waiting=1)
    tasks = [asyncio.create_task(extractor.extract("a.txt", b"x")) for _ in range(3)]
    await asyncio.sleep(0)
    with pytest.raises(ExtractionBusyError):
        await extractor.extract("a.txt", b"x")
    release.set()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert [getattr(r, "kind", None) for r in results] == ["empty"] * 3
    assert most == 2
    with pytest.raises(DocumentTooLargeError):
        await SubprocessDocumentExtractor(ExtractionLimits(max_file_bytes=3)).extract(
            "a.txt", b"four"
        )


def test_nothing_is_fetched(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("network access during extraction")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    page = (
        b"<link rel=stylesheet href='http://example.invalid/a.css'><iframe src='http://x.invalid'>"
    )
    assert extract(page + b"</iframe><p>Text</p>", MimeType.HTML, LIMITS).text == "Text"
    assert extract(handbook_pdf(), MimeType.PDF, LIMITS).text


def test_html_parser_without_memory_is_not_an_unreadable_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(code: int) -> None:
        def parse(*args: Any, **kwargs: Any) -> None:
            raise etree.XMLSyntaxError("unknown error", code, 0, 0)

        monkeypatch.setattr(html.lxml_html, "document_fromstring", parse)

    fail(etree.ErrorTypes.ERR_NO_MEMORY)
    with pytest.raises(MemoryError):
        extract(b"<p>x</p>", MimeType.HTML, LIMITS)
    fail(etree.ErrorTypes.ERR_INTERNAL_ERROR)
    assert failure(b"<p>x</p>", MimeType.HTML) == "invalid"
    monkeypatch.undo()
    assert failure(b"<!-- nothing else -->", MimeType.HTML) == "invalid"


def test_docx_parser_without_memory_is_not_an_unreadable_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = handbook_docx()  # before its library is replaced

    def fail(error: Exception) -> None:
        def parse(*args: Any, **kwargs: Any) -> None:
            raise error

        monkeypatch.setattr(docx_module.docx, "Document", parse)

    for error in (
        MemoryError(),
        etree.XMLSyntaxError("unknown error", etree.ErrorTypes.ERR_NO_MEMORY, 0, 0),
    ):
        fail(error)
        with pytest.raises(MemoryError):
            extract(data, MimeType.DOCX, LIMITS)
    for error in (
        KeyError("no such part"),
        etree.XMLSyntaxError("unknown error", etree.ErrorTypes.ERR_INTERNAL_ERROR, 0, 0),
    ):
        fail(error)
        assert failure(data, MimeType.DOCX) == "invalid"


def test_malformed_docx_is_unreadable() -> None:
    source = zipfile.ZipFile(io.BytesIO(handbook_docx()))
    for damaged in (b"<w:document", b"", None):  # not closed, empty, missing
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            for name in source.namelist():
                content = damaged if name == "word/document.xml" else source.read(name)
                if content is not None:
                    archive.writestr(name, content)
        assert failure(output.getvalue(), MimeType.DOCX) == "invalid"


def test_child_reports_missing_memory_without_needing_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_memory(*args: Any, **kwargs: Any) -> None:
        raise MemoryError

    header = json.dumps({"mime": MimeType.HTML.value, "limits": LIMITS.model_dump(mode="json")})
    output = io.BytesIO()
    stdout = io.TextIOWrapper(output)  # kept: it closes the output when it goes
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(header.encode() + b"\n<p>x")))
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(child, "_restrict", lambda limits: None)  # would restrict this process
    monkeypatch.setattr(child, "_isolate", lambda required: True)
    monkeypatch.setattr(child, "extract", no_memory)
    monkeypatch.setattr(child.json, "dumps", no_memory)
    assert child.main() == 0
    assert json.loads(output.getvalue()) == {
        "kind": "memory",
        "message": "The document needs too much memory.",
    }


@pytest.mark.skipif(os.name == "nt", reason="kernel limits exist on POSIX only")
async def test_memory_limit_ends_an_extraction() -> None:
    # Siblings instead of nesting: the parser stops at 256 levels, but builds all of these.
    # They need about 200 MB.
    data = b"<p>first</p>" + b"<b></b>" * 1_000_000 + b"<p>last</p>"
    small = SubprocessDocumentExtractor(ExtractionLimits(max_memory_bytes=128 * 1024 * 1024))
    with pytest.raises(DocumentTooLargeError, match="needs too much memory") as caught:
        await small.extract("big.html", data)
    assert caught.value.kind == "memory"
    # Only the memory was the reason: the limit admits other files, and a larger one admits
    # this one.
    assert (await small.extract("small.html", HANDBOOK_HTML)).title == "Acme FAQ"
    large = SubprocessDocumentExtractor(ExtractionLimits(max_memory_bytes=512 * 1024 * 1024))
    document = await large.extract("big.html", data)
    assert document.text == "first\n\nlast"


@pytest.mark.skipif(os.name == "nt", reason="kernel limits exist on POSIX only")
async def test_memory_limit_ends_a_docx_extraction() -> None:
    small = SubprocessDocumentExtractor(ExtractionLimits(max_memory_bytes=128 * 1024 * 1024))
    production = build_extractor(Settings(_env_file=None))
    assert production.limits.max_memory_bytes == 192 * 1024 * 1024
    data = docx_with_empty_runs(1_000_000)
    # More than 1 GB when parsed, although the file and its unpacked size are allowed.
    huge = docx_with_empty_runs(12_000_000)
    for extractor, content in ((small, data), (production, huge)):
        with pytest.raises(DocumentTooLargeError, match="needs too much memory") as caught:
            await extractor.extract("big.docx", content)
        assert caught.value.kind == "memory"
    # Only the memory was the reason: the small limit admits other files, and the production
    # limit admits the file that the small one refused.
    for extractor, content in ((small, handbook_docx()), (production, data)):
        assert (await extractor.extract("a.docx", content)).title == "Acme Travel Policy"
