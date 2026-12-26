"""Sharing the container's memory, slots and time between extractions (M2.6)."""

from __future__ import annotations

import asyncio
import io
import logging
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from docx.styles.styles import Styles

from ragforge.core.config import Settings
from ragforge.core.metrics import PipelineMetrics
from ragforge.core.resources import container_memory_limit, oom_kills, plan_extraction
from ragforge.domain.enums import MimeType
from ragforge.domain.exceptions import (
    DocumentExtractionError,
    DocumentTooLargeError,
    ExtractionBusyError,
    ExtractionCancelledError,
    ExtractionTimeoutError,
)
from ragforge.extraction import runner
from ragforge.extraction.formats import extract
from ragforge.extraction.gate import ExtractionGate
from ragforge.extraction.model import ExtractionFailure, ExtractionLimits
from ragforge.extraction.runner import SubprocessDocumentExtractor, build_extractor
from tests.document_files import HANDBOOK_HTML, handbook_docx, handbook_pdf

MB = 1024 * 1024
A, B, C = UUID(int=1), UUID(int=2), UUID(int=3)
LIMITS = ExtractionLimits(timeout_seconds=30)
linux_only = pytest.mark.skipif(sys.platform != "linux", reason="needs /proc and signals")


# --------------------------------------------------------------------------------------
# The memory of the container
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("container_mb", "concurrent", "memory_mb"),
    [
        (None, 2, 192),  # no limit
        (1024, 2, 192),  # the production compose file: 640 + 2 x 192
        (1023, 1, 192),  # fewer at once before less memory for each
        (832, 1, 192),
        (831, 1, 191),
        (768, 1, 128),
        (767, 0, 192),  # nothing a parser could start with
        (450, 0, 192),
    ],
)
def test_extractions_share_what_the_container_has(
    container_mb: int | None, concurrent: int, memory_mb: int
) -> None:
    container = None if container_mb is None else container_mb * MB
    plan = plan_extraction(concurrent=2, memory_mb=192, reserved_mb=640, container_bytes=container)
    assert (plan.concurrent, plan.memory_mb) == (concurrent, memory_mb)
    reduced = (concurrent, memory_mb) != (2, 192)
    assert (plan.problem is not None) == reduced
    if plan.problem:  # says what is missing and what to change
        assert "1024 MB" in plan.problem and "RAGFORGE_EXTRACTION_MAX_CONCURRENT" in plan.problem
    if container is not None and concurrent:
        assert (640 + concurrent * memory_mb) * MB <= container


def test_the_defaults_fit_the_production_container() -> None:
    settings = Settings(_env_file=None)
    compose = (Path(__file__).parents[2] / "deploy/compose.production.yml").read_text("utf-8")
    assert "RAGFORGE_API_MEMORY:-1g" in compose
    plan = plan_extraction(
        concurrent=settings.extraction_max_concurrent,
        memory_mb=settings.extraction_max_memory_mb,
        reserved_mb=settings.extraction_reserved_memory_mb,
        container_bytes=1024 * MB,
    )
    assert (plan.concurrent, plan.problem) == (2, None)


def test_container_limits_are_read_from_both_cgroup_versions(tmp_path: Path) -> None:
    v2, v1 = tmp_path / "memory.max", tmp_path / "limit_in_bytes"
    assert container_memory_limit((v2, v1)) is None
    v1.write_text("9223372036854771712\n")  # version 1 without a limit
    assert container_memory_limit((v2, v1)) is None
    v1.write_text("536870912\n")
    assert container_memory_limit((v2, v1)) == 512 * MB
    v2.write_text("1073741824\n")
    assert container_memory_limit((v2, v1)) == 1024 * MB
    v2.write_text("max\n")
    assert container_memory_limit((v2,)) is None
    events = tmp_path / "memory.events"
    assert oom_kills(events) == 0
    events.write_text("low 0\nhigh 0\nmax 7\noom 3\noom_kill 2\noom_group_kill 0\n")
    assert oom_kills(events) == 2


async def test_a_small_container_is_reported_and_obeyed(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    metrics = PipelineMetrics()
    monkeypatch.setattr(runner, "container_memory_limit", lambda: 850 * MB)
    with caplog.at_level(logging.WARNING):
        extractor = build_extractor(Settings(_env_file=None), metrics)
    assert (extractor.max_concurrent, extractor.limits.max_memory_bytes) == (1, 192 * MB)
    assert "only 1 at once" in caplog.text
    assert metrics.extraction_slots == 1
    monkeypatch.setattr(runner, "container_memory_limit", lambda: 450 * MB)
    none = build_extractor(Settings(_env_file=None), metrics)
    with pytest.raises(ExtractionBusyError) as caught:
        await none.extract("a.txt", b"text")
    assert caught.value.kind == "unavailable"
    assert metrics.uploads_rejected_total == {"unavailable": 1}


# --------------------------------------------------------------------------------------
# Turns
# --------------------------------------------------------------------------------------


class Work:
    """Holds slots of a gate until told to let go, and records the order of the starts."""

    def __init__(self, gate: ExtractionGate) -> None:
        self.gate = gate
        self.started: list[str] = []
        self._release: dict[str, asyncio.Event] = {}
        self.tasks: dict[str, asyncio.Task[None]] = {}

    async def add(self, name: str, tenant: UUID | None) -> None:
        self._release[name] = asyncio.Event()

        async def hold() -> None:
            async with self.gate.slot(tenant):
                self.started.append(name)
                await self._release[name].wait()

        self.tasks[name] = asyncio.create_task(hold())
        await asyncio.sleep(0)

    async def finish(self, name: str) -> None:
        self._release[name].set()
        await self.tasks[name]
        await asyncio.sleep(0)


async def test_one_tenant_never_holds_every_slot() -> None:
    work = Work(ExtractionGate(2, max_waiting=8, per_tenant=4))
    await work.add("a1", A)
    await work.add("a2", A)
    assert (work.started, work.gate.running, work.gate.waiting) == (["a1"], 1, 1)
    await work.add("b1", B)  # at once, although A came first
    assert work.started == ["a1", "b1"]
    await work.finish("b1")
    assert work.started == ["a1", "b1"]
    await work.finish("a1")
    assert work.started == ["a1", "b1", "a2"]
    await work.finish("a2")
    assert (work.gate.running, work.gate.waiting) == (0, 0)
    assert not work.gate._running and not work.gate._queues  # nothing stays per tenant


async def test_tenants_take_turns() -> None:
    work = Work(ExtractionGate(1, max_waiting=8, per_tenant=4))
    for name, tenant in (("a1", A), ("a2", A), ("a3", A), ("b1", B), ("b2", B), ("c1", C)):
        await work.add(name, tenant)
    for name in ("a1", "a2", "b1", "c1", "a3", "b2"):
        assert work.started[-1] == name
        await work.finish(name)


async def test_places_are_bounded_per_tenant_and_in_total() -> None:
    work = Work(ExtractionGate(2, max_waiting=3, per_tenant=3))
    for name in ("a1", "a2", "a3"):
        await work.add(name, A)
    with pytest.raises(ExtractionBusyError) as caught:
        work.gate.check(A)
    assert caught.value.kind == "tenant_busy"
    work.gate.check(B)
    await work.add("b1", B)
    await work.add("b2", B)  # the third that waits
    with pytest.raises(ExtractionBusyError) as caught:
        async with work.gate.slot(C):
            pass
    assert caught.value.kind == "busy"
    for name in ("a1", "b1", "a2", "b2", "a3"):
        await work.finish(name)
    assert work.gate.running == work.gate.waiting == 0


async def test_waiting_ends_after_a_while_and_when_cancelled() -> None:
    load: list[tuple[int, int]] = []
    gate = ExtractionGate(
        1, max_waiting=8, wait_seconds=0.05, on_change=lambda r, w: load.append((r, w))
    )
    work = Work(gate)
    await work.add("a1", A)
    with pytest.raises(ExtractionBusyError) as caught:
        async with gate.slot(B):
            pass
    assert caught.value.kind == "queue_timeout"
    await work.add("b1", B)
    work.tasks["b1"].cancel()
    await asyncio.wait([work.tasks["b1"]])
    assert (gate.running, gate.waiting) == (1, 0)
    await work.finish("a1")
    assert load[0] == (1, 0) and (1, 1) in load and load[-1] == (0, 0)


async def test_a_slot_granted_to_someone_who_left_is_passed_on() -> None:
    work = Work(ExtractionGate(1, max_waiting=8))
    await work.add("a1", A)
    await work.add("b1", B)
    await work.add("c1", C)
    work._release["a1"].set()
    await asyncio.sleep(0)  # a1 releases: b1 has the slot but did not run yet
    work.tasks["b1"].cancel()
    await asyncio.wait([work.tasks["b1"]])
    await asyncio.sleep(0)
    assert work.started == ["a1", "c1"]
    await work.finish("c1")
    assert work.gate.running == 0


async def test_random_arrivals_and_departures_never_exceed_the_slots() -> None:
    import random

    chance = random.Random(6)
    gate = ExtractionGate(3, max_waiting=20, per_tenant=6, wait_seconds=0.02)
    most = 0

    async def client(tenant: UUID) -> None:
        nonlocal most
        async with gate.slot(tenant):
            most = max(most, gate.running)
            assert gate._running[tenant] <= 2
            await asyncio.sleep(chance.random() / 100)

    async def visit(tenant: UUID) -> None:
        await asyncio.sleep(chance.random() / 5)
        task = asyncio.create_task(client(tenant))
        await asyncio.sleep(chance.random() / 50)
        if chance.random() < 0.3:
            task.cancel()
        await asyncio.wait([task])
        if not task.cancelled() and task.exception() is not None:
            assert isinstance(task.exception(), ExtractionBusyError)

    await asyncio.gather(*(visit(chance.choice([A, B, C])) for _ in range(400)))
    assert most == 3
    assert (gate.running, gate.waiting, dict(gate._queues)) == (0, 0, {})


# --------------------------------------------------------------------------------------
# Processes
# --------------------------------------------------------------------------------------

Start = Callable[[str], list[Any]]


@pytest.fixture
def replace_child(monkeypatch: pytest.MonkeyPatch) -> Iterator[Start]:
    """Run other code instead of the parser; returns the processes that were started."""
    popen = subprocess.Popen
    started: list[subprocess.Popen[bytes]] = []

    def install(code: str) -> list[subprocess.Popen[bytes]]:
        def start(command: Any, **options: Any) -> subprocess.Popen[bytes]:
            started.append(popen([sys.executable, "-c", code], **options))
            return started[-1]

        monkeypatch.setattr(runner.subprocess, "Popen", start)
        return started

    yield install
    assert all(process.poll() is not None for process in started), "a process was left behind"


HANG = "import time; time.sleep(60)"


async def test_a_client_that_leaves_ends_its_extraction(replace_child: Start) -> None:
    metrics = PipelineMetrics()
    extractor = SubprocessDocumentExtractor(LIMITS, max_concurrent=1, metrics=metrics)
    processes = replace_child(HANG)
    left = asyncio.Event()

    async def abandoned() -> None:
        await left.wait()

    running = asyncio.create_task(extractor.extract("a.txt", b"x", abandoned=abandoned))
    waiting = asyncio.create_task(extractor.extract("b.txt", b"x", abandoned=abandoned))
    await asyncio.sleep(0.3)
    assert (metrics.extraction_running, metrics.extraction_waiting) == (1, 1)
    left.set()
    results = await asyncio.gather(running, waiting, return_exceptions=True)
    assert [type(result) for result in results] == [ExtractionCancelledError] * 2
    assert len(processes) == 1 and processes[0].poll() is not None
    assert (metrics.extraction_running, metrics.extraction_waiting) == (0, 0)
    assert metrics.extractions_total == {"cancelled": 1}
    assert metrics.uploads_rejected_total == {"cancelled": 1}


async def test_shutdown_ends_running_extractions_and_accepts_no_more(replace_child: Start) -> None:
    extractor = SubprocessDocumentExtractor(LIMITS)
    processes = replace_child(HANG)
    task = asyncio.create_task(extractor.extract("a.txt", b"x"))
    await asyncio.sleep(0.2)
    await extractor.close()
    assert processes[0].poll() is not None
    for attempt in (task, extractor.extract("b.txt", b"x")):
        with pytest.raises(ExtractionBusyError) as caught:
            await attempt
        assert caught.value.kind == "unavailable"
    assert len(processes) == 1


@pytest.mark.parametrize(
    ("code", "kind"),
    [
        ("import os; os._exit(9)", "crashed"),
        ("print('not json')", "crashed"),
        ('print(\'{"result": {"text": 5}}\')', "crashed"),
        ("", "crashed"),  # no output
        ("import sys; sys.stdin.close(); sys.exit(3)", "crashed"),
        # More than any result can have, and more errors than are worth keeping.
        ("while True: print('x' * 100_000)", "too_large"),
        ("import sys\nfor _ in range(500): print('e' * 10_000, file=sys.stderr)", "crashed"),
    ],
)
async def test_a_broken_process_costs_only_its_own_file(
    replace_child: Start, code: str, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    metrics = PipelineMetrics()
    limits = ExtractionLimits(timeout_seconds=30, max_chars=10_000, max_blocks=100)
    extractor = SubprocessDocumentExtractor(limits, max_concurrent=1, metrics=metrics)
    with monkeypatch.context():
        replace_child(code)
        with pytest.raises(DocumentExtractionError) as caught:
            await extractor.extract("a.html", b"<p>" + b"x" * 1_000_000)
    assert caught.value.kind == kind
    assert metrics.extractions_total == {kind: 1}
    monkeypatch.undo()
    assert (await extractor.extract("faq.html", HANDBOOK_HTML)).title == "Acme FAQ"
    assert metrics.extraction_running == 0


async def test_a_process_that_cannot_start_is_lack_of_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise BlockingIOError(11, "Resource temporarily unavailable")

    extractor = SubprocessDocumentExtractor(LIMITS, max_concurrent=1)
    with monkeypatch.context() as patch:
        patch.setattr(runner.subprocess, "Popen", refuse)
        with pytest.raises(ExtractionBusyError) as caught:
            await extractor.extract("a.txt", b"x")
    assert caught.value.kind == "unavailable"
    assert (await extractor.extract("a.txt", b"text")).text == "text"


async def test_extraction_leaves_no_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """Files live in memory and pipes: whatever happens, there is nothing to clean up."""
    names = ("../../etc/passwd.html", "C:\\Windows\\x.html", "a\x00b.html", "\u202e.html", "a.html")
    before = set(os.listdir(tempfile.gettempdir()))
    extractor = SubprocessDocumentExtractor(LIMITS)
    for name in names:  # a name only decides the format; it never becomes a path
        assert (await extractor.extract(name, HANDBOOK_HTML)).title == "Acme FAQ"
    with pytest.raises(DocumentExtractionError):
        await extractor.extract("a.pdf", b"%PDF-1.7 broken")
    slow = SubprocessDocumentExtractor(ExtractionLimits(timeout_seconds=0.01))
    with pytest.raises(ExtractionTimeoutError):
        await slow.extract("a.pdf", handbook_pdf())
    created = set(os.listdir(tempfile.gettempdir())) - before
    assert [name for name in created if "passwd" in name or name.endswith((".html", ".pdf"))] == []


@linux_only
async def test_a_process_gives_way_first_and_never_outlives_the_service() -> None:
    """The kernel ends the extraction, not the API, and ends it together with the API."""
    code = """
import asyncio, os, subprocess, sys
from ragforge.extraction import runner
popen = subprocess.Popen
def start(command, **options):
    process = popen(command, **options)
    print(process.pid, flush=True)
    return process
runner.subprocess.Popen = start
extractor = runner.SubprocessDocumentExtractor(runner.ExtractionLimits())
data = b"<p>" + b"<b></b>" * 900_000
asyncio.run(extractor.extract("a.html", data))
"""
    service = subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.PIPE, env=dict(os.environ)
    )
    assert service.stdout is not None
    pid = int(service.stdout.readline())
    status = Path(f"/proc/{pid}/oom_score_adj")
    deadline = time.monotonic() + 10
    while status.read_text().strip() != "1000":
        assert time.monotonic() < deadline
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)
    assert os.getpriority(os.PRIO_PROCESS, pid) == os.getpriority(os.PRIO_PROCESS, 0) + 10
    service.kill()
    service.wait()
    deadline = time.monotonic() + 5
    while (
        Path(f"/proc/{pid}").exists() and "State:\tZ" not in Path(f"/proc/{pid}/status").read_text()
    ):
        assert time.monotonic() < deadline, "the extraction outlived the service"
        await asyncio.sleep(0.02)


@linux_only
async def test_the_memory_of_a_process_is_its_own() -> None:
    ballast = bytearray(os.urandom(1024)) * (300 * 1024)  # 300 MB in this process
    metrics = PipelineMetrics()
    extractor = SubprocessDocumentExtractor(LIMITS, metrics=metrics)
    await extractor.extract("faq.html", HANDBOOK_HTML)
    assert 20 * MB < metrics.extraction_peak_memory_bytes < 192 * MB
    assert len(ballast) == 300 * MB


@linux_only
async def test_a_process_ended_by_the_kernel_is_out_of_memory(
    replace_child: Start, monkeypatch: pytest.MonkeyPatch
) -> None:
    kills = iter([0, 1, 1, 1])
    monkeypatch.setattr(runner, "oom_kills", lambda: next(kills))
    replace_child("import os, signal; os.kill(os.getpid(), signal.SIGKILL)")
    extractor = SubprocessDocumentExtractor(LIMITS)
    for error, kind in ((DocumentTooLargeError, "memory"), (DocumentExtractionError, "crashed")):
        with pytest.raises(error) as caught:
            await extractor.extract("a.txt", b"x")
        assert caught.value.kind == kind
    replace_child("import os, signal; os.kill(os.getpid(), signal.SIGXCPU)")
    monkeypatch.setattr(runner, "oom_kills", lambda: 0)
    with pytest.raises(ExtractionTimeoutError):
        await extractor.extract("a.txt", b"x")


# --------------------------------------------------------------------------------------
# Files made to cost more than they show
# --------------------------------------------------------------------------------------


def _docx(replacements: dict[str, Callable[[bytes], bytes]], **extra: bytes) -> bytes:
    output = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(handbook_docx())) as source,
        zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive,
    ):
        for name in source.namelist():
            archive.writestr(name, replacements.get(name, lambda c: c)(source.read(name)))
        for name, content in extra.items():
            archive.writestr(name, content)
    return output.getvalue()


@pytest.mark.parametrize(
    ("mime", "data"),
    [
        (MimeType.HTML, b"<p>a</p>" * 101),
        (MimeType.TXT, b"ab\n\n" * 101),
        (MimeType.MARKDOWN, b"# a\n\n" * 101),
        (
            MimeType.DOCX,
            _docx(
                {
                    "word/document.xml": lambda c: c.replace(
                        b"<w:sectPr", b"<w:p><w:r><w:t>a</w:t></w:r></w:p>" * 101 + b"<w:sectPr", 1
                    )
                }
            ),
        ),
    ],
    ids=["html", "text", "markdown", "docx"],
)
def test_the_number_of_blocks_is_limited(mime: MimeType, data: bytes) -> None:
    """Each block costs the API process, which no memory limit protects, about 1 KB."""
    with pytest.raises(ExtractionFailure, match="more than 100 paragraphs") as caught:
        extract(data, mime, ExtractionLimits(max_blocks=100))
    assert caught.value.kind == "too_large"
    assert extract(data, mime, ExtractionLimits()).text


def test_an_archive_that_lies_about_its_size_is_refused() -> None:
    """The size in the directory decides about unpacking, so unpacking stops there."""
    data = bytearray(_docx({"word/document.xml": lambda c: c + b" " * 50_000_000}))
    with zipfile.ZipFile(io.BytesIO(bytes(data))) as archive:
        entry = archive.getinfo("word/document.xml")
    real = entry.file_size.to_bytes(4, "little")
    assert data.count(real) == 2  # local header and directory
    lie = bytes(data).replace(real, (1000).to_bytes(4, "little"))
    limits = ExtractionLimits(max_unpacked_bytes=10_000_000)
    with pytest.raises(ExtractionFailure) as caught:
        extract(bytes(data), MimeType.DOCX, limits)
    assert caught.value.kind == "too_large"
    with pytest.raises(ExtractionFailure) as caught:
        extract(lie, MimeType.DOCX, limits)
    assert caught.value.kind == "invalid"


def test_entries_with_foreign_paths_are_never_written(tmp_path: Path) -> None:
    names = ("../../evil.txt", "/etc/cron.d/evil", "C:\\evil.txt", "word/../../evil.xml")
    data = _docx({}, **dict.fromkeys(names, b"evil"))
    before = set(tmp_path.iterdir())
    result = extract(data, MimeType.DOCX, LIMITS)
    assert result.title == "Acme Travel Policy" and "evil" not in result.text
    assert set(tmp_path.iterdir()) == before and not Path("../../evil.txt").exists()


def test_docx_styles_are_found_as_before() -> None:
    """Looked up once per style: with, without, and with an unknown style."""

    def styles(content: bytes) -> bytes:
        added = "".join(
            f"<w:p><w:pPr><w:pStyle w:val='{style}'/></w:pPr><w:r><w:t>{text}</w:t></w:r></w:p>"
            for style, text in (
                ("Heading1", "One"),
                ("NoSuchStyle", "plain"),
                ("Heading1", "Two"),
                ("ListBullet", "item"),
                ("DefaultParagraphFont", "a character style"),
                ("Title", "Three"),
            )
        )
        return content.replace(b"<w:sectPr", added.encode() + b"<w:sectPr", 1)

    text = extract(_docx({"word/document.xml": styles}), MimeType.DOCX, LIMITS).text
    assert text.endswith("# One\n\nplain\n\n# Two\n\n- item\n\na character style\n\n# Three")


def test_the_style_table_is_not_searched_for_every_paragraph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """300,000 paragraphs without a style took minutes: each one searched all styles."""
    searches: list[Any] = []
    default = Styles.default

    def counted(self: Styles, style_type: Any) -> Any:
        searches.append(style_type)
        return default(self, style_type)

    monkeypatch.setattr(Styles, "default", counted)
    paragraph = b"<w:p><w:r><w:t>ab</w:t></w:r></w:p>"
    data = _docx(
        {"word/document.xml": lambda c: c.replace(b"<w:sectPr", paragraph * 2_000 + b"<w:sectPr")}
    )
    assert extract(data, MimeType.DOCX, LIMITS).report.paragraphs == 2_001
    assert len(searches) < 10  # at most one for every style that is used
