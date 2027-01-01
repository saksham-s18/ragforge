"""What code that a crafted file starts in the parser process can reach: nothing (Linux)."""

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from ragforge.core.config import Settings
from ragforge.domain.exceptions import DocumentExtractionError, ExtractionTimeoutError
from ragforge.extraction import runner, sandbox
from ragforge.extraction.child import _isolate
from ragforge.extraction.runner import build_extractor
from tests.document_files import handbook_docx, handbook_pdf, scanned_pdf

needs_landlock = pytest.mark.skipif(
    not sandbox.available(), reason="needs Linux with Landlock on x86_64 or aarch64"
)

# Runs in a process restricted like the parser process, as if an exploit had taken it over.
_PROBE = r"""
import json, os, resource, signal, socket, subprocess, sys, threading
from ragforge.extraction.child import _isolate
assert _isolate(required=True)
secret, parent, port = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
reached = {}

def attempt(name, action):
    try:
        action()
    except OSError as exc:
        reached[name] = type(exc).__name__
    else:
        reached[name] = "REACHED"

attempt("secret", lambda: open(secret).read())
attempt("directory", lambda: os.listdir(os.path.dirname(secret)))
attempt("write", lambda: open(secret + ".new", "w"))
attempt("overwrite package", lambda: open(json.__file__, "a"))
attempt("environment of the service", lambda: open(f"/proc/{parent}/environ").read())
attempt("memory of the service", lambda: open(f"/proc/{parent}/mem", "rb"))
attempt("signal", lambda: os.kill(parent, 0))
attempt("thread signal", lambda: signal.pidfd_send_signal(os.pidfd_open(parent), 0))
attempt("TCP", lambda: socket.create_connection(("127.0.0.1", port), 3))
attempt("UDP", lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
attempt("Unix socket", lambda: socket.socket(socket.AF_UNIX))
attempt("program", lambda: subprocess.run([sys.executable, "-c", ""]))
attempt("process", lambda: os.fork() or os._exit(0))
attempt("other process group", lambda: os.setpgid(0, 0))
attempt("session", os.setsid)
NOFILE = resource.RLIMIT_NOFILE
attempt("limits of the service", lambda: resource.prlimit(parent, NOFILE, (0, 0)))
attempt("see limits of the service", lambda: resource.prlimit(parent, NOFILE))
attempt("own limits", lambda: resource.prlimit(0, NOFILE, (9, 9)))
attempt("priority of the service", lambda: os.setpriority(os.PRIO_PROCESS, parent, 19))
attempt("processors of the service", lambda: os.sched_setaffinity(parent, {0}))
attempt("scheduling of the service",
        lambda: os.sched_setscheduler(parent, os.SCHED_BATCH, os.sched_param(0)))

# What parsers do need.
import lxml.etree, pdfplumber, pypdfium2, zlib
os.getrandom(8)
assert resource.getrlimit(NOFILE) == resource.prlimit(os.getpid(), NOFILE)
threads = [threading.Thread(target=reached.setdefault, args=("thread", "works")) for _ in range(8)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
print(json.dumps(reached))
sys.stdout.flush()
os.abort()  # still possible: a crash must look like a crash
"""


@needs_landlock
def test_an_exploited_parser_reaches_neither_secrets_nor_network(tmp_path: Path) -> None:
    secret = tmp_path / "secret"
    secret.write_text("value")
    environment = {"PATH": os.environ["PATH"], "PYTHONPATH": runner._import_paths()[0]}
    # Not this process: where the sandbox leaks, it would lose its limits.
    service = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    with socket.create_server(("127.0.0.1", 0)) as server:
        arguments = [str(secret), str(service.pid), str(server.getsockname()[1])]
        done = subprocess.run(
            [sys.executable, "-c", _PROBE, *arguments],
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )
    assert service.poll() is None
    service.kill()
    service.wait()
    reached = json.loads(done.stdout)
    assert reached.pop("thread") == "works"
    assert len(reached) == 21 and set(reached.values()) == {"PermissionError"}, reached
    assert done.returncode == -6, done.stderr


@needs_landlock
async def test_documents_are_extracted_inside_the_sandbox() -> None:
    settings = Settings(_env_file=None, extraction_sandbox="required")
    extractor = build_extractor(settings)
    assert (await extractor.extract("a.pdf", handbook_pdf())).text
    assert (await extractor.extract("a.docx", handbook_docx())).text
    assert (await extractor.extract("a.html", b"<h1>Title</h1><p>Text</p>")).text


@needs_landlock
async def test_text_recognition_with_several_threads_works_inside_the_sandbox() -> None:
    pytest.importorskip("rapidocr")
    settings = Settings(
        _env_file=None,
        extraction_sandbox="required",
        ocr_enabled=True,
        extraction_max_memory_mb=3072,
    )
    processors = os.sched_getaffinity(0)
    os.sched_setaffinity(0, sorted(processors)[:2])  # libraries reserve memory for each of them
    try:
        document = await build_extractor(settings).extract("a.pdf", scanned_pdf())
    finally:
        os.sched_setaffinity(0, processors)
    assert "4711" in document.text


def _instead(monkeypatch: pytest.MonkeyPatch, code: str, *arguments: str) -> None:
    """Start this program instead of the parser."""
    popen = subprocess.Popen

    def start(command: object, **options: object) -> object:
        return popen([sys.executable, "-c", code, *arguments], **options)  # type: ignore[call-overload]

    monkeypatch.setattr(runner.subprocess, "Popen", start)


def _gone(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as file:
            return file.read().rsplit(")", 1)[1].split()[0] == "Z"  # ended, nobody asked yet
    except OSError:
        return True


async def _soon(condition: Callable[[], bool]) -> bool:
    for _ in range(50):
        if condition():
            return True
        await asyncio.sleep(0.05)
    return False


@pytest.mark.skipif(sys.platform != "linux", reason="needs process groups")
@pytest.mark.parametrize("first_ends", [False, True])
async def test_the_timeout_ends_what_the_parser_started(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, first_ends: bool
) -> None:
    """Without a sandbox: a process that keeps the pipes open must not hold the place."""
    _instead(
        monkeypatch,
        "import os, sys, time\n"
        "child = os.fork()\n"
        "if child: open(sys.argv[1], 'w').write(str(child))\n"
        f"if not child or not {first_ends}: time.sleep(30)\n",
        str(tmp_path / "pid"),
    )
    extractor = build_extractor(Settings(_env_file=None, extraction_timeout_seconds=1))
    started = time.monotonic()
    with pytest.raises(ExtractionTimeoutError):
        await extractor.extract("a.txt", b"text")
    assert time.monotonic() - started < 5
    assert await _soon(lambda: _gone(int((tmp_path / "pid").read_text())))


@pytest.mark.skipif(sys.platform != "linux", reason="needs process groups")
async def test_nothing_is_left_behind_after_a_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _instead(
        monkeypatch,
        "import os, sys, time\n"
        "child = os.fork()\n"
        "if not child:\n"
        "    for pipe in range(3): os.close(pipe)\n"
        "    time.sleep(30)\n"
        "open(sys.argv[1], 'w').write(str(child))\n"
        'print(\'{"kind": "invalid", "message": "m"}\')\n',
        str(tmp_path / "pid"),
    )
    with pytest.raises(DocumentExtractionError) as caught:
        await build_extractor(Settings(_env_file=None)).extract("a.txt", b"text")
    assert caught.value.kind == "invalid"  # its answer and exit code were kept
    assert await _soon(lambda: _gone(int((tmp_path / "pid").read_text())))


def _unavailable(paths: object) -> None:
    raise sandbox.SandboxUnavailableError("old kernel")


def test_without_kernel_support_only_a_required_sandbox_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sandbox, "restrict", _unavailable)
    assert _isolate(required=False)
    assert not _isolate(required=True)


@pytest.mark.skipif(sandbox.available(), reason="needs a system without the sandbox")
async def test_a_required_sandbox_refuses_files_where_it_is_missing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    extractor = build_extractor(Settings(_env_file=None, extraction_sandbox="required"))
    assert "uploads are refused" in caplog.text
    with pytest.raises(DocumentExtractionError) as caught:
        await extractor.extract("a.txt", b"text")
    assert caught.value.kind == "unavailable"
    lenient = build_extractor(Settings(_env_file=None))
    assert (await lenient.extract("a.txt", b"text")).text == "text"


@pytest.mark.parametrize("machine", sorted(sandbox._CALLS))
def test_the_filter_program(machine: str) -> None:
    """Interprets the program: every denied call is refused, others and own signals are not."""
    calls = sandbox._CALLS[machine]
    program = sandbox._filter(calls, pid=77)

    def decide(number: int, first: int = 0, third: int = 0, arch: int = calls.architecture) -> int:
        data = {0: number, 4: arch, 16: first, 32: third % 2**32, 36: third >> 32}
        position, value = 0, 0
        while True:
            code = int.from_bytes(program[position : position + 2], "little")
            if_true, if_false = program[position + 2], program[position + 3]
            operand = int.from_bytes(program[position + 4 : position + 8], "little")
            position += 8
            if code == 0x20:
                value = data[operand]
            elif code == 0x06:
                return operand
            else:
                hit = {
                    0x15: value == operand,
                    0x35: value >= operand,
                    0x45: bool(value & operand),
                }[code]
                position += 8 * (if_true if hit else if_false)

    allow, refuse, kill = 0x7FFF0000, 0x00050001, 0x80000000
    assert {decide(number) for number in calls.denied} == {refuse}
    assert decide(0) == decide(1) == decide(9) == allow
    assert (decide(calls.tgkill, 77), decide(calls.tgkill, 78)) == (allow, refuse)
    thread, process = 0x3D0F00, 0x01200011  # the flags that glibc uses
    assert (decide(calls.clone, thread), decide(calls.clone, process)) == (allow, refuse)
    assert decide(calls.clone3) == 0x00050026  # ENOSYS
    assert decide(calls.prlimit, 0) == decide(calls.prlimit, 77) == allow
    assert decide(calls.prlimit, 78) == refuse
    for address in (1, 0x7F0000000000):  # of new limits
        assert decide(calls.prlimit, 0, address) == decide(calls.prlimit, 77, address) == refuse
    assert decide(0, arch=1) == kill
    assert decide(0x40000000 + 41) == kill
