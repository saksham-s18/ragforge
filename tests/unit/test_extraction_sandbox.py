"""What code that a crafted file starts in the parser process can reach: nothing (Linux)."""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from ragforge.core.config import Settings
from ragforge.domain.exceptions import DocumentExtractionError
from ragforge.extraction import runner, sandbox
from ragforge.extraction.child import _isolate
from ragforge.extraction.runner import build_extractor
from tests.document_files import handbook_docx, handbook_pdf

needs_landlock = pytest.mark.skipif(
    not sandbox.available(), reason="needs Linux with Landlock on x86_64 or aarch64"
)

# Runs in a process restricted like the parser process, as if an exploit had taken it over.
_PROBE = r"""
import json, os, signal, socket, subprocess, sys, threading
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

# What parsers do need.
import lxml.etree, pdfplumber, pypdfium2, zlib
os.getrandom(8)
threading.Thread(target=lambda: reached.setdefault("thread", "works")).start()
print(json.dumps(reached))
sys.stdout.flush()
os.abort()  # still possible: a crash must look like a crash
"""


@needs_landlock
def test_an_exploited_parser_reaches_neither_secrets_nor_network(tmp_path: Path) -> None:
    secret = tmp_path / "secret"
    secret.write_text("value")
    environment = {"PATH": os.environ["PATH"], "PYTHONPATH": runner._import_paths()[0]}
    with socket.create_server(("127.0.0.1", 0)) as server:
        arguments = [str(secret), str(os.getpid()), str(server.getsockname()[1])]
        done = subprocess.run(
            [sys.executable, "-c", _PROBE, *arguments],
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )
    reached = json.loads(done.stdout)
    assert reached.pop("thread") == "works"
    assert len(reached) == 12 and set(reached.values()) == {"PermissionError"}, reached
    assert done.returncode == -6, done.stderr


@needs_landlock
async def test_documents_are_extracted_inside_the_sandbox() -> None:
    settings = Settings(_env_file=None, extraction_sandbox="required")
    extractor = build_extractor(settings)
    assert (await extractor.extract("a.pdf", handbook_pdf())).text
    assert (await extractor.extract("a.docx", handbook_docx())).text
    assert (await extractor.extract("a.html", b"<h1>Title</h1><p>Text</p>")).text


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
    architecture, denied, tgkill = sandbox._CALLS[machine]
    program = sandbox._filter(architecture, denied, tgkill, pid=77)

    def decide(number: int, argument: int = 0, arch: int = architecture) -> int:
        data = {0: number, 4: arch, 16: argument}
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
                hit = value == operand if code == 0x15 else value >= operand
                position += 8 * (if_true if hit else if_false)

    allow, refuse, kill = 0x7FFF0000, 0x00050001, 0x80000000
    assert {decide(number) for number in denied} == {refuse}
    assert decide(0) == decide(1) == decide(9) == allow
    assert (decide(tgkill, 77), decide(tgkill, 78)) == (allow, refuse)
    assert decide(0, arch=1) == kill
    assert decide(0x40000000 + 41) == kill
