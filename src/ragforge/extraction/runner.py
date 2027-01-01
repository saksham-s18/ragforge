"""Runs extractions in child processes with bounded time, memory and concurrency.

Parsers of complex binary formats are the likeliest place for a crafted file to exhaust memory
or hang, or to run code of its author. A separate process can be killed, it gets neither the
environment (database URL, provider keys) nor open connections of the API, and on Linux it can
reach neither files, network nor other processes (see :mod:`ragforge.extraction.sandbox`).
"""

import asyncio
import contextlib
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from typing import IO, Any
from uuid import UUID

from pydantic import BaseModel, ValidationError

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
from ragforge.extraction import sandbox
from ragforge.extraction.formats import detect_format
from ragforge.extraction.gate import ExtractionGate
from ragforge.extraction.model import (
    EXTRACTION_VERSION,
    ExtractedDocument,
    ExtractionFailure,
    ExtractionLimits,
)
from ragforge.ports.extraction import Abandoned, BaseDocumentExtractor

logger = logging.getLogger(__name__)

# What a Python process needs to start; nothing that could hold a secret.
_ENVIRONMENT = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "LD_LIBRARY_PATH", "LANG", "LC_ALL", "TZ")
_KEPT_ERRORS = 2_000


class _Reply(BaseModel):
    """What the child process writes."""

    result: ExtractedDocument | None = None
    kind: str = "crashed"
    message: str = "The document could not be parsed."
    peak_memory_bytes: int = 0


class SubprocessDocumentExtractor(BaseDocumentExtractor):
    """Parses each file in its own process.

    At most ``max_concurrent`` files are parsed at once and ``max_waiting`` wait for their
    turn; further ones are refused, so that uploads cannot pile up in memory. See
    :class:`ExtractionGate` for what one tenant can take of that.
    """

    def __init__(
        self,
        limits: ExtractionLimits,
        *,
        max_concurrent: int = 2,
        max_waiting: int = 8,
        max_per_tenant: int = 0,
        queue_timeout_seconds: float | None = None,
        metrics: PipelineMetrics | None = None,
        sandbox_required: bool = False,
    ) -> None:
        self.limits = limits
        self._sandbox_required = sandbox_required
        self.max_concurrent = max_concurrent
        self._metrics = metrics
        self._gate = ExtractionGate(
            max_concurrent,
            max_waiting=max_waiting,
            per_tenant=max_per_tenant,
            wait_seconds=queue_timeout_seconds,
            on_change=metrics.set_extraction_load if metrics is not None else None,
        )
        self._processes: set[subprocess.Popen[bytes]] = set()
        self._closed = False

    def fingerprint_payload(self) -> dict[str, Any]:
        return {"version": EXTRACTION_VERSION, "ocr": self.limits.ocr_enabled}

    def check_capacity(self, tenant_id: UUID | None = None) -> None:
        try:
            self._gate.check(tenant_id)
        except ExtractionBusyError as exc:
            self._count_rejection(exc.kind)
            raise

    async def close(self) -> None:
        """End every extraction and accept no more."""
        self._closed = True
        processes = list(self._processes)
        for process in processes:
            _kill(process)
        for process in processes:
            await asyncio.to_thread(process.wait)

    async def extract(
        self,
        name: str,
        data: bytes,
        *,
        tenant_id: UUID | None = None,
        abandoned: Abandoned | None = None,
    ) -> ExtractedDocument:
        work = asyncio.create_task(self._extract(name, data, tenant_id))
        gone = asyncio.create_task(abandoned()) if abandoned is not None else None
        try:
            if gone is not None:
                await asyncio.wait({work, gone}, return_when=asyncio.FIRST_COMPLETED)
                if not work.done() and gone.exception() is None:
                    raise ExtractionCancelledError
            return await asyncio.shield(work)
        finally:
            tasks = [task for task in (work, gone) if task is not None and not task.done()]
            for task in tasks:
                task.cancel()
            if tasks:  # the process has ended when this returns
                await asyncio.wait(tasks)

    async def _extract(self, name: str, data: bytes, tenant_id: UUID | None) -> ExtractedDocument:
        started: float | None = None
        outcome = "error"
        peak: list[int] = []
        try:
            mime = self._accept(name, data)
            async with self._gate.slot(tenant_id):
                started = time.perf_counter()
                result = await self._parse(mime, data, peak)
            outcome = "ok"
            return result
        except DocumentExtractionError as exc:
            outcome = exc.kind
            raise
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        finally:
            if started is None:
                self._count_rejection(outcome)
            elif self._metrics is not None:
                # Without the time spent waiting for a free process.
                seconds = time.perf_counter() - started
                self._metrics.observe_extraction(seconds, outcome, sum(peak))

    def _count_rejection(self, reason: str) -> None:
        if self._metrics is not None:
            self._metrics.inc_upload_rejected(reason)

    def _accept(self, name: str, data: bytes) -> MimeType:
        """Everything that can be said without parsing the file."""
        if len(data) > self.limits.max_file_bytes:
            raise DocumentTooLargeError(
                f"The file exceeds {self.limits.max_file_bytes} bytes.", kind="too_large"
            )
        try:
            return detect_format(name, data)
        except ExtractionFailure as exc:
            raise DocumentExtractionError(exc.message, kind=exc.kind) from exc

    async def _parse(self, mime: MimeType, data: bytes, peak: list[int]) -> ExtractedDocument:
        header = {
            "mime": mime.value,
            "limits": self.limits.model_dump(mode="json"),
            "parent": os.getpid(),
            "sandbox_required": self._sandbox_required,
        }
        output = await self._run(json.dumps(header).encode() + b"\n", data)
        try:
            reply = await asyncio.to_thread(_Reply.model_validate_json, output)
        except ValidationError as exc:
            # The type only: the text quotes the document.
            logger.warning("Extraction process sent an unreadable result")
            raise DocumentExtractionError(_Reply().message, kind="crashed") from exc
        peak.append(reply.peak_memory_bytes)
        if reply.result is not None:
            return reply.result
        too_large = reply.kind in ("too_large", "memory")
        error = DocumentTooLargeError if too_large else DocumentExtractionError
        raise error(reply.message, kind=reply.kind)

    async def _run(self, header: bytes, data: bytes) -> bytes:
        if self._closed:
            raise ExtractionBusyError("The service is shutting down.", kind="unavailable")
        killed_before = oom_kills()
        process = self._start()
        self._processes.add(process)
        # A thread instead of asyncio's subprocesses, which some Windows event loops lack.
        most = self.limits.max_chars * 8 + self.limits.max_blocks * 400
        exchange = asyncio.create_task(asyncio.to_thread(_exchange, process, header, data, most))
        try:
            async with asyncio.timeout(self.limits.timeout_seconds):
                output, errors = await asyncio.shield(exchange)
        except TimeoutError as exc:
            raise ExtractionTimeoutError(self._too_slow()) from exc
        finally:
            if not exchange.done():
                _kill(process)
                await asyncio.wait([exchange])
            self._processes.discard(process)
        if process.returncode == 0 and 0 < len(output) <= most:
            return output
        raise self._ended(process.returncode, len(output) > most, killed_before, errors)

    def _start(self) -> subprocess.Popen[bytes]:
        try:
            return subprocess.Popen(
                [sys.executable, "-m", "ragforge.extraction.child"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={k: os.environ[k] for k in _ENVIRONMENT if k in os.environ}
                | {"PYTHONIOENCODING": "utf-8", "PYTHONPATH": os.pathsep.join(_import_paths())},
                process_group=None if sys.platform == "win32" else 0,  # its own, see _kill
            )
        except OSError as exc:  # no memory or no process ids left
            logger.error("Extraction process could not be started: %s", type(exc).__name__)
            raise ExtractionBusyError(
                "Files cannot be processed at the moment; retry later.", kind="unavailable"
            ) from exc

    def _too_slow(self) -> str:
        return f"The file could not be processed within {self.limits.timeout_seconds:g} s."

    def _ended(
        self, code: int, oversized: bool, killed_before: int, errors: str
    ) -> DocumentExtractionError:
        """Why a process gave no result: ended by a limit, or crashed in native code."""
        if oversized:
            logger.warning("Extraction process sent more than a result can have")
            return DocumentTooLargeError("The document is too large.", kind="too_large")
        logger.warning(
            "Extraction process ended with code %s: %s",
            code,
            errors.strip().rsplit("\n", 1)[-1][:200],
        )
        if self._closed:
            return ExtractionBusyError("The service is shutting down.", kind="unavailable")
        if sys.platform != "win32":
            if code == -signal.SIGXCPU:
                return ExtractionTimeoutError(self._too_slow())
            if code == -signal.SIGKILL and oom_kills() > killed_before:
                return DocumentTooLargeError("The document needs too much memory.", kind="memory")
        return DocumentExtractionError(_Reply().message, kind="crashed")


def _kill(process: subprocess.Popen[bytes]) -> None:
    """End the process and all that it started: one of them could keep the pipes open.

    On Windows, which has no sandbox either, only the process itself.
    """
    if sys.platform == "win32":
        process.kill()
    elif process.returncode is None:  # afterwards the id may belong to somebody else
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)


def _exchange(
    process: subprocess.Popen[bytes], header: bytes, data: bytes, most: int
) -> tuple[bytes, str]:
    """Send the file, receive the result and the end of the error output; wait for the end.

    Unlike ``communicate`` it stops reading after ``most`` bytes: what the process sends is as
    untrusted as the file it parses, and this process has no memory limit of its own.
    """
    assert process.stdin and process.stdout and process.stderr
    errors = bytearray()

    def send(stream: IO[bytes]) -> None:
        with contextlib.suppress(OSError):  # it ended without reading everything
            stream.write(header)
            stream.write(data)
        with contextlib.suppress(OSError):
            stream.close()

    def keep_last(stream: IO[bytes]) -> None:
        while chunk := stream.read(1_024):
            errors.extend(chunk)
            del errors[:-_KEPT_ERRORS]

    threads = [
        threading.Thread(target=send, args=(process.stdin,), daemon=True),
        threading.Thread(target=keep_last, args=(process.stderr,), daemon=True),
    ]
    for thread in threads:
        thread.start()
    output = process.stdout.read(most + 1)
    if len(output) > most:
        _kill(process)
    for thread in threads:
        thread.join()
    process.stdout.close()
    process.stderr.close()
    if sys.platform == "linux":
        # Wait without releasing its id, so that the group is certainly still the same one, and
        # end what it may have left behind.
        with contextlib.suppress(ChildProcessError):
            os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)
            _kill(process)
    process.wait()
    return output, errors.decode("utf-8", "replace")


def build_extractor(
    settings: Settings, metrics: PipelineMetrics | None = None
) -> SubprocessDocumentExtractor:
    """The extractor that the settings describe, within the memory the container has."""
    plan = plan_extraction(
        concurrent=settings.extraction_max_concurrent,
        memory_mb=settings.extraction_max_memory_mb,
        reserved_mb=settings.extraction_reserved_memory_mb,
        container_bytes=container_memory_limit(),
    )
    if plan.problem is not None:
        logger.warning("File extraction is limited: %s", plan.problem)
    if not sandbox.available():
        logger.warning(
            "This system cannot isolate file extraction (needs Linux with Landlock): %s",
            "uploads are refused"
            if settings.extraction_sandbox == "required"
            else "a crafted file that exploits a parser could read the secrets of the service",
        )
    if metrics is not None:
        metrics.set_extraction_plan(plan.concurrent, plan.memory_mb * 1024 * 1024)
    return SubprocessDocumentExtractor(
        ExtractionLimits(
            max_file_bytes=settings.extraction_max_file_bytes,
            max_pages=settings.extraction_max_pages,
            max_chars=settings.max_document_chars,
            max_blocks=settings.extraction_max_blocks,
            timeout_seconds=settings.extraction_timeout_seconds,
            max_memory_bytes=plan.memory_mb * 1024 * 1024,
            ocr_enabled=settings.ocr_enabled,
            ocr_max_pages=settings.ocr_max_pages,
        ),
        max_concurrent=plan.concurrent,
        max_waiting=settings.extraction_max_waiting,
        max_per_tenant=settings.extraction_max_per_tenant,
        queue_timeout_seconds=settings.extraction_queue_timeout_seconds,
        metrics=metrics,
        sandbox_required=settings.extraction_sandbox == "required",
    )


def _import_paths() -> list[str]:
    """Where this process found the package (a source checkout is not on the default path)."""
    import ragforge

    package = ragforge.__file__
    return [os.path.dirname(os.path.dirname(os.path.abspath(package)))] if package else []


__all__ = ["SubprocessDocumentExtractor", "build_extractor"]
