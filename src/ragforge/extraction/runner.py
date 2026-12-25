"""Runs extractions in child processes with bounded time, memory and concurrency.

Parsers of complex binary formats are the likeliest place for a crafted file to exhaust memory
or hang. A separate process can be killed, and it gets neither the environment (database URL,
provider keys) nor open connections of the API.
"""

import asyncio
import json
import logging
import os
import subprocess
import sys
import time
from typing import Any

from ragforge.core.config import Settings
from ragforge.core.metrics import PipelineMetrics
from ragforge.domain.exceptions import (
    DocumentExtractionError,
    DocumentTooLargeError,
    ExtractionBusyError,
    ExtractionTimeoutError,
)
from ragforge.extraction.formats import detect_format
from ragforge.extraction.model import (
    EXTRACTION_VERSION,
    ExtractedDocument,
    ExtractionFailure,
    ExtractionLimits,
)
from ragforge.ports.extraction import BaseDocumentExtractor

logger = logging.getLogger(__name__)

# What a Python process needs to start; nothing that could hold a secret.
_ENVIRONMENT = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "LD_LIBRARY_PATH", "LANG", "LC_ALL", "TZ")


class SubprocessDocumentExtractor(BaseDocumentExtractor):
    """Parses each file in its own process.

    At most ``max_concurrent`` files are parsed at once and ``max_waiting`` wait for their
    turn; further ones are refused, so that uploads cannot pile up in memory.
    """

    def __init__(
        self,
        limits: ExtractionLimits,
        *,
        max_concurrent: int = 2,
        max_waiting: int = 8,
        metrics: PipelineMetrics | None = None,
    ) -> None:
        self.limits = limits
        self._metrics = metrics
        self._slots = asyncio.Semaphore(max_concurrent)
        self._capacity = max_concurrent + max_waiting
        self._active = 0

    def fingerprint_payload(self) -> dict[str, Any]:
        return {"version": EXTRACTION_VERSION, "ocr": self.limits.ocr_enabled}

    async def extract(self, name: str, data: bytes) -> ExtractedDocument:
        started: list[float] = []
        outcome = "error"
        try:
            result = await self._extract(name, data, started)
            outcome = "ok"
            return result
        except DocumentExtractionError as exc:
            outcome = exc.kind
            raise
        finally:
            if self._metrics is not None:
                # Without the time spent waiting for a free process.
                seconds = time.perf_counter() - started[0] if started else 0.0
                self._metrics.observe_extraction(seconds, outcome)

    async def _extract(self, name: str, data: bytes, started: list[float]) -> ExtractedDocument:
        if len(data) > self.limits.max_file_bytes:
            raise DocumentTooLargeError(
                f"The file exceeds {self.limits.max_file_bytes} bytes.", kind="too_large"
            )
        try:
            mime = detect_format(name, data)
        except ExtractionFailure as exc:
            raise DocumentExtractionError(exc.message, kind=exc.kind) from exc
        if self._active >= self._capacity:
            raise ExtractionBusyError("Too many files are being processed; retry later.")
        self._active += 1
        try:
            async with self._slots:
                started.append(time.perf_counter())
                header = {"mime": mime.value, "limits": self.limits.model_dump(mode="json")}
                output = await self._run(json.dumps(header).encode() + b"\n" + data)
        finally:
            self._active -= 1
        payload = json.loads(output)
        if "result" in payload:
            return await asyncio.to_thread(ExtractedDocument.model_validate, payload["result"])
        kind, message = str(payload["kind"]), str(payload["message"])
        error = DocumentTooLargeError if kind == "too_large" else DocumentExtractionError
        raise error(message, kind=kind)

    async def _run(self, request: bytes) -> bytes:
        process = subprocess.Popen(
            [sys.executable, "-m", "ragforge.extraction.child"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={k: os.environ[k] for k in _ENVIRONMENT if k in os.environ}
            | {"PYTHONIOENCODING": "utf-8", "PYTHONPATH": os.pathsep.join(_import_paths())},
        )
        # A thread instead of asyncio's subprocesses, which some Windows event loops lack.
        waiting = asyncio.create_task(asyncio.to_thread(process.communicate, request))
        try:
            async with asyncio.timeout(self.limits.timeout_seconds):
                output, errors = await asyncio.shield(waiting)
        except TimeoutError as exc:
            await self._kill(process, waiting)
            raise ExtractionTimeoutError(
                f"The file could not be processed within {self.limits.timeout_seconds:g} s."
            ) from exc
        except asyncio.CancelledError:
            await self._kill(process, waiting)
            raise
        if process.returncode != 0 or not output:
            # Killed by a kernel limit or crashed in native code.
            logger.warning(
                "Extraction process ended with code %s: %s",
                process.returncode,
                errors.decode("utf-8", "replace").strip().rsplit("\n", 1)[-1][:200],
            )
            raise DocumentExtractionError("The document could not be parsed.", kind="crashed")
        return output

    @staticmethod
    async def _kill(process: subprocess.Popen[bytes], waiting: asyncio.Task[Any]) -> None:
        process.kill()
        await asyncio.wait([waiting])


def build_extractor(
    settings: Settings, metrics: PipelineMetrics | None = None
) -> SubprocessDocumentExtractor:
    """The extractor that the settings describe."""
    return SubprocessDocumentExtractor(
        ExtractionLimits(
            max_file_bytes=settings.extraction_max_file_bytes,
            max_pages=settings.extraction_max_pages,
            max_chars=settings.max_document_chars,
            timeout_seconds=settings.extraction_timeout_seconds,
            max_memory_bytes=settings.extraction_max_memory_mb * 1024 * 1024,
            ocr_enabled=settings.ocr_enabled,
            ocr_max_pages=settings.ocr_max_pages,
        ),
        max_concurrent=settings.extraction_max_concurrent,
        max_waiting=settings.extraction_max_waiting,
        metrics=metrics,
    )


def _import_paths() -> list[str]:
    """Where this process found the package (a source checkout is not on the default path)."""
    import ragforge

    package = ragforge.__file__
    return [os.path.dirname(os.path.dirname(os.path.abspath(package)))] if package else []


__all__ = ["SubprocessDocumentExtractor", "build_extractor"]
