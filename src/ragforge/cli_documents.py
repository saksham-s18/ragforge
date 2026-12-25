"""``ragforge documents``: look at what a file becomes before ingesting it."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from ragforge.core.config import get_settings
from ragforge.core.logging import setup_logging
from ragforge.domain.exceptions import RAGForgeError
from ragforge.domain.models import Chunk
from ragforge.extraction.runner import build_extractor
from ragforge.services.document_preview import DocumentPreview, preview_document


def register_parsers(subparsers: Any) -> None:
    documents = subparsers.add_parser(
        "documents",
        help="Inspect how a file is extracted and chunked. Nothing is stored or sent.",
    )
    sub = documents.add_subparsers(dest="documents_command")
    for name, text in (
        ("inspect", "Pages, headings, tables, OCR and warnings of a file."),
        ("text", "The extracted text."),
        ("chunks", "The chunks that would be indexed."),
        ("tables", "The tables that were recognized."),
    ):
        command = sub.add_parser(name, help=text)
        command.add_argument("path", help="PDF, DOCX, HTML, Markdown or text file.")
        command.add_argument("--ocr", action="store_true", help="Recognize scanned pages.")
        if name != "text":
            command.add_argument("--json", action="store_true", help="Emit JSON.")
        if name == "chunks":
            command.add_argument("--page", type=int, help="Only chunks that begin on this page.")


async def _preview(args: argparse.Namespace) -> DocumentPreview:
    settings = get_settings()
    if args.ocr:
        settings = settings.model_copy(update={"ocr_enabled": True})
    setup_logging(settings)
    path = Path(args.path)
    return await preview_document(
        build_extractor(settings),
        path.name,
        path.read_bytes(),
        chunk_size=settings.structure_chunk_chars,
        chunk_overlap=settings.structure_chunk_overlap,
    )


def _location(chunk: Chunk) -> str:
    extra = chunk.metadata.extra
    page = chunk.metadata.page_number
    parts = []
    if page is not None:
        end = extra.get("page_end")
        parts.append(f"page {page}" + (f"-{end}" if end else ""))
    if extra.get("section_path"):
        parts.append(" > ".join(extra["section_path"]))
    return ", ".join(parts) or "no page or section"


def _chunk_json(chunk: Chunk) -> dict[str, Any]:
    return {
        "index": chunk.chunk_index,
        "page": chunk.metadata.page_number,
        "tokens": chunk.token_count,
        "content": chunk.content,
        **{
            k: chunk.metadata.extra[k]
            for k in ("kind", "page_end", "section_path", "table")
            if k in chunk.metadata.extra
        },
    }


def _inspect(preview: DocumentPreview, as_json: bool) -> None:
    report = preview.extracted.report
    sizes = [len(chunk.content) for chunk in preview.chunks]
    if as_json:
        summary = {
            "title": preview.title,
            "properties": preview.extracted.properties,
            "report": report.model_dump(mode="json"),
            "chunks": len(sizes),
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    print(f"Title:       {preview.title}")
    for name, value in preview.extracted.properties.items():
        print(f"{name.capitalize() + ':':<13}{value}")
    print(f"Format:      {report.format}" + (f", {report.pages} pages" if report.pages else ""))
    print(
        f"Structure:   {report.headings} headings, {report.paragraphs} paragraphs, "
        f"{report.lists} lists, {report.tables} tables, {report.characters} characters"
    )
    if sizes:
        print(f"Chunks:      {len(sizes)} of {min(sizes)} to {max(sizes)} characters")
    if report.ocr_pages:
        print(
            f"OCR:         {len(report.ocr_pages)} pages, "
            f"mean confidence {report.ocr_mean_confidence}"
        )
    for warning in report.warnings:
        print(f"Warning:     {warning}")


def run_documents_command(args: argparse.Namespace) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:  # documents hold characters a Windows console code page lacks
            reconfigure(errors="replace")
    try:
        preview = asyncio.run(_preview(args))
    except (RAGForgeError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    if args.documents_command == "inspect":
        _inspect(preview, args.json)
        return 0
    if args.documents_command == "text":
        print(preview.extracted.text)
        return 0
    chunks = list(preview.chunks)
    if args.documents_command == "tables":
        chunks = [chunk for chunk in chunks if chunk.metadata.extra.get("kind") == "table"]
    elif args.page is not None:
        chunks = [chunk for chunk in chunks if chunk.metadata.page_number == args.page]
    if args.json:
        print(json.dumps([_chunk_json(chunk) for chunk in chunks], indent=2, ensure_ascii=False))
        return 0
    for chunk in chunks:
        print(f"--- {chunk.chunk_index}: {_location(chunk)} ({chunk.token_count} tokens)")
        print(chunk.content, end="\n\n")
    if not chunks:
        print("None found.")
    return 0


__all__ = ["register_parsers", "run_documents_command"]
