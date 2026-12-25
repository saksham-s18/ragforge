"""Which formats can be extracted, and how a file's format is recognized."""

from ragforge.domain.enums import MimeType
from ragforge.extraction.model import (
    ExtractedDocument,
    ExtractionFailure,
    ExtractionLimits,
)

EXTENSIONS: dict[str, MimeType] = {
    ".pdf": MimeType.PDF,
    ".docx": MimeType.DOCX,
    ".html": MimeType.HTML,
    ".htm": MimeType.HTML,
    ".md": MimeType.MARKDOWN,
    ".markdown": MimeType.MARKDOWN,
    ".txt": MimeType.TXT,
    ".text": MimeType.TXT,
}


def detect_format(name: str, data: bytes) -> MimeType:
    """Format by file name, checked against the content.

    Raises:
        ExtractionFailure: ``unsupported`` for other extensions and for content that
            contradicts the extension.
    """
    dot = name.rfind(".")
    mime = EXTENSIONS.get(name[dot:].lower()) if dot >= 0 else None
    if mime is None:
        raise ExtractionFailure(
            "unsupported", f"Unsupported file type. Supported: {', '.join(sorted(EXTENSIONS))}."
        )
    head = data[:1024].lstrip()
    is_pdf, is_zip = b"%PDF-" in data[:1024], data[:4] == b"PK\x03\x04"
    expected = {MimeType.PDF: is_pdf, MimeType.DOCX: is_zip}
    binary = is_pdf or is_zip or b"\x00" in head and not head.startswith((b"\xff\xfe", b"\xfe\xff"))
    if not expected.get(mime, not binary):
        raise ExtractionFailure("unsupported", "The file's content does not match its extension.")
    return mime


def extract(data: bytes, mime: MimeType, limits: ExtractionLimits) -> ExtractedDocument:
    """Extract in this process. Untrusted files belong in :mod:`ragforge.extraction.runner`."""
    if len(data) > limits.max_file_bytes:
        raise ExtractionFailure("too_large", f"The file exceeds {limits.max_file_bytes} bytes.")
    # Imported by format: a child process pays only for the parser it needs.
    if mime == MimeType.PDF:
        from ragforge.extraction.pdf import extract_pdf

        result = extract_pdf(data, limits)
    elif mime == MimeType.DOCX:
        from ragforge.extraction.docx import extract_docx

        result = extract_docx(data, limits)
    elif mime == MimeType.HTML:
        from ragforge.extraction.html import extract_html

        result = extract_html(data, limits)
    else:
        from ragforge.extraction.markdown import extract_text

        result = extract_text(data, markdown=mime == MimeType.MARKDOWN)
        if len(result.text) > limits.max_chars:
            raise ExtractionFailure(
                "too_large", f"The document has more than {limits.max_chars} characters of text."
            )
    if not result.text.strip():
        hint = " It consists of scanned images." if result.report.pages_without_text else ""
        raise ExtractionFailure("empty", f"The document contains no text.{hint}")
    return result


__all__ = ["EXTENSIONS", "detect_format", "extract"]
