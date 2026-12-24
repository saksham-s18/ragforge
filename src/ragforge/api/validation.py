"""Validation shared by request models: text PostgreSQL and UTF-8 can hold, safe labels."""

import json
import re
from typing import Any

# PostgreSQL text cannot contain NUL and lone surrogates cannot be encoded as UTF-8. Both
# are valid in JSON, so without this check they surface as an internal error at INSERT.
_UNSTORABLE = re.compile("[\x00\ud800-\udfff]")
_CONTROL = re.compile("[\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]")
# Source paths are returned as citations, which clients commonly render as links.
_ACTIVE_SCHEME = re.compile(r"\s*(javascript|data|vbscript)\s*:", re.IGNORECASE)


def storable_text(value: str) -> str:
    if _UNSTORABLE.search(value):
        raise ValueError("must not contain NUL characters or unpaired surrogates")
    return value


def single_line_text(value: str) -> str:
    if _CONTROL.search(value):
        raise ValueError("must not contain control characters")
    if not value.strip():
        raise ValueError("must not be blank")
    return value


def source_path_text(value: str) -> str:
    single_line_text(value)
    if _ACTIVE_SCHEME.match(value):
        raise ValueError("must not use a script or data URL scheme")
    return value


def json_object_within(value: dict[str, Any], max_bytes: int) -> bool:
    """Whether ``value`` is plain finite JSON that serializes to at most ``max_bytes``."""
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
        size = len(encoded.encode("utf-8"))
    except (ValueError, TypeError, RecursionError):  # includes UnicodeEncodeError
        return False
    return size <= max_bytes and "\\u0000" not in encoded


__all__ = ["json_object_within", "single_line_text", "source_path_text", "storable_text"]
