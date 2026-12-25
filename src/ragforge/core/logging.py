import json
import logging
import re
import sys
from typing import Any

from ragforge.core.config import Settings
from ragforge.core.context import current_context

# Defence in depth: no code path logs these on purpose, but exception texts from libraries
# can quote a connection URL or a header.
_REDACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(rfk_[0-9a-f]{16}_)[A-Za-z0-9_-]+"), r"\1[REDACTED]"),
    (re.compile(r"(\b[a-z][a-z0-9+.-]*://[^\s:/@]*:)[^\s@/]+@", re.IGNORECASE), r"\1[REDACTED]@"),
    (re.compile(r"\b(sk|gsk)[-_][A-Za-z0-9_-]{16,}"), r"\1-[REDACTED]"),
    (re.compile(r"(\bBearer\s+)[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE), r"\1[REDACTED]"),
)


def redact_secrets(text: str) -> str:
    """Mask API keys, bearer tokens and URL passwords in a log text."""
    for pattern, replacement in _REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


class JsonFormatter(logging.Formatter):
    """Structured JSON log formatter safely escaping messages and exceptions."""

    def __init__(self, service: str, env: str) -> None:
        super().__init__()
        self.service = service
        self.env = env

    def format(self, record: logging.LogRecord) -> str:
        """Serialize a LogRecord as a single-line JSON string."""
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "service": self.service,
            "env": self.env,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        context = current_context()
        if context is not None:
            payload["request_id"] = context.request_id
        if record.exc_info and record.exc_info[0] is not None:
            if not record.exc_text:
                record.exc_text = self.formatException(record.exc_info)
            payload["exception"] = redact_secrets(record.exc_text)
        elif record.exc_text:
            payload["exception"] = redact_secrets(record.exc_text)
        if record.stack_info:
            payload["stack_info"] = self.formatStack(record.stack_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(settings: Settings) -> None:
    """Configures structured standard application logging."""
    formatter = JsonFormatter(service=settings.app_name, env=settings.env)
    numeric_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # Reconfigure or attach single handler to avoid duplicate lines
    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(numeric_level)
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)
    else:
        for existing_handler in root_logger.handlers:
            existing_handler.setLevel(numeric_level)
            existing_handler.setFormatter(formatter)
