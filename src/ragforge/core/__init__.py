"""Core utilities, configuration, and logging."""

from ragforge.core.config import (
    Settings,
    get_settings,
    resolve_vector_dimension,
    unwrap_secret,
)
from ragforge.core.logging import JsonFormatter, setup_logging
from ragforge.core.similarity import cosine_similarity

__all__ = [
    "JsonFormatter",
    "Settings",
    "cosine_similarity",
    "get_settings",
    "resolve_vector_dimension",
    "setup_logging",
    "unwrap_secret",
]
