from collections.abc import Iterator

import pytest

from ragforge.adapters.embeddings import fastembed


@pytest.fixture(autouse=True)
def _fresh_model_cache() -> Iterator[None]:
    """Models are cached per process; a mocked one must not reach the next test."""
    fastembed._cached_model.cache_clear()
    yield
    fastembed._cached_model.cache_clear()
