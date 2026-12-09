import json
import logging
from io import StringIO

import pytest
from pydantic import SecretStr, ValidationError

from ragforge.adapters.embeddings import DeterministicEmbeddingProvider
from ragforge.core.config import Settings, get_settings, resolve_vector_dimension, unwrap_secret
from ragforge.core.logging import JsonFormatter, setup_logging
from ragforge.domain.enums import SearchStrategy
from ragforge.domain.exceptions import VectorDimensionMismatchError


def test_settings_load_defaults() -> None:
    """Verify that default settings instantiate cleanly with standard defaults."""
    settings = Settings()
    assert settings.app_name == "ragforge"
    assert settings.env == "development"
    assert settings.debug is False
    assert settings.log_level == "INFO"
    assert settings.host == "0.0.0.0"
    assert settings.port == 8000
    assert settings.api_v1_prefix == "/api/v1"
    assert settings.embedding_provider == "deterministic"
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.llm_provider == "groq"
    assert settings.database_url is None
    assert settings.qdrant_url == "http://localhost:6333"
    assert settings.qdrant_api_key is None
    assert settings.qdrant_collection == "ragforge_chunks"
    assert settings.qdrant_vector_dimension == 64
    assert settings.reranking_enabled is False
    assert settings.reranker_provider == "deterministic"
    assert settings.rerank_candidate_k == 20
    assert settings.rerank_top_k == 5
    assert settings.hybrid_enabled is False
    assert settings.lexical_index_file == ".ragforge/lexical_index.json"
    assert settings.fusion_strategy == "rrf"
    assert settings.rrf_k == 60
    assert settings.rrf_dense_weight == 1.0
    assert settings.rrf_lexical_weight == 1.0
    assert settings.hybrid_candidate_k == 20


def test_get_settings_is_cached() -> None:
    """Verify that get_settings uses lru_cache."""
    settings_first = get_settings()
    settings_second = get_settings()
    assert settings_first is settings_second


def test_settings_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that RAGFORGE_ prefixed environment variables override defaults."""
    monkeypatch.setenv("RAGFORGE_APP_NAME", "custom_ragforge")
    monkeypatch.setenv("RAGFORGE_ENV", "test")
    monkeypatch.setenv("RAGFORGE_DEBUG", "true")
    monkeypatch.setenv("RAGFORGE_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("RAGFORGE_QDRANT_URL", "http://qdrant.internal:6333")
    monkeypatch.setenv("RAGFORGE_QDRANT_COLLECTION", "custom_collection")
    monkeypatch.setenv("RAGFORGE_QDRANT_VECTOR_DIMENSION", "128")
    monkeypatch.setenv("RAGFORGE_EMBEDDING_PROVIDER", "fastembed")
    monkeypatch.setenv("RAGFORGE_EMBEDDING_MODEL", "custom-model")
    monkeypatch.setenv("RAGFORGE_EMBEDDING_CACHE_DIR", "/tmp/models")
    monkeypatch.setenv("RAGFORGE_HYBRID_ENABLED", "true")
    monkeypatch.setenv("RAGFORGE_LEXICAL_INDEX_FILE", "/tmp/custom_lexical.json")
    monkeypatch.setenv("RAGFORGE_FUSION_STRATEGY", "rrf")
    monkeypatch.setenv("RAGFORGE_RRF_K", "45")
    monkeypatch.setenv("RAGFORGE_RRF_DENSE_WEIGHT", "1.5")
    monkeypatch.setenv("RAGFORGE_RRF_LEXICAL_WEIGHT", "0.8")
    monkeypatch.setenv("RAGFORGE_HYBRID_CANDIDATE_K", "30")

    settings = Settings()
    assert settings.app_name == "custom_ragforge"
    assert settings.env == "test"
    assert settings.debug is True
    assert settings.log_level == "DEBUG"
    assert settings.qdrant_url == "http://qdrant.internal:6333"
    assert settings.qdrant_collection == "custom_collection"
    assert settings.qdrant_vector_dimension == 128
    assert settings.embedding_provider == "fastembed"
    assert settings.embedding_model == "custom-model"
    assert settings.embedding_cache_dir == "/tmp/models"
    assert settings.hybrid_enabled is True
    assert settings.lexical_index_file == "/tmp/custom_lexical.json"
    assert settings.fusion_strategy == "rrf"
    assert settings.rrf_k == 45
    assert settings.rrf_dense_weight == 1.5
    assert settings.rrf_lexical_weight == 0.8
    assert settings.hybrid_candidate_k == 30


@pytest.mark.parametrize("invalid_k", [0, -1, -60])
def test_settings_invalid_rrf_k(invalid_k: int) -> None:
    """Verify that rrf_k must be strictly positive."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(rrf_k=invalid_k)


@pytest.mark.parametrize("invalid_weight", [-0.1, -1.0])
def test_settings_invalid_dense_weight(invalid_weight: float) -> None:
    """Verify that rrf_dense_weight must be non-negative."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(rrf_dense_weight=invalid_weight)


@pytest.mark.parametrize("invalid_weight", [-0.1, -1.0])
def test_settings_invalid_lexical_weight(invalid_weight: float) -> None:
    """Verify that rrf_lexical_weight must be non-negative."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(rrf_lexical_weight=invalid_weight)


@pytest.mark.parametrize("invalid_candidate_k", [0, -1, -20])
def test_settings_invalid_hybrid_candidate_k(invalid_candidate_k: int) -> None:
    """Verify that hybrid_candidate_k must be strictly positive."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(hybrid_candidate_k=invalid_candidate_k)


@pytest.mark.parametrize("invalid_strategy", ["weighted", "linear", "custom", ""])
def test_settings_unsupported_fusion_strategy(invalid_strategy: str) -> None:
    """Verify that unsupported fusion strategies fail validation clearly."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as exc_info:
        Settings(fusion_strategy=invalid_strategy)
    assert "unsupported fusion strategy" in str(exc_info.value).lower()


def test_settings_reranking_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that reranking configuration can be overridden via environment variables."""
    monkeypatch.setenv("RAGFORGE_RERANKING_ENABLED", "true")
    monkeypatch.setenv("RAGFORGE_RERANKER_PROVIDER", "custom_provider")
    monkeypatch.setenv("RAGFORGE_RERANK_CANDIDATE_K", "35")
    monkeypatch.setenv("RAGFORGE_RERANK_TOP_K", "8")

    settings = Settings()
    assert settings.reranking_enabled is True
    assert settings.reranker_provider == "custom_provider"
    assert settings.rerank_candidate_k == 35
    assert settings.rerank_top_k == 8


def test_settings_invalid_embedding_provider_rejected() -> None:
    """Verify unknown embedding provider names fail validation rather than falling back."""
    with pytest.raises(ValidationError):
        Settings(embedding_provider="unknown_provider", _env_file=None)  # type: ignore[arg-type]


def test_settings_default_search_strategy_and_hybrid_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify default_search_strategy defaults to dense and rejects hybrid/sparse when disabled."""
    default_settings = Settings(_env_file=None)
    assert default_settings.default_search_strategy == SearchStrategy.DENSE

    monkeypatch.setenv("RAGFORGE_HYBRID_ENABLED", "true")
    monkeypatch.setenv("RAGFORGE_DEFAULT_SEARCH_STRATEGY", "HYBRID")
    hybrid_settings = Settings(_env_file=None)
    assert hybrid_settings.default_search_strategy == SearchStrategy.HYBRID

    with pytest.raises(ValidationError, match="requires hybrid_enabled=True"):
        Settings(
            hybrid_enabled=False,
            default_search_strategy=SearchStrategy.HYBRID,
            _env_file=None,
        )

    with pytest.raises(ValidationError, match="requires hybrid_enabled=True"):
        Settings(
            hybrid_enabled=False,
            default_search_strategy=SearchStrategy.SPARSE,
            _env_file=None,
        )


def test_settings_secret_str_masking_and_unwrap() -> None:
    """Verify sensitive fields are masked as SecretStr and unwrapped cleanly."""
    settings = Settings(
        database_url="postgresql+asyncpg://user:super_secret_pw@localhost/ragforge",
        qdrant_api_key="qdrant-secret-token-123",
        groq_api_key="gsk_super_secret_groq_key",
        openai_api_key="sk-super_secret_openai_key",
        _env_file=None,
    )

    assert isinstance(settings.database_url, SecretStr)
    assert isinstance(settings.qdrant_api_key, SecretStr)
    assert isinstance(settings.groq_api_key, SecretStr)
    assert isinstance(settings.openai_api_key, SecretStr)

    rendered = f"{settings!r} {settings!s}"
    assert "super_secret_pw" not in rendered
    assert "qdrant-secret-token-123" not in rendered
    assert "gsk_super_secret_groq_key" not in rendered
    assert "sk-super_secret_openai_key" not in rendered

    assert unwrap_secret(settings.groq_api_key) == "gsk_super_secret_groq_key"
    assert unwrap_secret(settings.qdrant_api_key) == "qdrant-secret-token-123"
    assert unwrap_secret(SecretStr("")) is None
    assert unwrap_secret(SecretStr("   ")) is None
    assert unwrap_secret(None) is None
    assert unwrap_secret("plain-key") == "plain-key"


def test_resolve_vector_dimension_deterministic_and_override() -> None:
    """Verify resolve_vector_dimension enforces configured dimensions and valid overrides."""
    # Deterministic provider retains configured dimension
    settings_det = Settings(
        embedding_provider="deterministic",
        qdrant_vector_dimension=128,
        _env_file=None,
    )
    det = DeterministicEmbeddingProvider(dimension=128)
    assert resolve_vector_dimension(settings_det, det) == 128

    det_mismatch = DeterministicEmbeddingProvider(dimension=64)
    with pytest.raises(VectorDimensionMismatchError, match="does not match"):
        resolve_vector_dimension(settings_det, det_mismatch)

    # Explicit 64 + FastEmbed 384 must fail even when selected via --provider override
    settings_explicit_64 = Settings(
        embedding_provider="deterministic",
        qdrant_vector_dimension=64,
        _env_file=None,
    )
    provider_384 = DeterministicEmbeddingProvider(dimension=384)
    with pytest.raises(VectorDimensionMismatchError, match="does not match FastEmbed model"):
        resolve_vector_dimension(settings_explicit_64, provider_384, provider_override="fastembed")

    # Explicit 384 + FastEmbed 384 must pass (including via --provider override)
    settings_explicit_384 = Settings(
        embedding_provider="deterministic",
        qdrant_vector_dimension=384,
        _env_file=None,
    )
    assert (
        resolve_vector_dimension(settings_explicit_384, provider_384, provider_override="fastembed")
        == 384
    )

    # Unset dimension + FastEmbed 384 must resolve to 384 (including via --provider override)
    settings_unset = Settings(_env_file=None)
    assert (
        resolve_vector_dimension(settings_unset, provider_384, provider_override="fastembed") == 384
    )


def test_json_formatter_escapes_special_characters_and_exceptions() -> None:
    """Verify JsonFormatter produces valid JSON for quotes, newlines, braces, and exceptions."""
    formatter = JsonFormatter(service="ragforge", env="test")
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(formatter)

    test_logger = logging.getLogger("ragforge.test.json_logging")
    test_logger.handlers = [handler]
    test_logger.setLevel(logging.INFO)
    test_logger.propagate = False

    adversarial_msg = 'User asked: "What is {RAG}?"\nLine 2 with \\ backslash'
    test_logger.info(adversarial_msg)

    try:
        raise RuntimeError('Boom with "quotes"\nand {braces}')
    except RuntimeError:
        test_logger.exception("Failed handling %s", '{"key": "val"}')

    lines = [line for line in stream.getvalue().splitlines() if line.strip()]
    assert len(lines) == 2

    first = json.loads(lines[0])
    assert first["service"] == "ragforge"
    assert first["env"] == "test"
    assert first["level"] == "INFO"
    assert first["logger"] == "ragforge.test.json_logging"
    assert first["message"] == adversarial_msg
    assert "timestamp" in first

    second = json.loads(lines[1])
    assert second["level"] == "ERROR"
    assert second["message"] == 'Failed handling {"key": "val"}'
    assert 'RuntimeError: Boom with "quotes"' in second["exception"]


def test_setup_logging_configures_json_formatter() -> None:
    """Verify setup_logging attaches JsonFormatter to root logger."""
    settings = Settings(app_name="ragforge-test", env="test", log_level="INFO", _env_file=None)
    setup_logging(settings)
    root = logging.getLogger()
    assert len(root.handlers) >= 1
    assert any(isinstance(h.formatter, JsonFormatter) for h in root.handlers)


def test_json_formatter_ignores_empty_exc_info_and_reuses_exc_text() -> None:
    """Verify exc_info=True outside an exception handler does not emit NoneType: None."""
    formatter = JsonFormatter(service="ragforge", env="test")
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(formatter)

    test_logger = logging.getLogger("ragforge.test.empty_exc_info")
    test_logger.handlers = [handler]
    test_logger.setLevel(logging.INFO)
    test_logger.propagate = False

    test_logger.info("No active exception here", exc_info=True)

    # Record with pre-populated exc_text should reuse it without error
    preformatted_record = logging.LogRecord(
        name="ragforge.test.empty_exc_info",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Preformatted error",
        args=(),
        exc_info=None,
    )
    preformatted_record.exc_text = "CachedTraceback: example"
    reused_output = formatter.format(preformatted_record)

    line = stream.getvalue().strip()
    parsed = json.loads(line)
    assert parsed["message"] == "No active exception here"
    assert "exception" not in parsed
    assert "NoneType: None" not in line

    reused_parsed = json.loads(reused_output)
    assert reused_parsed["exception"] == "CachedTraceback: example"


@pytest.mark.parametrize("bad_batch_size", [0, -1, -32])
def test_settings_invalid_indexing_batch_size_rejected(bad_batch_size: int) -> None:
    """Verify indexing_batch_size rejects zero or negative values."""
    with pytest.raises(ValidationError):
        Settings(indexing_batch_size=bad_batch_size, _env_file=None)
