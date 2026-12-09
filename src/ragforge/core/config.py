from functools import lru_cache
from typing import Any, Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ragforge.domain.enums import SearchStrategy
from ragforge.domain.exceptions import VectorDimensionMismatchError
from ragforge.ports.embeddings import BaseEmbeddingProvider


def unwrap_secret(value: SecretStr | str | None) -> str | None:
    """Safely unwrap a SecretStr or plain string at external client boundaries.

    Returns None when the secret is unset or consists solely of whitespace.
    """
    if value is None:
        return None
    raw = value.get_secret_value() if isinstance(value, SecretStr) else value
    if not raw or not raw.strip():
        return None
    return raw


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    model_config = SettingsConfigDict(
        env_prefix="RAGFORGE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Core Application Settings
    app_name: str = "ragforge"
    env: Literal["development", "staging", "production", "test"] = "development"
    debug: bool = False
    log_level: str = "INFO"
    api_v1_prefix: str = "/api/v1"

    # Server Settings
    host: str = "0.0.0.0"
    port: int = 8000

    # Placeholders for future services (optional defaults, no hardcoded secrets)
    database_url: SecretStr | None = Field(
        default=None,
        description="PostgreSQL async connection string",
    )
    qdrant_url: str = Field(
        default="http://localhost:6333",
        description="Qdrant vector database endpoint URL",
    )
    qdrant_api_key: SecretStr | None = Field(
        default=None,
        description="Optional API key for Qdrant Cloud or protected instances",
    )
    qdrant_collection: str = Field(
        default="ragforge_chunks",
        description="Default Qdrant collection name for chunk storage",
    )
    qdrant_vector_dimension: int = Field(
        default=64,
        gt=0,
        description="Configured vector dimensionality for Qdrant collection",
    )
    embedding_provider: Literal["deterministic", "fastembed"] = Field(
        default="deterministic",
        description="Embedding provider identifier ('deterministic' or 'fastembed')",
    )
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="Embedding model name or identifier (e.g. BAAI/bge-small-en-v1.5)",
    )
    embedding_cache_dir: str | None = Field(
        default=None,
        description="Optional local cache directory for embedding models",
    )
    groq_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GROQ_API_KEY", "RAGFORGE_GROQ_API_KEY"),
        description="Groq API key for primary LLM generation",
    )
    openai_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("OPENAI_API_KEY", "RAGFORGE_OPENAI_API_KEY"),
        description="OpenAI API key for fallback LLM generation",
    )
    llm_provider: str = Field(
        default="groq",
        description="Primary LLM provider identifier (e.g. groq, openai)",
    )
    llm_model: str = Field(
        default="llama-3.3-70b-versatile",
        description="Primary LLM model identifier",
    )
    llm_fallback_provider: str | None = Field(
        default="openai",
        description="Optional fallback LLM provider identifier invoked on transient errors",
    )
    llm_fallback_model: str = Field(
        default="gpt-4o-mini",
        description="Fallback LLM model identifier",
    )
    llm_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Default sampling temperature for LLM generation",
    )
    llm_max_tokens: int = Field(
        default=1024,
        gt=0,
        description="Default maximum token count for generated completions",
    )
    llm_timeout: float = Field(
        default=30.0,
        gt=0.0,
        description="HTTP client timeout in seconds for LLM generation requests",
    )
    indexing_batch_size: int = Field(
        default=32,
        gt=0,
        description="Default batch size for chunk embedding and upserting",
    )
    index_state_file: str = Field(
        default=".ragforge/index_state.json",
        description="Path to JSON file tracking document indexing state and content hashes",
    )
    # Reranking Settings (Stage 10)
    reranking_enabled: bool = Field(
        default=False,
        description="Whether retrieval reranking is enabled before context assembly",
    )
    reranker_provider: str = Field(
        default="deterministic",
        description="Reranker provider identifier (e.g. deterministic)",
    )
    rerank_candidate_k: int = Field(
        default=20,
        gt=0,
        description="Number of candidate chunks to retrieve from vector store before reranking",
    )
    rerank_top_k: int = Field(
        default=5,
        gt=0,
        description="Final number of top reranked chunks to select for RAG context",
    )

    # Hybrid Retrieval Settings (Stage 11)
    hybrid_enabled: bool = Field(
        default=False,
        description="Enable hybrid retrieval (dense + lexical BM25 with score fusion)",
    )
    default_search_strategy: SearchStrategy = Field(
        default=SearchStrategy.DENSE,
        description=(
            "Default retrieval search strategy when omitted from requests "
            "('dense', 'sparse', or 'hybrid')"
        ),
    )
    lexical_index_file: str = Field(
        default=".ragforge/lexical_index.json",
        description="Path to JSON file persisting lexical BM25 index state and chunks",
    )
    fusion_strategy: str = Field(
        default="rrf",
        description="Fusion strategy identifier for multi-channel retrieval (currently 'rrf')",
    )
    rrf_k: int = Field(
        default=60,
        gt=0,
        description="Rank smoothing constant k for reciprocal rank fusion",
    )
    rrf_dense_weight: float = Field(
        default=1.0,
        ge=0.0,
        description="Weight multiplier for dense retrieval scores in RRF",
    )
    rrf_lexical_weight: float = Field(
        default=1.0,
        ge=0.0,
        description="Weight multiplier for lexical retrieval scores in RRF",
    )
    hybrid_candidate_k: int = Field(
        default=20,
        gt=0,
        description="Candidate pool size retrieved from hybrid channels prior to top-k selection",
    )

    @field_validator("embedding_provider", mode="before")
    @classmethod
    def normalize_embedding_provider(cls, v: Any) -> Any:
        """Normalize embedding provider string before Literal validation."""
        if isinstance(v, str):
            return v.strip().lower()
        return v

    @field_validator("default_search_strategy", mode="before")
    @classmethod
    def normalize_default_search_strategy(cls, v: Any) -> Any:
        """Normalize default_search_strategy string before Enum validation."""
        if isinstance(v, str):
            return v.strip().lower()
        return v

    @field_validator("fusion_strategy")
    @classmethod
    def validate_fusion_strategy(cls, v: str) -> str:
        """Validate that the configured fusion strategy is currently supported."""
        strategy = v.strip().lower()
        if strategy != "rrf":
            raise ValueError(
                f"Unsupported fusion strategy '{v}'. Only 'rrf' is currently supported."
            )
        return strategy

    @model_validator(mode="after")
    def validate_search_strategy_configuration(self) -> "Settings":
        """Reject hybrid/sparse default search strategy when hybrid retrieval is disabled."""
        if (
            self.default_search_strategy in (SearchStrategy.HYBRID, SearchStrategy.SPARSE)
            and not self.hybrid_enabled
        ):
            raise ValueError(
                f"default_search_strategy='{self.default_search_strategy.value}' requires "
                "hybrid_enabled=True."
            )
        return self


def resolve_vector_dimension(
    settings: Settings,
    embedding_provider: BaseEmbeddingProvider,
    provider_override: str | None = None,
) -> int:
    """Resolve and validate vector dimensionality across embedding provider and vector store."""
    effective_provider = (
        (provider_override if provider_override is not None else settings.embedding_provider)
        .strip()
        .lower()
    )
    if effective_provider not in ("deterministic", "fastembed"):
        raise ValueError(
            f"Unsupported embedding provider '{effective_provider}'. "
            "Supported providers: 'deterministic', 'fastembed'."
        )

    raw_dim = getattr(embedding_provider, "dimension", None)
    provider_dim = raw_dim if isinstance(raw_dim, int) and not isinstance(raw_dim, bool) else None
    if provider_dim is not None and provider_dim <= 0:
        raise ValueError(
            f"Embedding provider '{effective_provider}' reported invalid dimension: {provider_dim}."
        )

    if effective_provider == "fastembed":
        resolved_dim = (
            provider_dim if provider_dim is not None else settings.qdrant_vector_dimension
        )
        explicit_dim_set = "qdrant_vector_dimension" in settings.model_fields_set
        if (
            explicit_dim_set
            and provider_dim is not None
            and settings.qdrant_vector_dimension != provider_dim
        ):
            raise VectorDimensionMismatchError(
                f"Configured qdrant_vector_dimension ({settings.qdrant_vector_dimension}) "
                f"does not match FastEmbed model '{settings.embedding_model}' dimension "
                f"({provider_dim})."
            )
        return resolved_dim

    if provider_dim is not None and provider_dim != settings.qdrant_vector_dimension:
        raise VectorDimensionMismatchError(
            f"Deterministic embedding provider dimension ({provider_dim}) does not match "
            f"configured qdrant_vector_dimension ({settings.qdrant_vector_dimension})."
        )
    return provider_dim if provider_dim is not None else settings.qdrant_vector_dimension


@lru_cache
def get_settings() -> Settings:
    """Returns a cached Settings instance."""
    return Settings()
