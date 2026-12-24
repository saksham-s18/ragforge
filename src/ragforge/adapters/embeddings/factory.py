"""Build embedding providers for a registered embedding space (one adapter interface)."""

from collections.abc import Callable
from dataclasses import dataclass

from ragforge.domain.exceptions import EmbeddingSpaceCompatibilityError
from ragforge.domain.models import EmbeddingSpaceSpec
from ragforge.ports.embeddings import BaseEmbeddingProvider


@dataclass(frozen=True)
class EmbeddingProviderOptions:
    """Deployment options that affect how (not what) a provider embeds."""

    cache_dir: str | None = None
    threads: int | None = None


ProviderBuilder = Callable[[EmbeddingSpaceSpec, EmbeddingProviderOptions], BaseEmbeddingProvider]


def _require_unpinned_revision(spec: EmbeddingSpaceSpec) -> None:
    """Refuse a revision this provider cannot enforce (it would be an unchecked label)."""
    if spec.model_revision:
        raise EmbeddingSpaceCompatibilityError(
            f"Embedding provider '{spec.provider}' cannot pin model revision "
            f"'{spec.model_revision}'; register the space without a revision."
        )


def _build_deterministic(
    spec: EmbeddingSpaceSpec, _options: EmbeddingProviderOptions
) -> BaseEmbeddingProvider:
    from ragforge.adapters.embeddings.deterministic import DeterministicEmbeddingProvider

    _require_unpinned_revision(spec)
    # The model label is the hashing algorithm version: a space recorded for another
    # version would silently get vectors incompatible with the ones it stored.
    expected = f"deterministic-v{DeterministicEmbeddingProvider.PROVIDER_VERSION}"
    if spec.model != expected:
        raise EmbeddingSpaceCompatibilityError(
            f"Deterministic embedding space model '{spec.model}' is not produced by this "
            f"build (which provides '{expected}')."
        )
    return DeterministicEmbeddingProvider(dimension=spec.dimension)


def _build_fastembed(
    spec: EmbeddingSpaceSpec, options: EmbeddingProviderOptions
) -> BaseEmbeddingProvider:
    from ragforge.adapters.embeddings.fastembed import FastEmbedProvider

    _require_unpinned_revision(spec)

    # No dimension override: the model's real dimension is checked against the space.
    return FastEmbedProvider(
        model_name=spec.model,
        cache_dir=options.cache_dir,
        threads=options.threads,
    )


_BUILDERS: dict[str, ProviderBuilder] = {
    "deterministic": _build_deterministic,
    "fastembed": _build_fastembed,
}


def register_embedding_provider(name: str, builder: ProviderBuilder) -> None:
    """Register an additional provider adapter under ``name`` (lowercase)."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Provider name must not be empty.")
    _BUILDERS[key] = builder


def supported_embedding_providers() -> list[str]:
    return sorted(_BUILDERS)


def build_embedding_provider(
    spec: EmbeddingSpaceSpec, options: EmbeddingProviderOptions | None = None
) -> BaseEmbeddingProvider:
    """Instantiate the provider for ``spec`` and verify it produces the space's dimension.

    Raises:
        EmbeddingSpaceCompatibilityError: unknown provider, or the provider's vectors do
            not have the dimension recorded for the space.
    """
    builder = _BUILDERS.get(spec.provider)
    if builder is None:
        raise EmbeddingSpaceCompatibilityError(
            f"Unsupported embedding provider '{spec.provider}'. "
            f"Supported: {', '.join(supported_embedding_providers())}."
        )
    provider = builder(spec, options or EmbeddingProviderOptions())
    if provider.dimension != spec.dimension:
        raise EmbeddingSpaceCompatibilityError(
            f"Embedding provider '{spec.provider}' model '{spec.model}' produces "
            f"{provider.dimension}-dimensional vectors, but the space declares {spec.dimension}."
        )
    return provider


def configured_embedding_space_spec(
    provider_name: str, model_name: str, dimension: int
) -> EmbeddingSpaceSpec:
    """Spec of the embedding space a deployment's configured provider writes into.

    The deterministic provider has no model; its label carries the algorithm version so
    a change of the hashing scheme yields a different fingerprint.
    """
    provider = provider_name.strip().lower()
    if provider == "deterministic":
        from ragforge.adapters.embeddings.deterministic import DeterministicEmbeddingProvider

        model_name = f"deterministic-v{DeterministicEmbeddingProvider.PROVIDER_VERSION}"
    return EmbeddingSpaceSpec(provider=provider, model=model_name, dimension=dimension)
