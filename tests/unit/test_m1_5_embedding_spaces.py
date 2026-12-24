"""M1.5 versioned embedding spaces: offline unit tests.

Live PostgreSQL/Qdrant lifecycle behaviour (start, concurrent ingestion, crashes, retry,
activation, rollback, retirement, tenant isolation, Alembic) is covered by
``tests/integration/test_m1_5_embedding_migration_integration.py``. Here:

* fingerprint stability/sensitivity and spec/record validation;
* provider factory compatibility checks;
* registry geometry enforcement against a real (local ``:memory:``) Qdrant engine;
* Qdrant adapter verification / generation-scoped deletion;
* retrieval routing through the serving generation's space (and cutover retry);
* worker routing for bound / unbound generations;
* CLI confirmation guards and parsing;
* migration-file invariants (additive, frozen literals equal ORM values).
"""

import argparse
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError
from qdrant_client import AsyncQdrantClient

from ragforge.adapters.embedding_space_registry import QdrantEmbeddingSpaceRegistry
from ragforge.adapters.embeddings import DeterministicEmbeddingProvider
from ragforge.adapters.embeddings.factory import (
    build_embedding_provider,
    configured_embedding_space_spec,
    register_embedding_provider,
)
from ragforge.adapters.postgres.models import (
    EMBEDDING_DISTANCE_VALUES,
    EMBEDDING_MIGRATION_STATUS_VALUES,
    EMBEDDING_SPACE_STATUS_VALUES,
    OPEN_EMBEDDING_MIGRATION_STATUSES,
)
from ragforge.adapters.vector_stores.qdrant import QdrantVectorStore
from ragforge.cli import build_parser
from ragforge.cli_embeddings import (
    CONFIRMED_COMMANDS,
    _spec_from_args,
    execute_embeddings_command,
    require_confirmation,
)
from ragforge.core.config import Settings
from ragforge.domain.enums import (
    EmbeddingDistance,
    EmbeddingMigrationStatus,
    EmbeddingSpaceStatus,
    SearchStrategy,
)
from ragforge.domain.exceptions import (
    ConfigurationError,
    EmbeddingSpaceCompatibilityError,
    EmbeddingSpaceStateError,
)
from ragforge.domain.models import (
    ChunkMetadata,
    CollectionRecord,
    EmbeddingMigrationRecord,
    EmbeddingSpaceRecord,
    EmbeddingSpaceSpec,
    EventEnvelope,
    RetrievedChunk,
    StoredChunkRecord,
    TenantContext,
    TenantScope,
    compute_embedding_space_fingerprint,
)
from ragforge.ports.embedding_spaces import BaseEmbeddingSpaceRegistry, EmbeddingSpaceRuntime
from ragforge.ports.embeddings import BaseEmbeddingProvider
from ragforge.ports.retrieval_authority import BaseTenantChunkAuthority
from ragforge.services.distributed_ingestion import migration_shadow_generation
from ragforge.services.indexing_worker import DistributedIndexingWorker, NonRetryableEventError
from ragforge.services.retrieval import RetrievalService

MIGRATION_FILE = (
    Path(__file__).resolve().parents[2]
    / "src/ragforge/adapters/postgres/migrations/versions/20261220_0004_m1_5_embedding_spaces.py"
)


def _space(
    *,
    dimension: int = 8,
    distance: EmbeddingDistance = EmbeddingDistance.COSINE,
    collection: str | None = None,
    status: EmbeddingSpaceStatus = EmbeddingSpaceStatus.ACTIVE,
    model: str = "deterministic-v1",
) -> EmbeddingSpaceRecord:
    spec = EmbeddingSpaceSpec(
        provider="deterministic", model=model, dimension=dimension, distance=distance
    )
    return EmbeddingSpaceRecord(
        id=uuid4(),
        name=f"space-{uuid4().hex[:8]}",
        spec=spec,
        fingerprint=spec.fingerprint,
        qdrant_collection=collection or f"es_{uuid4().hex[:12]}",
        status=status,
        retired_at=datetime.now(UTC) if status == EmbeddingSpaceStatus.RETIRED else None,
    )


def _stored(tenant: UUID, collection: UUID, content: str, *, cg: int = 1) -> StoredChunkRecord:
    return StoredChunkRecord(
        id=uuid4(),
        tenant_id=tenant,
        collection_id=collection,
        document_id=uuid4(),
        version_id=uuid4(),
        collection_generation=cg,
        generation=1,
        chunk_index=0,
        content=content,
        content_hash=content,
        metadata=ChunkMetadata(),
    )


# --------------------------------------------------------------------------------------
# Fingerprints, specs, records
# --------------------------------------------------------------------------------------


def test_fingerprint_is_stable_and_versioned() -> None:
    spec = EmbeddingSpaceSpec(provider="fastembed", model="BAAI/bge-small-en-v1.5", dimension=384)
    # Golden value: changing the canonical encoding silently would orphan stored spaces.
    assert spec.fingerprint == ("18712b0b9222a05dbba0ca7e0c437c660b97dc89f7edc3b5f2e149a3600bf073")
    assert re.fullmatch(r"[0-9a-f]{64}", spec.fingerprint)


@pytest.mark.parametrize(
    "change",
    [
        {"provider": "deterministic"},
        {"model": "BAAI/bge-base-en-v1.5"},
        {"model_revision": "r2"},
        {"dimension": 385},
        {"distance": EmbeddingDistance.DOT},
    ],
)
def test_every_identity_field_changes_the_fingerprint(change: dict[str, Any]) -> None:
    base = {"provider": "fastembed", "model": "BAAI/bge-small-en-v1.5", "dimension": 384}
    assert (
        EmbeddingSpaceSpec(**base).fingerprint
        != EmbeddingSpaceSpec(**{**base, **change}).fingerprint
    )


def test_spec_normalizes_and_validates() -> None:
    spec = EmbeddingSpaceSpec(provider="  FastEmbed ", model="  m  ", dimension=4)
    assert (spec.provider, spec.model) == ("fastembed", "m")
    for bad in (
        {"provider": "bad provider", "model": "m", "dimension": 4},
        {"provider": "p", "model": "   ", "dimension": 4},
        {"provider": "p", "model": "m", "dimension": 0},
        {"provider": "p", "model": "m", "dimension": 65537},
        {"provider": "p", "model": "m", "dimension": 4, "model_revision": "x" * 129},
    ):
        with pytest.raises(ValidationError):
            EmbeddingSpaceSpec(**bad)


def test_record_detects_tampered_fingerprint_and_bad_index_names() -> None:
    space = _space()
    assert space.fingerprint_matches_spec
    other = compute_embedding_space_fingerprint(
        provider="deterministic", model="x", model_revision="", dimension=8, distance="cosine"
    )
    assert not space.model_copy(update={"fingerprint": other}).fingerprint_matches_spec
    with pytest.raises(ValidationError):
        _space(collection="bad/name")
    with pytest.raises(ValidationError):
        EmbeddingSpaceRecord(**{**space.model_dump(), "fingerprint": "NOT-HEX"})


def test_tenant_scope_rejects_space_dimension_mismatch() -> None:
    space = _space(dimension=8)
    TenantScope(
        tenant_id=uuid4(),
        collection_id=uuid4(),
        collection_generation=1,
        vector_dimension=8,
        embedding_space=space,
    )
    with pytest.raises(ValidationError):
        TenantScope(
            tenant_id=uuid4(),
            collection_id=uuid4(),
            collection_generation=1,
            vector_dimension=16,
            embedding_space=space,
        )


def _migration(status: EmbeddingMigrationStatus) -> EmbeddingMigrationRecord:
    now = datetime.now(UTC)
    return EmbeddingMigrationRecord(
        id=uuid4(),
        tenant_id=uuid4(),
        collection_id=uuid4(),
        source_space_id=uuid4(),
        target_space_id=uuid4(),
        source_generation=1,
        target_generation=3,
        status=status,
        requested_by="t",
        created_at=now,
        updated_at=now,
    )


@pytest.mark.parametrize(
    ("status", "serving", "standby", "is_open"),
    [
        (EmbeddingMigrationStatus.RUNNING, 1, 3, True),
        (EmbeddingMigrationStatus.ACTIVATED, 3, 1, True),
        (EmbeddingMigrationStatus.ROLLED_BACK, 1, 3, True),
        (EmbeddingMigrationStatus.COMPLETED, 3, 1, False),
        (EmbeddingMigrationStatus.ABORTED, 1, 3, False),
    ],
)
def test_migration_generations_by_state(
    status: EmbeddingMigrationStatus, serving: int, standby: int, is_open: bool
) -> None:
    m = _migration(status)
    assert (m.serving_generation, m.standby_generation, m.is_open) == (serving, standby, is_open)


def test_shadow_generation_covers_build_and_retain_phases() -> None:
    def col(status: str, active: int, marker: dict[str, Any] | None) -> CollectionRecord:
        return CollectionRecord(
            id=uuid4(),
            tenant_id=uuid4(),
            name="c",
            qdrant_collection="q",
            embedding_provider="deterministic",
            embedding_model="m",
            vector_dimension=8,
            active_generation=active,
            status=status,
            metadata={"migration": marker} if marker is not None else {},
        )

    assert migration_shadow_generation(col("active", 1, None)) is None
    assert migration_shadow_generation(col("migrating", 1, {"target_generation": 2})) == 2
    # Retain phase: the previous generation stays dual-written for rollback.
    assert migration_shadow_generation(col("migrating", 2, {"target_generation": 1})) == 1
    assert migration_shadow_generation(col("migrating", 2, {"target_generation": 2})) is None
    assert migration_shadow_generation(col("migrating", 2, {"target_generation": True})) is None
    assert migration_shadow_generation(col("active", 1, {"target_generation": 2})) is None


# --------------------------------------------------------------------------------------
# Provider factory
# --------------------------------------------------------------------------------------


def test_factory_builds_and_checks_dimension() -> None:
    provider = build_embedding_provider(
        EmbeddingSpaceSpec(provider="deterministic", model="deterministic-v1", dimension=12)
    )
    assert isinstance(provider, DeterministicEmbeddingProvider)
    assert provider.dimension == 12
    with pytest.raises(EmbeddingSpaceCompatibilityError, match="Unsupported"):
        build_embedding_provider(EmbeddingSpaceSpec(provider="nope", model="m", dimension=4))

    register_embedding_provider(
        "liar-test",
        lambda spec, _opts: DeterministicEmbeddingProvider(dimension=spec.dimension + 1),
    )
    with pytest.raises(EmbeddingSpaceCompatibilityError, match="produces"):
        build_embedding_provider(EmbeddingSpaceSpec(provider="liar-test", model="m", dimension=4))


def test_factory_refuses_specs_a_provider_cannot_honour() -> None:
    """Regression: model label / revision used to be ignored by the built-in builders."""
    current = f"deterministic-v{DeterministicEmbeddingProvider.PROVIDER_VERSION}"
    # Another deterministic algorithm version would silently yield incompatible vectors.
    with pytest.raises(EmbeddingSpaceCompatibilityError, match="not produced"):
        build_embedding_provider(
            EmbeddingSpaceSpec(provider="deterministic", model="deterministic-v999", dimension=8)
        )
    # Neither built-in provider can pin a revision: the label would be unenforced.
    with pytest.raises(EmbeddingSpaceCompatibilityError, match="revision"):
        build_embedding_provider(
            EmbeddingSpaceSpec(
                provider="deterministic", model=current, model_revision="r2", dimension=8
            )
        )
    with pytest.raises(EmbeddingSpaceCompatibilityError, match="revision"):
        build_embedding_provider(
            EmbeddingSpaceSpec(
                provider="fastembed",
                model="BAAI/bge-small-en-v1.5",
                model_revision="abc123",
                dimension=384,
            )
        )
    assert (
        build_embedding_provider(
            EmbeddingSpaceSpec(provider="deterministic", model=current, dimension=8)
        ).dimension
        == 8
    )


async def test_registry_refuses_unhonourable_space_before_creating_its_index() -> None:
    client = AsyncQdrantClient(location=":memory:")
    registry = QdrantEmbeddingSpaceRegistry(client)
    stale = _space(model="deterministic-v999")
    with pytest.raises(EmbeddingSpaceCompatibilityError):
        await registry.runtime(stale)
    assert not await client.collection_exists(stale.qdrant_collection)
    await client.close()


async def test_provisioning_never_binds_new_collections_to_a_retired_space() -> None:
    """Regression: provisioning reused the configured space without checking its status."""
    from ragforge.services.distributed_ingestion import (
        EmbeddingSpaceProvisioning,
        ensure_provisioning_space,
    )

    retired = _space(dimension=8, status=EmbeddingSpaceStatus.RETIRED)
    locks: list[str | None] = []

    class _Repo:
        async def get_by_name(self, name: str) -> EmbeddingSpaceRecord:
            return retired

        async def get(self, space_id: UUID, *, lock: str | None = None) -> EmbeddingSpaceRecord:
            locks.append(lock)
            return retired

    class _Uow:
        embedding_spaces = _Repo()

    provisioning = EmbeddingSpaceProvisioning(
        spec=retired.spec, qdrant_collection=retired.qdrant_collection, name=retired.name
    )
    with pytest.raises(EmbeddingSpaceStateError, match="retired"):
        await ensure_provisioning_space(_Uow(), provisioning)  # type: ignore[arg-type]
    assert locks == ["share"]  # serialized with retire_space's FOR UPDATE


async def test_retire_space_locks_the_row_before_recounting_references() -> None:
    """Regression: references were re-counted without a lock (a start could slip in)."""
    from ragforge.services.embedding_migration import EmbeddingMigrationService

    space = _space(dimension=8)
    calls: list[str] = []

    class _Repo:
        async def get(self, space_id: UUID, *, lock: str | None = None) -> EmbeddingSpaceRecord:
            calls.append(f"get:{lock}")
            return space

        async def get_by_name(self, name: str) -> EmbeddingSpaceRecord | None:
            return None

        async def count_live_references(self, space_id: UUID) -> dict[str, int]:
            calls.append("count")
            return {"serving_collections": 0, "open_migrations": 0, "pending_cleanups": 0}

        async def mark_retired(self, space_id: UUID, retired_at: datetime) -> bool:
            calls.append("mark_retired")
            return True

    class _Uow:
        embedding_spaces = _Repo()

        async def __aenter__(self) -> "_Uow":
            calls.append("begin")
            return self

        async def __aexit__(self, *exc: object) -> None:
            return None

        async def commit(self) -> None:
            calls.append("commit")

    class _Registry(_StaticRegistry):
        async def drop_index(self, space: EmbeddingSpaceRecord) -> bool:
            calls.append("drop_index")
            return True

    client = AsyncQdrantClient(location=":memory:")
    store = QdrantVectorStore(client=client, collection_name="empty", dimension=8)
    registry = _Registry(
        {space.id: EmbeddingSpaceRuntime(space, DeterministicEmbeddingProvider(8), store)}
    )
    svc = EmbeddingMigrationService(lambda: _Uow(), registry)  # type: ignore[arg-type,return-value]
    await svc.retire_space(str(space.id))
    flip = calls.index("mark_retired")
    tx_start = max(i for i, c in enumerate(calls[:flip]) if c == "begin")
    assert calls[tx_start + 1 : flip] == ["get:update", "count"]
    assert calls.index("drop_index") > calls.index("commit", flip)
    await client.close()


def test_start_takes_a_share_lock_on_the_target_space() -> None:
    import inspect

    from ragforge.services.embedding_migration import EmbeddingMigrationService

    source = inspect.getsource(EmbeddingMigrationService.start)
    assert 'get(target.id, lock="share")' in source
    adopt = inspect.getsource(EmbeddingMigrationService.adopt_collection)
    assert 'lock="share"' in adopt


def test_configured_spec_labels_deterministic_algorithm_version() -> None:
    spec = configured_embedding_space_spec("Deterministic", "BAAI/bge-small-en-v1.5", 64)
    assert spec.provider == "deterministic"
    assert spec.model == f"deterministic-v{DeterministicEmbeddingProvider.PROVIDER_VERSION}"
    fast = configured_embedding_space_spec("fastembed", "BAAI/bge-small-en-v1.5", 384)
    assert fast.model == "BAAI/bge-small-en-v1.5"


# --------------------------------------------------------------------------------------
# Registry geometry enforcement (real local Qdrant engine)
# --------------------------------------------------------------------------------------


async def test_registry_creates_one_index_per_space_with_its_geometry() -> None:
    client = AsyncQdrantClient(location=":memory:")
    calls: list[str] = []

    def factory(spec: EmbeddingSpaceSpec) -> BaseEmbeddingProvider:
        calls.append(spec.fingerprint)
        return DeterministicEmbeddingProvider(dimension=spec.dimension)

    registry = QdrantEmbeddingSpaceRegistry(client, provider_factory=factory)
    small = _space(dimension=8)
    dot = _space(dimension=24, distance=EmbeddingDistance.DOT)
    rt_small = await registry.runtime(small)
    rt_dot = await registry.runtime(dot)
    assert rt_small.store is not rt_dot.store
    info_small = await client.get_collection(small.qdrant_collection)
    info_dot = await client.get_collection(dot.qdrant_collection)
    assert info_small.config.params.vectors.size == 8  # type: ignore[union-attr]
    assert info_dot.config.params.vectors.size == 24  # type: ignore[union-attr]
    assert info_dot.config.params.vectors.distance.value == "Dot"  # type: ignore[union-attr]

    # Cached: same runtime, provider built once per fingerprint.
    assert await registry.runtime(small) is rt_small
    twin = small.model_copy(update={"id": uuid4(), "qdrant_collection": "twin_idx"})
    await registry.runtime(twin)
    assert calls.count(small.fingerprint) == 1
    await client.close()


async def test_registry_refuses_incompatible_or_unusable_spaces() -> None:
    client = AsyncQdrantClient(location=":memory:")
    registry = QdrantEmbeddingSpaceRegistry(client)
    space = _space(dimension=8)
    await registry.runtime(space)

    # Same index name, other dimension / other distance: never mixed.
    with pytest.raises(EmbeddingSpaceCompatibilityError, match="dimension"):
        await registry.runtime(_space(dimension=16, collection=space.qdrant_collection))
    with pytest.raises(EmbeddingSpaceCompatibilityError, match="distance"):
        await registry.runtime(
            _space(
                dimension=8, distance=EmbeddingDistance.EUCLID, collection=space.qdrant_collection
            )
        )
    with pytest.raises(EmbeddingSpaceStateError):
        await registry.runtime(_space(status=EmbeddingSpaceStatus.RETIRED))
    forged = space.model_copy(
        update={"spec": space.spec.model_copy(update={"dimension": 9}), "id": uuid4()}
    )
    with pytest.raises(EmbeddingSpaceCompatibilityError, match="fingerprint"):
        await registry.runtime(forged)

    # Provider whose real output differs from the declared dimension.
    liar = QdrantEmbeddingSpaceRegistry(
        client, provider_factory=lambda s: DeterministicEmbeddingProvider(dimension=3)
    )
    with pytest.raises(EmbeddingSpaceCompatibilityError, match="produces"):
        await liar.runtime(_space(dimension=8))

    assert await registry.drop_index(space) is True
    assert not await client.collection_exists(space.qdrant_collection)
    assert await registry.drop_index(space) is False
    await client.close()


# --------------------------------------------------------------------------------------
# Qdrant adapter: verification and generation-scoped deletion
# --------------------------------------------------------------------------------------


async def test_vector_provenance_rejects_vectors_of_another_model() -> None:
    """Regression: adoption verified point *presence* only, not which model wrote them."""
    from ragforge.services.embedding_migration import check_vector_provenance

    class _OtherModel(DeterministicEmbeddingProvider):
        async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
            return await super().embed_texts([f"other-model::{t}" for t in texts])

    client = AsyncQdrantClient(location=":memory:")
    store = QdrantVectorStore(client=client, collection_name="prov", dimension=8)
    tenant, col = uuid4(), uuid4()
    records = [_stored(tenant, col, f"chunk {i}") for i in range(3)]
    writer = DeterministicEmbeddingProvider(dimension=8)
    ids = await store.upsert_version_points(
        records, await writer.embed_texts([r.content for r in records])
    )
    samples = [(pid, r.content) for pid, r in zip(ids, records, strict=True)]
    stored = await store.point_vectors(ids)
    assert set(stored) == set(ids) and all(len(v) == 8 for v in stored.values())

    await check_vector_provenance(store, writer, samples)  # same model: accepted
    with pytest.raises(EmbeddingSpaceCompatibilityError, match="not produced"):
        await check_vector_provenance(store, _OtherModel(dimension=8), samples)
    with pytest.raises(EmbeddingSpaceCompatibilityError):
        await check_vector_provenance(store, writer, [(uuid4(), "absent point")])
    await check_vector_provenance(store, writer, [])  # empty collection: nothing to prove
    await client.close()


async def test_missing_points_and_generation_delete_are_exactly_scoped() -> None:
    client = AsyncQdrantClient(location=":memory:")
    store = QdrantVectorStore(client=client, collection_name="gen_scope", dimension=8)
    ta, tb, col = uuid4(), uuid4(), uuid4()
    a1 = [_stored(ta, col, f"a1-{i}", cg=1) for i in range(3)]
    a2 = [_stored(ta, col, f"a2-{i}", cg=2) for i in range(2)]
    b1 = [_stored(tb, col, f"b1-{i}", cg=1) for i in range(2)]
    embedder = DeterministicEmbeddingProvider(dimension=8)
    ids: dict[str, list[UUID]] = {}
    for key, recs in (("a1", a1), ("a2", a2), ("b1", b1)):
        ids[key] = await store.upsert_version_points(
            recs, await embedder.embed_texts([r.content for r in recs])
        )
    ghost = uuid4()
    assert await store.missing_point_ids([*ids["a1"], ghost], batch_size=2) == [ghost]
    assert await store.count_points(tenant_id=ta, collection_id=col, collection_generation=1) == 3

    await store.delete_generation_points(tenant_id=ta, collection_id=col, collection_generation=1)
    assert sorted(await store.missing_point_ids(ids["a1"]), key=str) == sorted(ids["a1"], key=str)
    assert await store.missing_point_ids(ids["a2"]) == []  # other generation untouched
    assert await store.missing_point_ids(ids["b1"]) == []  # other tenant untouched
    assert await store.count_points() == 4
    await client.close()


# --------------------------------------------------------------------------------------
# Retrieval routing
# --------------------------------------------------------------------------------------


class _ExplodingProvider(BaseEmbeddingProvider):
    """The deployment default provider: must never be used for a space-bound scope."""

    @property
    def dimension(self) -> int:
        return 64

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        raise AssertionError("default provider used for a space-bound collection")

    async def embed_query(self, query: str) -> list[float]:
        raise AssertionError("default provider used for a space-bound collection")


class _ScopeAuthority(BaseTenantChunkAuthority):
    """Serves a sequence of scopes; authorizes only candidates of the current epoch."""

    def __init__(self, scopes: list[TenantScope]) -> None:
        self.scopes = scopes
        self.resolutions = 0

    @property
    def current(self) -> TenantScope:
        return self.scopes[min(self.resolutions, len(self.scopes)) - 1]

    async def resolve_scope(self, context: TenantContext) -> TenantScope:
        self.resolutions += 1
        return self.current

    async def authorize_candidates(
        self, scope: TenantScope, candidates: Sequence[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        if scope.collection_generation != self.scopes[-1].collection_generation:
            return []  # the epoch switched underneath the request
        return list(candidates)

    async def lexical_search(
        self, scope: TenantScope, query: str, top_k: int
    ) -> list[RetrievedChunk]:
        return []


class _StaticRegistry(BaseEmbeddingSpaceRegistry):
    def __init__(self, runtimes: dict[UUID, EmbeddingSpaceRuntime]) -> None:
        self.runtimes = runtimes

    async def runtime(self, space: EmbeddingSpaceRecord) -> EmbeddingSpaceRuntime:
        return self.runtimes[space.id]

    async def drop_index(self, space: EmbeddingSpaceRecord) -> bool:
        return False

    async def close(self) -> None:
        return None


async def _seeded_space_store(
    client: AsyncQdrantClient, space: EmbeddingSpaceRecord, tenant: UUID, col: UUID, cg: int
) -> QdrantVectorStore:
    store = QdrantVectorStore(
        client=client,
        collection_name=space.qdrant_collection,
        dimension=space.dimension,
        distance=space.spec.distance,
    )
    provider = DeterministicEmbeddingProvider(dimension=space.dimension)
    records = [_stored(tenant, col, f"space {space.dimension} doc {i}", cg=cg) for i in range(3)]
    await store.upsert_version_points(
        records, await provider.embed_texts([r.content for r in records])
    )
    return store


def _scope(tenant: UUID, col: UUID, cg: int, space: EmbeddingSpaceRecord | None) -> TenantScope:
    return TenantScope(
        tenant_id=tenant,
        collection_id=col,
        collection_generation=cg,
        vector_dimension=space.dimension if space else 64,
        embedding_space=space,
    )


async def test_queries_are_embedded_and_searched_in_the_serving_space() -> None:
    client = AsyncQdrantClient(location=":memory:")
    tenant, col = uuid4(), uuid4()
    space = _space(dimension=24)
    store = await _seeded_space_store(client, space, tenant, col, cg=2)
    registry = _StaticRegistry(
        {space.id: EmbeddingSpaceRuntime(space, DeterministicEmbeddingProvider(24), store)}
    )
    default_store = QdrantVectorStore(client=client, collection_name="legacy_idx", dimension=64)
    service = RetrievalService(
        embedding_provider=_ExplodingProvider(),
        vector_store=default_store,
        chunk_authority=_ScopeAuthority([_scope(tenant, col, 2, space)]),
        space_registry=registry,
    )
    ctx = TenantContext(tenant_id=tenant, collection_id=col)
    results = await service.retrieve("space 24 doc", top_k=3, tenant=ctx)
    assert len(results) == 3
    assert all("space 24" in r.chunk.content for r in results)

    # Without a registry a space-bound collection fails closed (never the default index).
    no_registry = RetrievalService(
        embedding_provider=_ExplodingProvider(),
        vector_store=default_store,
        chunk_authority=_ScopeAuthority([_scope(tenant, col, 2, space)]),
    )
    for strategy in (SearchStrategy.DENSE, SearchStrategy.SPARSE):
        with pytest.raises(ConfigurationError, match="registry"):
            await no_registry.retrieve("q", tenant=ctx, search_strategy=strategy)
    await client.close()


async def test_query_vector_of_wrong_geometry_never_reaches_the_index() -> None:
    class _Liar(DeterministicEmbeddingProvider):
        @property
        def dimension(self) -> int:
            return 24  # claims the space dimension ...

        async def embed_query(self, query: str) -> list[float]:
            return [0.1] * 8  # ... but returns another geometry

    client = AsyncQdrantClient(location=":memory:")
    tenant, col = uuid4(), uuid4()
    space = _space(dimension=24)
    store = await _seeded_space_store(client, space, tenant, col, cg=1)
    service = RetrievalService(
        embedding_provider=_ExplodingProvider(),
        vector_store=store,
        chunk_authority=_ScopeAuthority([_scope(tenant, col, 1, space)]),
        space_registry=_StaticRegistry({space.id: EmbeddingSpaceRuntime(space, _Liar(8), store)}),
    )
    with pytest.raises(ConfigurationError, match="dimension"):
        await service.retrieve("q", tenant=TenantContext(tenant_id=tenant, collection_id=col))
    await client.close()


async def test_activation_cutover_mid_request_is_retried_on_the_new_epoch() -> None:
    client = AsyncQdrantClient(location=":memory:")
    tenant, col = uuid4(), uuid4()
    old, new = _space(dimension=8), _space(dimension=24)
    old_store = await _seeded_space_store(client, old, tenant, col, cg=1)
    new_store = await _seeded_space_store(client, new, tenant, col, cg=2)
    authority = _ScopeAuthority([_scope(tenant, col, 1, old), _scope(tenant, col, 2, new)])
    service = RetrievalService(
        embedding_provider=_ExplodingProvider(),
        vector_store=old_store,
        chunk_authority=authority,
        space_registry=_StaticRegistry(
            {
                old.id: EmbeddingSpaceRuntime(old, DeterministicEmbeddingProvider(8), old_store),
                new.id: EmbeddingSpaceRuntime(new, DeterministicEmbeddingProvider(24), new_store),
            }
        ),
    )
    results = await service.retrieve(
        "doc", top_k=3, tenant=TenantContext(tenant_id=tenant, collection_id=col)
    )
    # resolve (old epoch) -> validate (switched) -> re-run -> validate (stable)
    assert authority.resolutions == 3
    assert results and all("space 24" in r.chunk.content for r in results)
    await client.close()


class _SwitchingAuthority(BaseTenantChunkAuthority):
    """Authorizes everything of the epoch it was asked about, then the epoch moves.

    ``switch_after`` lists, per resolution call (1-based), the scope returned; the serving
    epoch flips *after* candidates were authorized, which is the race the old
    empty-result-only retry could not see (results were non-empty, but obsolete).
    """

    def __init__(self, scopes: list[TenantScope], lexical: dict[int, list[RetrievedChunk]]) -> None:
        self.scopes = scopes
        self.lexical = lexical
        self.resolutions = 0
        self.authorized_epochs: list[int] = []

    async def resolve_scope(self, context: TenantContext) -> TenantScope:
        scope = self.scopes[min(self.resolutions, len(self.scopes) - 1)]
        self.resolutions += 1
        return scope

    async def authorize_candidates(
        self, scope: TenantScope, candidates: Sequence[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        self.authorized_epochs.append(scope.collection_generation)
        return list(candidates)

    async def lexical_search(
        self, scope: TenantScope, query: str, top_k: int
    ) -> list[RetrievedChunk]:
        return list(self.lexical.get(scope.collection_generation, []))


async def _two_epoch_service(
    scopes_by_call: list[int], *, lexical: bool = False
) -> tuple[RetrievalService, _SwitchingAuthority, UUID, UUID]:
    from ragforge.adapters.fusion import ReciprocalRankFusion

    client = AsyncQdrantClient(location=":memory:")
    tenant, col = uuid4(), uuid4()
    old, new = _space(dimension=8), _space(dimension=24)
    old_store = await _seeded_space_store(client, old, tenant, col, cg=1)
    new_store = await _seeded_space_store(client, new, tenant, col, cg=2)
    scope_of = {1: _scope(tenant, col, 1, old), 2: _scope(tenant, col, 2, new)}
    lex: dict[int, list[RetrievedChunk]] = {}
    if lexical:
        # The lexical half only finds old-epoch chunks while epoch 1 serves.
        lex[1] = [(await old_store.search(query_vector=[0.1] * 8, top_k=1, scope=scope_of[1]))[0]]
    authority = _SwitchingAuthority([scope_of[g] for g in scopes_by_call], lex)
    service = RetrievalService(
        embedding_provider=_ExplodingProvider(),
        vector_store=old_store,
        fusion=ReciprocalRankFusion(),
        chunk_authority=authority,
        space_registry=_StaticRegistry(
            {
                old.id: EmbeddingSpaceRuntime(old, DeterministicEmbeddingProvider(8), old_store),
                new.id: EmbeddingSpaceRuntime(new, DeterministicEmbeddingProvider(24), new_store),
            }
        ),
    )
    return service, authority, tenant, col


@pytest.mark.parametrize("strategy", [SearchStrategy.DENSE, SearchStrategy.HYBRID])
async def test_non_empty_results_of_an_obsolete_epoch_are_never_returned(
    strategy: SearchStrategy,
) -> None:
    """Regression: activation commits after candidates were authorized on the old epoch.

    The old implementation returned these non-empty old-generation results; now they are
    discarded and the query re-runs on the serving epoch.
    """
    service, authority, tenant, col = await _two_epoch_service([1, 2, 2], lexical=True)
    results = await service.retrieve(
        "doc",
        top_k=3,
        search_strategy=strategy,
        tenant=TenantContext(tenant_id=tenant, collection_id=col),
    )
    assert results
    assert all("space 24" in r.chunk.content for r in results), "obsolete epoch leaked"
    assert authority.authorized_epochs == [1, 2]
    assert authority.resolutions == 3


async def test_lexical_only_results_are_validated_against_the_serving_epoch() -> None:
    service, authority, tenant, col = await _two_epoch_service([1, 2, 2], lexical=True)
    results = await service.retrieve(
        "doc",
        top_k=3,
        search_strategy=SearchStrategy.SPARSE,
        tenant=TenantContext(tenant_id=tenant, collection_id=col),
    )
    # Epoch 1's lexical hit is discarded; epoch 2 has no lexical hit: empty, not stale.
    assert results == []
    assert authority.resolutions == 3


async def test_retrieval_fails_closed_when_the_epoch_never_stabilizes() -> None:
    from ragforge.domain.exceptions import RetrievalConsistencyError
    from ragforge.services.retrieval import TENANT_EPOCH_MAX_ATTEMPTS

    flapping = [1, 2] * (TENANT_EPOCH_MAX_ATTEMPTS + 1)
    service, authority, tenant, col = await _two_epoch_service(flapping)
    with pytest.raises(RetrievalConsistencyError):
        await service.retrieve(
            "doc", top_k=3, tenant=TenantContext(tenant_id=tenant, collection_id=col)
        )
    assert authority.resolutions == TENANT_EPOCH_MAX_ATTEMPTS + 1
    assert len(authority.authorized_epochs) == TENANT_EPOCH_MAX_ATTEMPTS


async def test_stable_epoch_costs_exactly_one_validation() -> None:
    service, authority, tenant, col = await _two_epoch_service([2, 2, 2])
    results = await service.retrieve(
        "doc", top_k=3, tenant=TenantContext(tenant_id=tenant, collection_id=col)
    )
    assert results and authority.resolutions == 2 and authority.authorized_epochs == [2]


def test_same_generation_on_another_space_is_a_different_epoch() -> None:
    tenant, col = uuid4(), uuid4()
    a, b = _space(dimension=8), _space(dimension=8)
    assert RetrievalService._same_serving_epoch(
        _scope(tenant, col, 2, a), _scope(tenant, col, 2, a)
    )
    assert not RetrievalService._same_serving_epoch(
        _scope(tenant, col, 2, a), _scope(tenant, col, 2, b)
    )
    assert not RetrievalService._same_serving_epoch(
        _scope(tenant, col, 2, a), _scope(tenant, col, 3, a)
    )


def test_consistency_error_maps_to_retryable_503() -> None:
    from ragforge.api.errors import map_domain_exception
    from ragforge.domain.exceptions import RetrievalConsistencyError

    status_code, detail = map_domain_exception(RetrievalConsistencyError("x"))
    assert status_code == 503 and "retry" in detail.lower()


# --------------------------------------------------------------------------------------
# Worker routing
# --------------------------------------------------------------------------------------


def _worker(registry: BaseEmbeddingSpaceRegistry | None) -> DistributedIndexingWorker:
    return DistributedIndexingWorker(
        lambda: None,  # type: ignore[arg-type,return-value]
        None,  # type: ignore[arg-type]
        DeterministicEmbeddingProvider(dimension=64),
        QdrantVectorStore(
            client=AsyncQdrantClient(location=":memory:"), collection_name="d", dimension=64
        ),
        space_registry=registry,
    )


async def test_worker_routes_bound_generations_to_their_space() -> None:
    space = _space(dimension=24)
    store = QdrantVectorStore(
        client=AsyncQdrantClient(location=":memory:"), collection_name="s", dimension=24
    )
    provider = DeterministicEmbeddingProvider(dimension=24)
    worker = _worker(_StaticRegistry({space.id: EmbeddingSpaceRuntime(space, provider, store)}))
    assert await worker._components_for(space) == (provider, store)
    legacy_provider, legacy_store = await worker._components_for(None)
    assert legacy_store.collection_name == "d"

    # A worker without a registry dead-letters (replayable) instead of writing vectors of
    # a bound generation into the default index.
    with pytest.raises(NonRetryableEventError, match="registry"):
        await _worker(None)._components_for(space)

    class _Refusing(_StaticRegistry):
        async def runtime(self, space: EmbeddingSpaceRecord) -> EmbeddingSpaceRuntime:
            raise EmbeddingSpaceStateError("retired")

    with pytest.raises(NonRetryableEventError, match="retired"):
        await _worker(_Refusing({}))._components_for(space)


def test_retained_generation_is_not_stale_for_the_worker() -> None:
    def col(active: int, marker_target: int | None) -> CollectionRecord:
        return CollectionRecord(
            id=uuid4(),
            tenant_id=uuid4(),
            name="c",
            qdrant_collection="q",
            embedding_provider="deterministic",
            embedding_model="m",
            vector_dimension=8,
            active_generation=active,
            status="migrating" if marker_target else "active",
            metadata={"migration": {"target_generation": marker_target}} if marker_target else {},
        )

    retired = DistributedIndexingWorker._is_retired_generation
    assert retired(col(3, None), 1)
    assert not retired(col(3, 1), 1)  # retained for rollback
    assert retired(col(3, 1), 2)  # an abandoned generation stays stale
    assert not retired(col(3, None), 3)
    assert not retired(col(1, 3), 3)  # target being built


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def _args(argv: list[str]) -> argparse.Namespace:
    return build_parser().parse_args(["embeddings", *argv])


@pytest.mark.parametrize(
    "argv",
    [
        ["rollback", str(UUID(int=7))],
        ["retire", str(UUID(int=7))],
        ["retire", str(UUID(int=7)), "--confirm", str(UUID(int=8))],
        ["retire-space", "old-space"],
        ["retire-space", "old-space", "--confirm", "other"],
    ],
)
async def test_destructive_commands_require_exact_confirmation(argv: list[str]) -> None:
    args = _args(argv)
    assert args.embeddings_command in CONFIRMED_COMMANDS
    with pytest.raises(ValueError, match="--confirm"):
        require_confirmation(args)
    # Refused before any database or index is touched (no database configured here).
    with pytest.raises(ValueError, match="--confirm"):
        await execute_embeddings_command(args, Settings(database_url=None))


def test_confirmation_accepts_the_exact_identifier_and_spares_safe_commands() -> None:
    mig = str(UUID(int=7))
    require_confirmation(_args(["retire", mig, "--confirm", mig]))
    require_confirmation(_args(["retire-space", "old", "--confirm", "old"]))
    for argv in (["status", mig], ["verify", mig], ["activate", mig], ["spaces"]):
        require_confirmation(_args(argv))


def test_register_resolves_known_fastembed_dimension_and_requires_others() -> None:
    spec = _spec_from_args(
        _args(["register", "--provider", "fastembed", "--model", "BAAI/bge-small-en-v1.5"])
    )
    assert spec.dimension == 384
    with pytest.raises(ValueError, match="--dimension"):
        _spec_from_args(_args(["register", "--provider", "deterministic", "--model", "x"]))
    dot = _spec_from_args(
        _args(
            [
                "register",
                "--provider",
                "deterministic",
                "--model",
                "x",
                "--dimension",
                "32",
                "--distance",
                "dot",
            ]
        )
    )
    assert (dot.dimension, dot.distance) == (32, EmbeddingDistance.DOT)


def test_main_reports_missing_confirmation_as_error(capsys: pytest.CaptureFixture[str]) -> None:
    from ragforge.cli import main

    assert main(["embeddings", "retire", str(UUID(int=1))]) == 1
    assert "--confirm" in capsys.readouterr().err


# --------------------------------------------------------------------------------------
# Migration file invariants
# --------------------------------------------------------------------------------------


def test_migration_is_additive_and_frozen_literals_match_orm() -> None:
    source = MIGRATION_FILE.read_text(encoding="utf-8")
    # The upgrade function body only (up to the next top-level definition).
    body = source.split("def upgrade", 1)[1].split("\ndef ", 1)[0]
    # No data rewrite of existing tables (no backfill, no UPDATE/DELETE/INSERT).
    for forbidden in ("UPDATE ", "DELETE ", "INSERT ", "op.execute", "get_bind"):
        assert forbidden not in body, forbidden
    assert "import ragforge" not in source and "from ragforge" not in source

    def literal(name: str) -> list[str]:
        match = re.search(rf'^{name} = "(.*)"$', source, re.MULTILINE)
        assert match, name
        return sorted(v.strip().strip("'") for v in match.group(1).split(","))

    assert literal("_DISTANCES") == EMBEDDING_DISTANCE_VALUES
    assert literal("_SPACE_STATUSES") == EMBEDDING_SPACE_STATUS_VALUES
    assert literal("_MIGRATION_STATUSES") == EMBEDDING_MIGRATION_STATUS_VALUES
    assert literal("_OPEN_MIGRATION_STATUSES") == sorted(OPEN_EMBEDDING_MIGRATION_STATUSES)
    assert sorted(OPEN_EMBEDDING_MIGRATION_STATUSES) == sorted(
        s.value for s in EmbeddingMigrationStatus if _migration(s).is_open
    )
    # Downgrade is guarded (see the live scratch-database test for behaviour).
    downgrade = source.split("def downgrade", 1)[1]
    assert downgrade.split(":", 1)[1].strip().startswith("_refuse_unservable_downgrade()")
    assert "get_revision_argument() is None" in source


def test_downgrade_guard_exempts_exactly_the_base_destination() -> None:
    """Regression: Alembic reports a 'base' destination as None, never as 'base'."""
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    cfg = Config(str(MIGRATION_FILE.parents[6] / "alembic.ini"))
    cfg.set_main_option("script_location", str(MIGRATION_FILE.parents[1]))
    script = ScriptDirectory.from_config(cfg)
    assert script.as_revision_number("base") is None
    assert script.as_revision_number("20261214_0003") == "20261214_0003"


def test_envelope_cg_fields_unchanged_for_space_events() -> None:
    # Space routing relies on the existing envelope (no new required fields).
    env = EventEnvelope(
        event_type="upsert_version_chunks",
        aggregate_type="document",
        aggregate_id=uuid4(),
        tenant_id=uuid4(),
        collection_id=uuid4(),
        collection_generation=3,
        generation=2,
        idempotency_key="k",
    )
    assert env.collection_generation == 3
