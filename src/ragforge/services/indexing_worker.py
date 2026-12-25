import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from ragforge.adapters.postgres import (
    PostgresConnectionError,
    acquire_document_lock,
    claim_job_by_id,
    get_collection,
    refresh_after_lock,
)
from ragforge.adapters.postgres.unit_of_work import PostgresUnitOfWork
from ragforge.adapters.vector_stores.qdrant import QdrantVectorStore
from ragforge.core.context import OperationContext, operation_context
from ragforge.core.heartbeat import HeartbeatFile
from ragforge.core.metrics import MetricsSnapshotLogger, PipelineMetrics
from ragforge.domain.enums import (
    DocumentLifecycleStatus,
    DocumentVersionStatus,
    OutboxEventType,
)
from ragforge.domain.exceptions import (
    EmbeddingSpaceCompatibilityError,
    EmbeddingSpaceStateError,
    VectorDimensionMismatchError,
    VectorStoreConnectionError,
    VectorStoreError,
)
from ragforge.domain.models import CollectionRecord, EmbeddingSpaceRecord, EventEnvelope
from ragforge.ports.embedding_spaces import BaseEmbeddingSpaceRegistry
from ragforge.ports.embeddings import BaseEmbeddingProvider
from ragforge.ports.messaging import BaseEventConsumer, BaseEventPublisher, ConsumedEvent
from ragforge.services.distributed_ingestion import migration_shadow_generation
from ragforge.services.outbox_publisher import compute_backoff_seconds

logger = logging.getLogger(__name__)

_EMBEDDING_SLICE = 32  # chunks per embedding call


class NonRetryableEventError(Exception):
    """Raised when an event cannot succeed via retries and must go to dead-letter."""


class DeadLetterUnavailableError(Exception):
    """Raised when a terminally failed event could not be recorded in any DLQ sink."""


# Failing to *reach* a dependency says nothing about the event being processed. Such
# failures must not spend the event's retry budget: with a per-event budget of a few
# seconds, a short PostgreSQL/Qdrant outage would otherwise dead-letter healthy events
# (measured in M1.7: a 5 s outage dead-lettered every in-flight event). They propagate to
# the run loop instead, which rewinds the uncommitted offset and backs off, so the event is
# redelivered and processed once the dependency is back (processing is idempotent).
DEPENDENCY_UNAVAILABLE_ERRORS: tuple[type[Exception], ...] = (
    PostgresConnectionError,
    VectorStoreConnectionError,
)


def _space_repository(uow: Any) -> Any:
    """The unit of work's embedding-space repository, or None if it does not provide one.

    Units of work without embedding-space support (the property is optional on the port)
    are treated as holding only legacy, unbound generations.
    """
    try:
        return uow.embedding_spaces
    except (NotImplementedError, AttributeError):
        return None


async def _bound_space(
    uow: Any, tenant_id: UUID, collection_id: UUID, collection_generation: int
) -> EmbeddingSpaceRecord | None:
    repo = _space_repository(uow)
    if repo is None:
        return None
    space: EmbeddingSpaceRecord | None = await repo.get_generation_space(
        tenant_id, collection_id, collection_generation
    )
    return space


async def _interruptible_sleep(delay: float, stop_event: asyncio.Event | None) -> None:
    if stop_event is None:
        await asyncio.sleep(delay)
        return
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=delay)
    except TimeoutError:
        pass


class DistributedIndexingWorker:
    """Consumes Kafka indexing events, embeds authoritative PG chunks, and syncs Qdrant."""

    def __init__(
        self,
        uow_factory: Callable[[], PostgresUnitOfWork],
        consumer: BaseEventConsumer,
        embedding_provider: BaseEmbeddingProvider,
        vector_store: QdrantVectorStore,
        *,
        dlq_publisher: BaseEventPublisher | None = None,
        dlq_topic: str = "ragforge.indexing.dlq.v1",
        worker_id: str | None = None,
        max_retries: int = 3,
        retry_base_seconds: float = 0.5,
        retry_max_seconds: float = 15.0,
        poll_timeout_ms: int = 500,
        batch_size: int = 32,
        metrics: PipelineMetrics | None = None,
        space_registry: BaseEmbeddingSpaceRegistry | None = None,
        metrics_log_interval_seconds: float = 0.0,
        heartbeat: HeartbeatFile | None = None,
    ) -> None:
        self._uow_factory = uow_factory
        # Generations bound to an embedding space are embedded and stored through the
        # space's own provider and index; unbound (legacy) generations use the defaults.
        self._space_registry = space_registry
        self._consumer = consumer
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store
        self._dlq_publisher = dlq_publisher
        self._dlq_topic = dlq_topic
        self._worker_id = worker_id or f"worker-{uuid4().hex[:10]}"
        self._max_retries = max_retries
        self._retry_base_seconds = retry_base_seconds
        self._retry_max_seconds = retry_max_seconds
        self._poll_timeout_ms = poll_timeout_ms
        self._batch_size = batch_size
        self._metrics = metrics or PipelineMetrics()
        self._heartbeat = heartbeat or HeartbeatFile(None)
        self._metrics_logger = MetricsSnapshotLogger(
            self._metrics, role="indexing_worker", interval_seconds=metrics_log_interval_seconds
        )

    @property
    def worker_id(self) -> str:
        return self._worker_id

    async def _components_for(
        self, space: EmbeddingSpaceRecord | None
    ) -> tuple[BaseEmbeddingProvider, QdrantVectorStore]:
        """Provider and index for one generation (legacy defaults when unbound)."""
        if space is None:
            return self._embedding_provider, self._vector_store
        if self._space_registry is None:
            # Deterministic misconfiguration: dead-letter (replayable once fixed).
            raise NonRetryableEventError(
                f"Generation is bound to embedding space '{space.name}' but this worker has "
                "no embedding-space registry."
            )
        try:
            runtime = await self._space_registry.runtime(space)
        except (EmbeddingSpaceCompatibilityError, EmbeddingSpaceStateError) as exc:
            raise NonRetryableEventError(str(exc)) from exc
        if not isinstance(runtime.store, QdrantVectorStore):
            raise NonRetryableEventError("Embedding space index is not a Qdrant vector store.")
        return runtime.provider, runtime.store

    async def _collection_stores(self, env: EventEnvelope) -> list[QdrantVectorStore]:
        """Every index that may hold points of this collection (legacy + bound spaces)."""
        async with self._uow_factory() as uow:
            repo = _space_repository(uow)
            spaces = (
                await repo.list_collection_spaces(env.tenant_id, env.collection_id)
                if repo is not None
                else {}
            )
            await uow.commit()
        stores = [self._vector_store]
        seen = {getattr(self._vector_store, "collection_name", None)}
        for space in {s.id: s for s in spaces.values()}.values():
            if space.status != "active":
                continue  # retired: its whole index was already removed
            _provider, store = await self._components_for(space)
            if store.collection_name not in seen:
                seen.add(store.collection_name)
                stores.append(store)
        return stores

    @staticmethod
    def _is_retired_generation(col: CollectionRecord, collection_generation: int) -> bool:
        """Older than the serving generation and not retained for an open migration."""
        return collection_generation < col.active_generation and (
            collection_generation != migration_shadow_generation(col)
        )

    async def process_once(self, stop_event: asyncio.Event | None = None) -> int:
        """Poll one Kafka batch, process events durably, and commit offsets only after success.

        Any exception escaping this method leaves the failed record (and the rest of the
        batch) uncommitted; callers must ``rewind_uncommitted()`` before polling again so
        the consumer's in-memory position does not skip them.
        """
        batch = await self._consumer.poll_batch(
            timeout_ms=self._poll_timeout_ms,
            max_records=self._batch_size,
        )
        lag_map = await self._consumer.consumer_lag()
        if lag_map:
            self._metrics.set_consumer_lag(lag_map)
        self._metrics.record_heartbeat(healthy=True)

        if not batch:
            return 0

        handled = 0
        for consumed in batch:
            if stop_event is not None and stop_event.is_set():
                # Graceful shutdown: leave the remainder uncommitted for redelivery.
                await self._consumer.rewind_uncommitted()
                break
            self._heartbeat.beat()
            env = consumed.envelope
            # Logs and usage of the work belong to the tenant and request that caused it.
            context = OperationContext(str(env.correlation_id or env.event_id), env.tenant_id)
            with operation_context(context):
                await self._process_with_retries(consumed)
            await self._consumer.commit([consumed])
            handled += 1
        return handled

    async def _process_with_retries(self, consumed: ConsumedEvent) -> None:
        """Process an event; on terminal failure record it durably or raise.

        Returning normally means the offset may be committed: the event was either applied
        or durably dead-lettered somewhere it can be replayed from.
        """
        env = consumed.envelope
        attempt = 0
        while True:
            attempt += 1
            start_t = self._metrics.monotonic()
            try:
                indexed = await self._handle_envelope(env)
                self._metrics.observe_processing_latency(self._metrics.monotonic() - start_t)
                self._observe(start_t, "skipped" if indexed is None else "ok", indexed or 0)
                self._metrics.inc_consumed()
                return
            except NonRetryableEventError as exc:
                await self._dead_letter(env, error=str(exc))
                self._observe(start_t, "dead_letter")
                return
            except asyncio.CancelledError:
                raise
            except DEPENDENCY_UNAVAILABLE_ERRORS as exc:
                self._metrics.inc_retries()
                self._observe(start_t, "unavailable")
                logger.warning(
                    "Dependency unavailable while processing event=%s correlation_id=%s; "
                    "leaving it uncommitted for redelivery: %s",
                    env.event_id,
                    env.correlation_id,
                    exc,
                )
                raise
            except Exception as exc:
                self._metrics.inc_retries()
                logger.warning(
                    "Worker transient error on event=%s attempt=%d/%d correlation_id=%s: %s",
                    env.event_id,
                    attempt,
                    self._max_retries,
                    env.correlation_id,
                    exc,
                )
                if attempt >= self._max_retries:
                    await self._dead_letter(env, error=f"{type(exc).__name__}: {exc}")
                    self._observe(start_t, "dead_letter")
                    return
                self._observe(start_t, "retry")
                delay = compute_backoff_seconds(
                    attempt,
                    base_seconds=self._retry_base_seconds,
                    max_seconds=self._retry_max_seconds,
                )
                await asyncio.sleep(delay)

    def _observe(self, started: float, outcome: str, chunks: int = 0) -> None:
        self._metrics.observe_operation(
            "indexing", self._metrics.monotonic() - started, outcome=outcome, items=chunks
        )

    async def _dead_letter(self, env: EventEnvelope, *, error: str) -> None:
        """Durably record a terminal failure before its offset may be committed.

        Two sinks: the PostgreSQL outbox row (authoritative, replayable via the replay
        API) and the Kafka DLQ topic. PostgreSQL must record it whenever the event has an
        outbox row: a dead letter that exists only in Kafka is invisible to the source of
        truth (outbox stays 'completed', the job stays pending forever) and cannot be
        replayed. So if PostgreSQL cannot be reached the offset stays uncommitted and the
        event is redelivered later. The Kafka DLQ alone suffices only for events PostgreSQL
        positively reports it does not know (e.g. injected or foreign records).
        """
        recorded_pg = await self._record_dead_letter_in_outbox(env, error=error)
        if recorded_pg is None:
            raise DeadLetterUnavailableError(
                f"Event {env.event_id} failed terminally but PostgreSQL could not record the "
                "dead letter; leaving offset uncommitted for redelivery."
            )
        published_dlq = await self._route_to_dlq(env, error=error)
        if not (recorded_pg or published_dlq):
            raise DeadLetterUnavailableError(
                f"Event {env.event_id} failed terminally and no dead-letter sink accepted it; "
                "leaving offset uncommitted for redelivery."
            )
        self._metrics.inc_dead_letters()
        await self._mark_job_failed_if_present(env, error=error)

    async def _record_dead_letter_in_outbox(self, env: EventEnvelope, *, error: str) -> bool | None:
        """True: recorded. False: PostgreSQL has no such outbox row. None: unavailable."""
        try:
            async with self._uow_factory() as uow:
                recorded = await uow.outbox.mark_consumer_dead_letter(
                    env.tenant_id, env.event_id, error[:512], datetime.now(UTC)
                )
                await uow.commit()
            return bool(recorded)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Could not record dead-letter for event=%s in outbox: %s", env.event_id, exc
            )
            return None

    async def _route_to_dlq(self, env: EventEnvelope, *, error: str) -> bool:
        logger.error(
            "Routing event=%s type=%s correlation_id=%s to DLQ: %s",
            env.event_id,
            env.event_type,
            env.correlation_id,
            error,
        )
        if self._dlq_publisher is None:
            return False
        dlq_env = EventEnvelope(
            schema_version=env.schema_version,
            event_id=uuid4(),
            event_type=f"{env.event_type}.dlq",
            aggregate_type=env.aggregate_type,
            aggregate_id=env.aggregate_id,
            tenant_id=env.tenant_id,
            collection_id=env.collection_id,
            collection_generation=env.collection_generation,
            generation=env.generation,
            idempotency_key=f"dlq:{env.event_id}:{uuid4().hex[:8]}",
            correlation_id=env.correlation_id,
            causation_id=env.event_id,
            payload={
                "failed_event_id": str(env.event_id),
                "failed_event_type": env.event_type,
                "error": error[:512],
            },
        )
        try:
            await self._dlq_publisher.publish(self._dlq_topic, dlq_env)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("DLQ topic publish failed for event=%s: %s", env.event_id, exc)
            return False
        return True

    async def _mark_job_failed_if_present(self, env: EventEnvelope, *, error: str) -> None:
        raw_job_id = env.payload.get("job_id")
        if not raw_job_id:
            return
        try:
            job_id = UUID(str(raw_job_id))
            now = datetime.now(UTC)
            async with self._uow_factory() as uow:
                claimed = await claim_job_by_id(
                    uow.session,
                    job_id=job_id,
                    worker_id=self._worker_id,
                    lease_until=now + timedelta(seconds=30),
                    now=now,
                    tenant_id=env.tenant_id,
                )
                if claimed is not None:
                    await uow.jobs.mark_failed(
                        job_id,
                        worker_id=self._worker_id,
                        error_message=error[:512],
                        completed_at=now,
                    )
                await uow.commit()
        except Exception as exc:
            logger.warning("Could not mark job failed for event=%s: %s", env.event_id, exc)

    async def _handle_envelope(self, env: EventEnvelope) -> int | None:
        """Apply an event. Returns the chunks indexed, or None if it was outdated."""
        if env.event_type == OutboxEventType.DELETE_DOCUMENT.value:
            await self._handle_delete_document(env)
            return 0

        if env.event_type == OutboxEventType.DELETE_STALE_GENERATION.value:
            await self._handle_delete_stale_collection_generation(env)
            return 0

        if env.event_type == OutboxEventType.UPSERT_VERSION_CHUNKS.value:
            return await self._handle_upsert_version_chunks(env)

        raise NonRetryableEventError(f"Unsupported event_type '{env.event_type}'.")

    async def _handle_delete_document(self, env: EventEnvelope) -> None:
        async with self._uow_factory() as uow:
            doc = await uow.documents.get_by_id(env.tenant_id, env.collection_id, env.aggregate_id)
            await uow.commit()

        max_doc_gen: int | None = env.generation if env.generation > 0 else None
        if doc is not None and doc.deleted_at is None:
            # Document was re-ingested and is active: never wipe newer live vectors.
            if env.generation == 0:
                await self._complete_linked_job(env, stats={"skipped_delete": "document_active"})
                return
            if doc.active_generation > 0:
                max_safe = min(env.generation, doc.active_generation - 1)
                if max_safe < 1:
                    await self._complete_linked_job(
                        env, stats={"skipped_delete": "document_active"}
                    )
                    return
                max_doc_gen = max_safe

        # The document may have points in several embedding spaces (open migration,
        # retained rollback index): delete from every index of the collection.
        for store in await self._collection_stores(env):
            await store.delete_document_points(
                tenant_id=env.tenant_id,
                collection_id=env.collection_id,
                document_id=env.aggregate_id,
                max_document_generation=max_doc_gen,
            )
        await self._complete_linked_job(env, stats={"deleted_document": str(env.aggregate_id)})
        logger.info(
            "Processed delete_document event=%s doc=%s cg=%d dg=%d correlation_id=%s",
            env.event_id,
            env.aggregate_id,
            env.collection_generation,
            env.generation,
            env.correlation_id,
        )

    async def _handle_delete_stale_collection_generation(self, env: EventEnvelope) -> None:
        async with self._uow_factory() as uow:
            col = await get_collection(
                uow.session, tenant_id=env.tenant_id, collection_id=env.collection_id
            )
            await uow.commit()
        if (
            col is None
            or col.status == "deleting"
            or env.collection_generation < col.active_generation
        ):
            return
        shadow = migration_shadow_generation(col)
        if shadow is not None and shadow < col.active_generation:
            # A previous generation is retained for rollback: never purge it here.
            return
        async with self._uow_factory() as uow:
            space = await _bound_space(uow, env.tenant_id, env.collection_id, col.active_generation)
            await uow.commit()
        _provider, store = await self._components_for(space)
        await store.delete_stale_collection_generations(
            tenant_id=env.tenant_id,
            collection_id=env.collection_id,
            active_collection_generation=col.active_generation,
        )

    async def _handle_upsert_version_chunks(self, env: EventEnvelope) -> int | None:
        raw_version_id = env.payload.get("version_id")
        if not raw_version_id:
            raise NonRetryableEventError("Missing 'version_id' in upsert_version_chunks payload.")
        try:
            version_id = UUID(str(raw_version_id))
        except ValueError as exc:
            raise NonRetryableEventError("Invalid UUID format for 'version_id'.") from exc

        # Step 1: Load authoritative records from PostgreSQL (short TX, zero network I/O)
        async with self._uow_factory() as uow:
            col = await get_collection(
                uow.session, tenant_id=env.tenant_id, collection_id=env.collection_id
            )
            doc = await uow.documents.get_by_id(env.tenant_id, env.collection_id, env.aggregate_id)
            version = await uow.versions.get_by_id(env.tenant_id, version_id)
            chunks = await uow.chunks.list_by_version(env.tenant_id, version_id)
            space = await _bound_space(
                uow, env.tenant_id, env.collection_id, env.collection_generation
            )
            await uow.commit()

        # Validate currency against authoritative PostgreSQL state
        if col is None or col.status == "deleting":
            logger.info(
                "Skipping event=%s for deleted/missing collection=%s",
                env.event_id,
                env.collection_id,
            )
            await self._complete_linked_job(
                env, stats={"skipped": "collection_missing_or_deleting"}
            )
            return None
        if (
            doc is None
            or doc.deleted_at is not None
            or doc.status
            in (
                DocumentLifecycleStatus.DELETING,
                DocumentLifecycleStatus.DELETED,
            )
        ):
            logger.info(
                "Skipping event=%s for deleted/missing doc=%s",
                env.event_id,
                env.aggregate_id,
            )
            await self._complete_linked_job(env, stats={"skipped": "document_deleted_or_missing"})
            return None
        if version is None or version.document_id != doc.id:
            logger.info(
                "Skipping event=%s for missing/mismatched version=%s",
                env.event_id,
                version_id,
            )
            await self._complete_linked_job(env, stats={"skipped": "version_missing"})
            return None
        if self._is_retired_generation(col, env.collection_generation):
            logger.info(
                "Skipping stale collection_generation event=%s (event_cg=%d < active_cg=%d)",
                env.event_id,
                env.collection_generation,
                col.active_generation,
            )
            await self._complete_linked_job(env, stats={"skipped": "stale_collection_generation"})
            return None
        if (
            env.collection_generation == col.active_generation
            and env.generation < doc.active_generation
        ):
            logger.info(
                "Skipping stale document_generation event=%s (event_dg=%d < active_dg=%d)",
                env.event_id,
                env.generation,
                doc.active_generation,
            )
            await self._complete_linked_job(env, stats={"skipped": "stale_document_generation"})
            return None
        if version.status in (DocumentVersionStatus.SUPERSEDED, DocumentVersionStatus.FAILED):
            logger.info(
                "Skipping event=%s for %s version=%s",
                env.event_id,
                version.status,
                version_id,
            )
            await self._complete_linked_job(env, stats={"skipped": f"version_{version.status}"})
            return None

        # Step 2: Generate embeddings OUTSIDE PostgreSQL transactions, with the provider
        # of the embedding space this generation is bound to.
        provider, store = await self._components_for(space)
        emb_start = self._metrics.monotonic()
        texts = [c.content for c in chunks]
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _EMBEDDING_SLICE):
            # A large document takes minutes on CPU: show that the worker is alive.
            self._heartbeat.beat()
            vectors += await provider.embed_texts(texts[start : start + _EMBEDDING_SLICE])
        embedding_seconds = self._metrics.monotonic() - emb_start
        self._metrics.observe_embedding_latency(embedding_seconds)
        self._metrics.observe_operation("embedding", embedding_seconds, items=len(texts))

        if len(vectors) != len(chunks) or any(len(v) != store.dimension for v in vectors):
            # Deterministic misconfiguration: retrying cannot help, dead-letter it so it can
            # be replayed once a correctly configured worker is deployed.
            raise NonRetryableEventError(
                str(
                    VectorDimensionMismatchError(
                        f"Embedding output ({len(vectors)} vectors) does not match the "
                        f"{len(chunks)} chunks at vector store dimension {store.dimension}."
                    )
                )
            )

        # Step 3: Idempotent generation-scoped Qdrant upsert + verification
        qd_start = self._metrics.monotonic()
        point_ids = await store.upsert_version_points(chunks, vectors)
        if point_ids and not await store.verify_points_exist(point_ids):
            raise VectorStoreError(
                f"Qdrant verification failed after upsert for version={version_id}."
            )
        self._metrics.observe_qdrant_upsert_latency(self._metrics.monotonic() - qd_start)

        # Step 4: Activate PostgreSQL version atomically while checking concurrency invariants
        activated_live_epoch = False
        stale_self_superseded = False
        now = datetime.now(UTC)

        async with self._uow_factory() as uow:
            # Serialize with ingestion, deletion, and any other worker activating this
            # document (duplicate delivery / zombie after rebalance). Without it two
            # activations can interleave so the older generation commits last and points
            # the document at vectors the newer activation's cleanup already deleted.
            await acquire_document_lock(
                uow.session,
                tenant_id=env.tenant_id,
                collection_id=env.collection_id,
                source_key=doc.canonical_source_path,
            )
            refresh_after_lock(uow)
            fresh_col = await get_collection(
                uow.session, tenant_id=env.tenant_id, collection_id=env.collection_id
            )
            fresh_doc = await uow.documents.get_by_id(
                env.tenant_id, env.collection_id, env.aggregate_id
            )
            fresh_version = await uow.versions.get_by_id(env.tenant_id, version_id)
            if (
                fresh_col is None
                or fresh_col.status == "deleting"
                or fresh_doc is None
                or fresh_doc.deleted_at is not None
                or fresh_doc.status
                in (DocumentLifecycleStatus.DELETING, DocumentLifecycleStatus.DELETED)
                or fresh_version is None
                or fresh_version.status
                in (DocumentVersionStatus.SUPERSEDED, DocumentVersionStatus.FAILED)
            ):
                stale_self_superseded = True
            elif self._is_retired_generation(fresh_col, env.collection_generation):
                # Migration finalized while we were embedding: this epoch is retired and its
                # cleanup event may already have run, so our fresh points would be orphans.
                stale_self_superseded = True
            elif (
                env.collection_generation == fresh_col.active_generation
                and fresh_doc.active_generation > env.generation
            ):
                # A newer generation committed while we were embedding; do NOT overwrite newer state
                stale_self_superseded = True
            else:
                await uow.versions.mark_status(
                    env.tenant_id,
                    version_id,
                    DocumentVersionStatus.ACTIVE,
                    activated_at=now,
                )
                await uow.versions.supersede_prior_versions(
                    env.tenant_id,
                    fresh_doc.id,
                    active_generation=env.generation,
                    collection_generation=env.collection_generation,
                )
                if env.collection_generation == fresh_col.active_generation:
                    await uow.documents.mark_status(
                        env.tenant_id,
                        env.collection_id,
                        fresh_doc.id,
                        DocumentLifecycleStatus.ACTIVE,
                        active_generation=env.generation,
                        current_version_id=version_id,
                    )
                    activated_live_epoch = True
                # No error swallowing here: after a failed statement PostgreSQL aborts the
                # transaction, so the commit below would fail anyway. Let the whole
                # activation roll back and retry as a unit.
                await self._complete_linked_job_in_uow(
                    uow,
                    env,
                    now=now,
                    stats={
                        "chunks_upserted": len(point_ids),
                        "collection_generation": env.collection_generation,
                        "document_generation": env.generation,
                    },
                )
            await uow.commit()

        # Step 5: Safe Qdrant cleanup ONLY after PostgreSQL confirmed active generation
        if stale_self_superseded:
            # Clean up only our superseded points safely without touching active generation!
            await store.delete_point_ids(point_ids)
            return None

        if (activated_live_epoch or env.collection_generation > 1) and env.generation > 1:
            await store.delete_stale_document_generations(
                tenant_id=env.tenant_id,
                collection_id=env.collection_id,
                document_id=env.aggregate_id,
                collection_generation=env.collection_generation,
                min_active_document_generation=env.generation,
            )

        logger.info(
            "Activated doc=%s version=%s cg=%d dg=%d points=%d correlation_id=%s",
            env.aggregate_id,
            version_id,
            env.collection_generation,
            env.generation,
            len(point_ids),
            env.correlation_id,
        )
        return len(point_ids)

    async def _complete_linked_job(self, env: EventEnvelope, *, stats: dict[str, Any]) -> None:
        now = datetime.now(UTC)
        async with self._uow_factory() as uow:
            await self._complete_linked_job_in_uow(uow, env, now=now, stats=stats)
            await uow.commit()

    async def _complete_linked_job_in_uow(
        self,
        uow: PostgresUnitOfWork,
        env: EventEnvelope,
        *,
        now: datetime,
        stats: dict[str, Any],
    ) -> None:
        raw_job_id = env.payload.get("job_id")
        if not raw_job_id:
            return
        try:
            job_id = UUID(str(raw_job_id))
        except ValueError:
            return
        claimed = await claim_job_by_id(
            uow.session,
            job_id=job_id,
            worker_id=self._worker_id,
            lease_until=now + timedelta(seconds=30),
            now=now,
            tenant_id=env.tenant_id,
        )
        if claimed is not None:
            await uow.jobs.mark_completed(
                job_id,
                worker_id=self._worker_id,
                stats=stats,
                completed_at=now,
            )

    async def run(self, stop_event: asyncio.Event | None = None) -> None:
        """Run consumer loop with manual offset commits until stopped or cancelled."""
        await self._consumer.start()
        if self._dlq_publisher is not None:
            await self._dlq_publisher.start()
        consecutive_failures = 0
        try:
            while stop_event is None or not stop_event.is_set():
                self._heartbeat.beat()
                self._metrics_logger.maybe_log()
                try:
                    await self.process_once(stop_event)
                    consecutive_failures = 0
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    # Infrastructure outage (PostgreSQL, Qdrant, Kafka commit/rebalance, DLQ):
                    # nothing past the last commit is acknowledged. Rewind so the next poll
                    # redelivers it instead of silently skipping, then back off.
                    consecutive_failures += 1
                    self._metrics.record_heartbeat(healthy=False)
                    logger.error(
                        "Indexing worker iteration failed (consecutive=%d): %s: %s",
                        consecutive_failures,
                        type(exc).__name__,
                        exc,
                    )
                    try:
                        await self._consumer.rewind_uncommitted()
                    except Exception as rewind_exc:
                        logger.warning("Consumer rewind failed: %s", rewind_exc)
                    delay = compute_backoff_seconds(
                        consecutive_failures,
                        base_seconds=self._retry_base_seconds,
                        max_seconds=self._retry_max_seconds,
                    )
                    await _interruptible_sleep(delay, stop_event)
        finally:
            await self._consumer.stop()
            if self._dlq_publisher is not None:
                await self._dlq_publisher.stop()
