import logging
from collections.abc import Sequence
from typing import Any
from uuid import UUID, uuid5

from httpx import Limits
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client.models import (
    Condition,
    Distance,
    FieldCondition,
    Filter,
    HasIdCondition,
    IsEmptyCondition,
    KeywordIndexParams,
    KeywordIndexType,
    MatchValue,
    PayloadField,
    PayloadSchemaType,
    PointIdsList,
    PointStruct,
    Range,
    VectorParams,
)

from ragforge.domain.enums import EmbeddingDistance
from ragforge.domain.exceptions import (
    VectorDimensionMismatchError,
    VectorDistanceMismatchError,
    VectorStoreConnectionError,
    VectorStoreError,
)
from ragforge.domain.models import (
    Chunk,
    ChunkMetadata,
    RetrievedChunk,
    StoredChunkRecord,
    TenantScope,
)
from ragforge.ports.vector_store import BaseVectorStore

logger = logging.getLogger(__name__)

# For every client. Qdrant closes a connection that was idle for 5 seconds, and httpx reuses it
# for just as long: a request sent in that moment fails ("Server disconnected"; 1 of 750 when
# timed for it), and the API answers 503. The other numbers are the defaults of httpx.
CONNECTION_LIMITS = Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=2.0)

_IDENTITY_PAYLOAD_KEYS = (
    "tenant_id",
    "collection_id",
    "document_id",
    "version_id",
    "collection_generation",
    "document_generation",
    "chunk_id",
)

# HTTP status of failures that say nothing about the request, besides all 5xx (409: another
# process created the collection at the same moment).
_UNAVAILABLE_STATUS = frozenset({401, 403, 404, 408, 409, 429})

RAGFORGE_QDRANT_POINT_NAMESPACE = UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")

_QDRANT_DISTANCE: dict[EmbeddingDistance, Distance] = {
    EmbeddingDistance.COSINE: Distance.COSINE,
    EmbeddingDistance.DOT: Distance.DOT,
    EmbeddingDistance.EUCLID: Distance.EUCLID,
}

# Payload keys that define the isolation partition. They are set exclusively from a
# TenantScope and may never be supplied through caller-controlled ``filters``.
PARTITION_PAYLOAD_KEYS = frozenset(
    {"tenant_id", "collection_id", "collection_generation", "document_generation", "version_id"}
)


def scope_conditions(scope: TenantScope | None) -> list[Condition]:
    """Return the mandatory partition conditions for one Qdrant operation.

    This is the only place Qdrant tenant isolation is expressed. ``None`` selects the
    legacy single-tenant partition (points without any tenant identity); it never means
    "unfiltered".
    """
    if scope is None:
        return [IsEmptyCondition(is_empty=PayloadField(key="tenant_id"))]
    return [
        FieldCondition(key="tenant_id", match=MatchValue(value=str(scope.tenant_id))),
        FieldCondition(key="collection_id", match=MatchValue(value=str(scope.collection_id))),
        FieldCondition(
            key="collection_generation",
            match=MatchValue(value=scope.collection_generation),
        ),
    ]


def collection_partition_conditions(tenant_id: UUID, collection_id: UUID) -> list[Condition]:
    """Partition conditions for one tenant collection across all generations (maintenance)."""
    return [
        FieldCondition(key="tenant_id", match=MatchValue(value=str(tenant_id))),
        FieldCondition(key="collection_id", match=MatchValue(value=str(collection_id))),
    ]


def generate_qdrant_point_id(
    *,
    tenant_id: UUID,
    collection_id: UUID,
    document_id: UUID,
    collection_generation: int,
    document_generation: int,
    chunk_id: UUID,
) -> UUID:
    """Derive a collision-free deterministic UUIDv5 Qdrant point ID scoped by generation."""
    identity_string = (
        f"urn:ragforge:point:{tenant_id}:{collection_id}:{document_id}:"
        f"cg:{collection_generation}:dg:{document_generation}:chunk:{chunk_id}"
    )
    return uuid5(RAGFORGE_QDRANT_POINT_NAMESPACE, identity_string)


def _reason(exc: Exception) -> str:
    """What went wrong: timeouts have an empty message, only their type tells."""
    source = getattr(exc, "source", exc)
    return str(source) or type(source).__name__


class QdrantVectorStore(BaseVectorStore):
    """Production vector-store adapter interfacing with a Qdrant cluster or standalone instance.

    Stores Chunk embeddings as dense vectors indexed via Hierarchical Navigable Small World (HNSW)
    graphs, and retains full chunk and document provenance within the point payload.
    """

    def __init__(
        self,
        client: AsyncQdrantClient | None = None,
        url: str | None = None,
        api_key: str | None = None,
        collection_name: str = "ragforge_chunks",
        dimension: int = 64,
        distance: EmbeddingDistance | str = EmbeddingDistance.COSINE,
        timeout: int | None = None,
    ) -> None:
        if dimension <= 0:
            raise ValueError(f"Vector store dimension must be greater than 0, got {dimension}")

        self.collection_name = collection_name
        self.dimension = dimension
        self.distance = EmbeddingDistance(distance)
        self._url = url or "http://localhost:6333"
        self._api_key = api_key

        self._owned_client = client is None

        if client is not None:
            self._client = client
        else:
            self._client = AsyncQdrantClient(
                url=self._url,
                api_key=self._api_key,
                check_compatibility=False,
                limits=CONNECTION_LIMITS,
                timeout=timeout,
            )

        self._initialized = False

    async def _ensure_payload_indexes(self) -> None:
        """Create tenant and generation payload indexes idempotently when supported."""
        index_specs: list[tuple[str, Any]] = [
            ("tenant_id", KeywordIndexParams(type=KeywordIndexType.KEYWORD, is_tenant=True)),
            ("collection_id", PayloadSchemaType.KEYWORD),
            ("document_id", PayloadSchemaType.KEYWORD),
            ("collection_generation", PayloadSchemaType.INTEGER),
            ("document_generation", PayloadSchemaType.INTEGER),
        ]
        for field_name, schema in index_specs:
            try:
                await self._client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=schema,
                )
            except (NotImplementedError, AttributeError):
                return
            except Exception as exc:
                logger.debug(
                    "Skipping or retrying payload index creation for '%s': %s",
                    field_name,
                    exc,
                )

    async def ping(self) -> None:
        """Round-trip to Qdrant; raises when the service cannot be reached."""
        await self._client.get_collections()

    async def close(self) -> None:
        """Close the underlying client connection if owned."""
        if getattr(self, "_owned_client", False) and self._client is not None:
            await self._client.close()

    async def init_collection(self) -> None:
        """Create the collection if it does not exist, and validate vector dimensionality."""
        try:
            if not await self._client.collection_exists(self.collection_name):
                try:
                    await self._client.create_collection(
                        collection_name=self.collection_name,
                        vectors_config=VectorParams(
                            size=self.dimension,
                            distance=_QDRANT_DISTANCE[self.distance],
                        ),
                    )
                except UnexpectedResponse as exc:
                    # Another process created it since the check (several workers starting on
                    # an empty Qdrant). It is validated below like any existing collection.
                    if exc.status_code != 409:
                        raise
                else:
                    await self._ensure_payload_indexes()
                    self._initialized = True
                    return

            info = await self._client.get_collection(self.collection_name)
            vectors_config = info.config.params.vectors
            existing_size: int | None = None
            existing_distance: Any = None
            if isinstance(vectors_config, VectorParams):
                existing_size = vectors_config.size
                existing_distance = vectors_config.distance
            elif hasattr(vectors_config, "size"):
                existing_size = vectors_config.size  # type: ignore[union-attr]
                existing_distance = getattr(vectors_config, "distance", None)

            if existing_size is not None and existing_size != self.dimension:
                raise VectorDimensionMismatchError(
                    f"Qdrant collection '{self.collection_name}' has vector dimension "
                    f"{existing_size}, which does not match configured dimension {self.dimension}."
                )
            if (
                isinstance(existing_distance, Distance)
                and existing_distance != _QDRANT_DISTANCE[self.distance]
            ):
                raise VectorDistanceMismatchError(
                    f"Qdrant collection '{self.collection_name}' uses distance "
                    f"{existing_distance.value}, which does not match configured distance "
                    f"{self.distance.value}."
                )
            await self._ensure_payload_indexes()
            self._initialized = True
        except (VectorDimensionMismatchError, VectorDistanceMismatchError):
            raise
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Failed to connect to Qdrant: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(
                exc, f"Failed to initialize Qdrant collection '{self.collection_name}': {exc}"
            ) from exc

    def _failure(self, exc: Exception, message: str) -> VectorStoreError:
        """Error to raise for a failed request, by whether the request itself is at fault.

        Missing collection, rejected key, throttling and server errors hit every request
        alike. As connection errors they make the workers wait and redeliver instead of
        dead-lettering healthy events (and the API answer 503).
        """
        if isinstance(exc, UnexpectedResponse) and exc.status_code is not None:
            if exc.status_code == 404:
                # The collection vanished (storage lost, instance replaced): create it again
                # before the next request. 'ragforge reconcile' restores its points.
                self._initialized = False
            if exc.status_code in _UNAVAILABLE_STATUS or exc.status_code >= 500:
                return VectorStoreConnectionError(message)
        return VectorStoreError(message)

    async def _ensure_initialized(self) -> None:
        """Lazy initialization hook to guarantee collection is ready before operations."""
        if not self._initialized:
            await self.init_collection()

    async def upsert(self, chunks: Sequence[Chunk]) -> None:
        """Store or update chunks along with their vector representations and provenance."""
        await self._ensure_initialized()
        if not chunks:
            return

        points: list[PointStruct] = []
        for chunk in chunks:
            if chunk.dense_vector is None:
                raise VectorStoreError(f"Cannot upsert Chunk {chunk.id}: 'dense_vector' is None.")

            if len(chunk.dense_vector) != self.dimension:
                raise VectorDimensionMismatchError(
                    f"Cannot upsert Chunk {chunk.id}: vector dimension {len(chunk.dense_vector)} "
                    f"does not match configured dimension {self.dimension}."
                )

            payload = {
                "chunk_id": str(chunk.id),
                "document_id": str(chunk.document_id),
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "content_hash": chunk.content_hash,
                "token_count": chunk.token_count,
                "page_number": chunk.metadata.page_number,
                "section_header": chunk.metadata.section_header,
                "start_char_idx": chunk.metadata.start_char_idx,
                "end_char_idx": chunk.metadata.end_char_idx,
                "extra": chunk.metadata.extra,
            }

            points.append(
                PointStruct(
                    id=str(chunk.id),
                    vector=chunk.dense_vector,
                    payload=payload,
                )
            )

        try:
            await self._client.upsert(
                collection_name=self.collection_name,
                points=points,
            )
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error while upserting points to Qdrant: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(exc, f"Failed to upsert points to Qdrant: {exc}") from exc

    def _build_filter(
        self,
        filters: dict[str, Any] | None,
        scope: TenantScope | None = None,
    ) -> Filter:
        """Build a Qdrant filter: mandatory partition conditions AND caller filters."""
        conditions: list[Condition] = scope_conditions(scope)
        for key, val in (filters or {}).items():
            if key in PARTITION_PAYLOAD_KEYS:
                raise VectorStoreError(
                    f"Filter key '{key}' is reserved for tenant scoping and cannot be "
                    "supplied as a search filter."
                )
            if key in (
                "document_id",
                "chunk_id",
                "chunk_index",
                "content_hash",
                "token_count",
                "section_header",
                "page_number",
                "start_char_idx",
                "end_char_idx",
            ):
                field_key = key
            elif key.startswith("extra."):
                field_key = key
            else:
                field_key = f"extra.{key}"

            match_val = str(val) if isinstance(val, UUID) else val
            conditions.append(
                FieldCondition(
                    key=field_key,
                    match=MatchValue(value=match_val),
                )
            )
        return Filter(must=conditions)

    async def search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
        *,
        scope: TenantScope | None = None,
        with_vectors: bool = False,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k nearest chunks within ``scope`` (legacy partition when None)."""
        await self._ensure_initialized()

        if not query_vector:
            raise VectorStoreError("Query vector cannot be empty.")

        if len(query_vector) != self.dimension:
            raise VectorDimensionMismatchError(
                f"Query vector dimension {len(query_vector)} does not match "
                f"store dimension {self.dimension}."
            )

        if top_k <= 0:
            raise VectorStoreError(f"top_k must be a positive integer, got {top_k}.")

        # Always non-empty: there is deliberately no code path issuing an unfiltered query.
        qdrant_filter = self._build_filter(filters, scope)

        try:
            response = await self._client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k,
                query_filter=qdrant_filter,
                with_payload=True,
                with_vectors=with_vectors,
            )
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error while searching Qdrant collection: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(exc, f"Failed to execute search on Qdrant: {exc}") from exc

        results: list[RetrievedChunk] = []
        for rank, point in enumerate(response.points, start=1):
            payload = point.payload or {}
            vector_data: list[float] | None = None
            if point.vector is not None and isinstance(point.vector, list):
                vector_data = [float(x) for x in point.vector if isinstance(x, (int, float))]

            chunk = Chunk(
                id=UUID(str(payload.get("chunk_id", point.id))),
                document_id=UUID(str(payload["document_id"])),
                chunk_index=int(payload.get("chunk_index", 0)),
                content=str(payload.get("content", "")),
                token_count=int(payload.get("token_count", 0)),
                content_hash=str(payload.get("content_hash", "")),
                metadata=ChunkMetadata(
                    page_number=payload.get("page_number"),
                    section_header=payload.get("section_header"),
                    start_char_idx=payload.get("start_char_idx"),
                    end_char_idx=payload.get("end_char_idx"),
                    extra=payload.get("extra", {}),
                ),
                dense_vector=vector_data,
            )

            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=float(point.score),
                    retrieval_type="dense",
                    rank=rank,
                )
            )

        return results

    def _record_to_chunk(self, record: Any) -> Chunk:
        """Convert a Qdrant Record instance to a domain Chunk model."""
        payload = record.payload or {}
        vector_data: list[float] | None = None
        if record.vector is not None and isinstance(record.vector, list):
            vector_data = [float(x) for x in record.vector if isinstance(x, (int, float))]

        return Chunk(
            id=UUID(str(payload.get("chunk_id", record.id))),
            document_id=UUID(str(payload["document_id"])),
            chunk_index=int(payload.get("chunk_index", 0)),
            content=str(payload.get("content", "")),
            token_count=int(payload.get("token_count", 0)),
            content_hash=str(payload.get("content_hash", "")),
            metadata=ChunkMetadata(
                page_number=payload.get("page_number"),
                section_header=payload.get("section_header"),
                start_char_idx=payload.get("start_char_idx"),
                end_char_idx=payload.get("end_char_idx"),
                extra=payload.get("extra", {}),
            ),
            dense_vector=vector_data,
        )

    async def get(self, chunk_id: UUID) -> Chunk | None:
        """Retrieve a single Chunk by its UUID."""
        await self._ensure_initialized()
        try:
            records = await self._client.retrieve(
                collection_name=self.collection_name,
                ids=[str(chunk_id)],
                with_payload=True,
                with_vectors=True,
            )
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error retrieving point from Qdrant: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(exc, f"Failed to retrieve point from Qdrant: {exc}") from exc

        if not records or (records[0].payload or {}).get("tenant_id") is not None:
            # Legacy point API: tenant-scoped points are never readable by bare ID.
            return None
        return self._record_to_chunk(records[0])

    async def get_by_document_id(
        self,
        document_id: UUID,
        *,
        tenant_id: UUID | None = None,
        collection_id: UUID | None = None,
    ) -> list[Chunk]:
        """Retrieve all chunks of a document (with vectors) within one partition.

        Without ``tenant_id``/``collection_id`` only the legacy single-tenant partition is
        searched. Tenant points (all generations) require both identifiers; document ids
        alone never cross a tenant boundary.
        """
        if (tenant_id is None) != (collection_id is None):
            raise VectorStoreError("tenant_id and collection_id must be provided together.")
        partition = (
            collection_partition_conditions(tenant_id, collection_id)
            if tenant_id is not None and collection_id is not None
            else scope_conditions(None)
        )
        await self._ensure_initialized()
        chunks: list[Chunk] = []
        offset: int | str | UUID | None = None
        try:
            while True:
                records, next_offset = await self._client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=Filter(
                        must=[
                            *partition,
                            FieldCondition(
                                key="document_id",
                                match=MatchValue(value=str(document_id)),
                            ),
                        ]
                    ),
                    with_payload=True,
                    with_vectors=True,
                    limit=100,
                    offset=offset,
                )
                for record in records:
                    chunks.append(self._record_to_chunk(record))
                if next_offset is None or not records:
                    break
                offset = next_offset
            return chunks
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error retrieving chunks for document {document_id} from Qdrant: "
                f"{_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(
                exc, f"Failed to retrieve chunks for document {document_id} from Qdrant: {exc}"
            ) from exc

    async def delete_by_chunk_id(self, chunk_id: UUID) -> bool:
        """Delete a single chunk by its ID. Returns True if deleted, False if not found."""
        await self._ensure_initialized()
        existing = await self.get(chunk_id)
        if existing is None:
            return False

        try:
            await self._client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(
                    must=[*scope_conditions(None), HasIdCondition(has_id=[str(chunk_id)])]
                ),
            )
            return True
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error deleting point from Qdrant: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(exc, f"Failed to delete point from Qdrant: {exc}") from exc

    async def delete_by_document_id(self, document_id: UUID) -> None:
        """Delete all chunks associated with a document ID."""
        await self._ensure_initialized()
        try:
            await self._client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(
                    must=[
                        *scope_conditions(None),
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=str(document_id)),
                        ),
                    ]
                ),
            )
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error deleting by document_id in Qdrant: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(exc, f"Failed to delete by document_id in Qdrant: {exc}") from exc

    async def clear(self) -> None:
        """Clear the legacy single-tenant partition without touching tenant-scoped points.

        The collection may be shared with distributed tenant indexing; a legacy reset must
        never wipe other tenants' vectors.
        """
        await self._ensure_initialized()
        try:
            await self._client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(must=scope_conditions(None)),
            )
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error clearing Qdrant collection: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(exc, f"Failed to clear Qdrant collection: {exc}") from exc

    async def count(self) -> int:
        """Return the count of points in the collection."""
        await self._ensure_initialized()
        try:
            res = await self._client.count(collection_name=self.collection_name)
            return res.count
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error counting points in Qdrant: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(exc, f"Failed to count points in Qdrant: {exc}") from exc

    async def upsert_version_points(
        self,
        chunks: Sequence[StoredChunkRecord],
        vectors: Sequence[Sequence[float]],
        *,
        batch_size: int = 64,
    ) -> list[UUID]:
        """Upsert generation-scoped StoredChunkRecords with deterministic point IDs."""
        await self._ensure_initialized()
        if len(chunks) != len(vectors):
            raise VectorStoreError(
                f"Mismatched chunk count ({len(chunks)}) and vector count ({len(vectors)})."
            )
        if not chunks:
            return []

        points: list[PointStruct] = []
        point_ids: list[UUID] = []
        for chunk, raw_vec in zip(chunks, vectors, strict=True):
            vec = [float(x) for x in raw_vec]
            if len(vec) != self.dimension:
                raise VectorDimensionMismatchError(
                    f"Cannot upsert Chunk {chunk.id}: vector dimension {len(vec)} "
                    f"does not match configured dimension {self.dimension}."
                )
            pt_id = generate_qdrant_point_id(
                tenant_id=chunk.tenant_id,
                collection_id=chunk.collection_id,
                document_id=chunk.document_id,
                collection_generation=chunk.collection_generation,
                document_generation=chunk.generation,
                chunk_id=chunk.id,
            )
            point_ids.append(pt_id)
            points.append(
                PointStruct(
                    id=str(pt_id),
                    vector=vec,
                    payload={
                        "tenant_id": str(chunk.tenant_id),
                        "collection_id": str(chunk.collection_id),
                        "document_id": str(chunk.document_id),
                        "version_id": str(chunk.version_id),
                        "collection_generation": chunk.collection_generation,
                        "document_generation": chunk.generation,
                        "chunk_id": str(chunk.id),
                        "chunk_index": chunk.chunk_index,
                        "content": chunk.content,
                        "content_hash": chunk.content_hash,
                        "token_count": chunk.token_count,
                        "page_number": chunk.metadata.page_number,
                        "section_header": chunk.metadata.section_header,
                        "start_char_idx": chunk.metadata.start_char_idx,
                        "end_char_idx": chunk.metadata.end_char_idx,
                        "extra": dict(chunk.metadata.extra),
                    },
                )
            )

        try:
            for start in range(0, len(points), max(1, batch_size)):
                await self._client.upsert(
                    collection_name=self.collection_name,
                    points=points[start : start + max(1, batch_size)],
                )
            return point_ids
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error while upserting versioned points to Qdrant: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(exc, f"Failed to upsert versioned points to Qdrant: {exc}") from exc

    async def verify_points_exist(self, point_ids: Sequence[UUID]) -> bool:
        """Verify all specified deterministic point IDs are present in Qdrant."""
        await self._ensure_initialized()
        unique_ids = list(dict.fromkeys(str(pid) for pid in point_ids))
        if not unique_ids:
            return True
        try:
            records = await self._client.retrieve(
                collection_name=self.collection_name,
                ids=unique_ids,
                with_payload=False,
                with_vectors=False,
            )
            return len(records) == len(unique_ids)
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error verifying Qdrant points: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(exc, f"Failed verifying Qdrant points: {exc}") from exc

    async def missing_point_ids(
        self, point_ids: Sequence[UUID], *, batch_size: int = 256
    ) -> list[UUID]:
        """Return the given point ids that do NOT exist in this index (input order)."""
        await self._ensure_initialized()
        unique_ids = list(dict.fromkeys(point_ids))
        present: set[str] = set()
        try:
            for start in range(0, len(unique_ids), max(1, batch_size)):
                batch = [str(pid) for pid in unique_ids[start : start + max(1, batch_size)]]
                records = await self._client.retrieve(
                    collection_name=self.collection_name,
                    ids=batch,
                    with_payload=False,
                    with_vectors=False,
                )
                present.update(str(rec.id) for rec in records)
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error verifying Qdrant points: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(exc, f"Failed verifying Qdrant points: {exc}") from exc
        return [pid for pid in unique_ids if str(pid) not in present]

    async def point_vectors(self, point_ids: Sequence[UUID]) -> dict[UUID, list[float]]:
        """Stored dense vectors of the given points (absent points are omitted)."""
        await self._ensure_initialized()
        try:
            records = await self._client.retrieve(
                collection_name=self.collection_name,
                ids=[str(pid) for pid in dict.fromkeys(point_ids)],
                with_payload=False,
                with_vectors=True,
            )
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error reading Qdrant vectors: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(exc, f"Failed reading Qdrant vectors: {exc}") from exc
        vectors: dict[UUID, list[float]] = {}
        for rec in records:
            raw = rec.vector
            if isinstance(raw, list) and all(isinstance(x, int | float) for x in raw):
                vectors[UUID(str(rec.id))] = [float(x) for x in raw if isinstance(x, int | float)]
        return vectors

    async def delete_generation_points(
        self,
        *,
        tenant_id: UUID,
        collection_id: UUID,
        collection_generation: int,
    ) -> None:
        """Delete every point of exactly one tenant collection generation (idempotent)."""
        await self._ensure_initialized()
        try:
            await self._client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(
                    must=[
                        *collection_partition_conditions(tenant_id, collection_id),
                        FieldCondition(
                            key="collection_generation",
                            match=MatchValue(value=collection_generation),
                        ),
                    ]
                ),
            )
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error deleting a collection generation in Qdrant: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(
                exc, f"Failed deleting a collection generation in Qdrant: {exc}"
            ) from exc

    async def count_points(
        self,
        *,
        tenant_id: UUID | None = None,
        collection_id: UUID | None = None,
        collection_generation: int | None = None,
    ) -> int:
        """Exact point count, optionally restricted to a tenant collection (generation)."""
        await self._ensure_initialized()
        must: list[Condition] = []
        if tenant_id is not None:
            must.append(FieldCondition(key="tenant_id", match=MatchValue(value=str(tenant_id))))
        if collection_id is not None:
            must.append(
                FieldCondition(key="collection_id", match=MatchValue(value=str(collection_id)))
            )
        if collection_generation is not None:
            must.append(
                FieldCondition(
                    key="collection_generation", match=MatchValue(value=collection_generation)
                )
            )
        try:
            res = await self._client.count(
                collection_name=self.collection_name,
                count_filter=Filter(must=must) if must else None,
                exact=True,
            )
            return int(res.count)
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error counting points in Qdrant: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(exc, f"Failed to count points in Qdrant: {exc}") from exc

    async def drop_collection(self) -> bool:
        """Delete the whole Qdrant collection. Returns False if it did not exist."""
        try:
            if not await self._client.collection_exists(self.collection_name):
                return False
            await self._client.delete_collection(self.collection_name)
            self._initialized = False
            return True
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error deleting Qdrant collection: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(exc, f"Failed to delete Qdrant collection: {exc}") from exc

    async def delete_stale_document_generations(
        self,
        *,
        tenant_id: UUID,
        collection_id: UUID,
        document_id: UUID,
        collection_generation: int,
        min_active_document_generation: int,
    ) -> None:
        """Delete only points strictly older than min_active_document_generation."""
        await self._ensure_initialized()
        try:
            await self._client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(key="tenant_id", match=MatchValue(value=str(tenant_id))),
                        FieldCondition(
                            key="collection_id", match=MatchValue(value=str(collection_id))
                        ),
                        FieldCondition(key="document_id", match=MatchValue(value=str(document_id))),
                        FieldCondition(
                            key="collection_generation",
                            match=MatchValue(value=collection_generation),
                        ),
                        FieldCondition(
                            key="document_generation",
                            range=Range(lt=min_active_document_generation),
                        ),
                    ]
                ),
            )
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error deleting stale document generations in Qdrant: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(
                exc, f"Failed deleting stale document generations in Qdrant: {exc}"
            ) from exc

    async def delete_stale_collection_generations(
        self,
        *,
        tenant_id: UUID,
        collection_id: UUID,
        active_collection_generation: int,
    ) -> None:
        """Delete points belonging to collection epochs older than active_collection_generation."""
        await self._ensure_initialized()
        try:
            await self._client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(key="tenant_id", match=MatchValue(value=str(tenant_id))),
                        FieldCondition(
                            key="collection_id", match=MatchValue(value=str(collection_id))
                        ),
                        FieldCondition(
                            key="collection_generation",
                            range=Range(lt=active_collection_generation),
                        ),
                    ]
                ),
            )
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error deleting stale collection generations in Qdrant: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(
                exc, f"Failed deleting stale collection generations in Qdrant: {exc}"
            ) from exc

    async def delete_document_points(
        self,
        *,
        tenant_id: UUID,
        collection_id: UUID,
        document_id: UUID,
        max_document_generation: int | None = None,
    ) -> None:
        """Delete document points strictly scoped by tenant_id and collection_id."""
        await self._ensure_initialized()
        must_conditions: list[Condition] = [
            FieldCondition(key="tenant_id", match=MatchValue(value=str(tenant_id))),
            FieldCondition(key="collection_id", match=MatchValue(value=str(collection_id))),
            FieldCondition(key="document_id", match=MatchValue(value=str(document_id))),
        ]
        if max_document_generation is not None:
            must_conditions.append(
                FieldCondition(
                    key="document_generation",
                    range=Range(lte=max_document_generation),
                )
            )
        try:
            await self._client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(must=must_conditions),
            )
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error deleting tenant document points in Qdrant: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(
                exc, f"Failed deleting tenant document points in Qdrant: {exc}"
            ) from exc

    async def delete_point_ids(self, point_ids: Sequence[UUID]) -> None:
        """Delete explicit Qdrant point IDs (used for stale/orphaned reconciliation repair)."""
        await self._ensure_initialized()
        unique_ids: list[int | str | UUID] = list(dict.fromkeys(str(pid) for pid in point_ids))
        if not unique_ids:
            return
        try:
            # In batches: Qdrant refuses request bodies over 32 MB (some 800,000 IDs).
            for start in range(0, len(unique_ids), 10_000):
                await self._client.delete(
                    collection_name=self.collection_name,
                    points_selector=PointIdsList(points=unique_ids[start : start + 10_000]),
                )
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error deleting Qdrant point IDs: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(exc, f"Failed deleting Qdrant point IDs: {exc}") from exc

    async def list_point_identities(
        self,
        *,
        tenant_id: UUID | None = None,
        collection_id: UUID | None = None,
        batch_size: int = 100,
        identity_only: bool = False,
    ) -> list[tuple[UUID, dict[str, Any]]]:
        """Scroll point IDs and payloads without dense vectors for reconciliation.

        ``identity_only`` leaves out the chunk text, which dominates the transfer and the
        memory needed for a large collection.
        """
        await self._ensure_initialized()
        must_conditions: list[Condition] = []
        if tenant_id is not None:
            must_conditions.append(
                FieldCondition(key="tenant_id", match=MatchValue(value=str(tenant_id)))
            )
        if collection_id is not None:
            must_conditions.append(
                FieldCondition(key="collection_id", match=MatchValue(value=str(collection_id)))
            )
        scroll_filter = Filter(must=must_conditions) if must_conditions else None
        identities: list[tuple[UUID, dict[str, Any]]] = []
        offset: int | str | UUID | None = None
        try:
            while True:
                records, next_offset = await self._client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=scroll_filter,
                    with_payload=list(_IDENTITY_PAYLOAD_KEYS) if identity_only else True,
                    with_vectors=False,
                    limit=max(1, batch_size),
                    offset=offset,
                )
                for rec in records:
                    identities.append((UUID(str(rec.id)), dict(rec.payload or {})))
                if next_offset is None or not records:
                    break
                offset = next_offset
            return identities
        except (ResponseHandlingException, ConnectionError, OSError) as exc:
            raise VectorStoreConnectionError(
                f"Connection error scrolling Qdrant point identities: {_reason(exc)}"
            ) from exc
        except Exception as exc:
            raise self._failure(exc, f"Failed scrolling Qdrant point identities: {exc}") from exc

    async def search_tenant_generation(
        self,
        query_vector: list[float],
        *,
        tenant_id: UUID,
        collection_id: UUID,
        collection_generation: int,
        top_k: int = 10,
        extra_filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Execute tenant-, collection-, and epoch-isolated dense retrieval without vectors.

        Thin compatibility wrapper over ``search(scope=...)``. Results are partition-safe but
        NOT generation-authoritative (staged/superseded document generations may appear);
        serve tenant traffic through ``RetrievalService`` which validates against PostgreSQL.
        """
        return await self.search(
            query_vector=query_vector,
            top_k=top_k,
            filters=extra_filters,
            scope=TenantScope(
                tenant_id=tenant_id,
                collection_id=collection_id,
                collection_generation=collection_generation,
                vector_dimension=self.dimension,
            ),
            with_vectors=False,
        )
