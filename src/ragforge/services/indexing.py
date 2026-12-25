import hashlib
import json
import logging
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import UUID

from ragforge.adapters.chunkers import DeterministicChunker, StructureChunker
from ragforge.adapters.loaders import (
    DOCUMENT_IDENTITY_VERSION,
    ExtractedFileLoader,
    MarkdownDocumentLoader,
    TextDocumentLoader,
    canonicalize_source_path,
    is_path_within_scope,
)
from ragforge.adapters.state import InMemoryIndexStateStore
from ragforge.domain.enums import IndexingStatus
from ragforge.domain.exceptions import (
    CorruptPersistenceError,
    DocumentNotFoundError,
    EmptyDocumentError,
    IngestionError,
    PersistenceError,
)
from ragforge.domain.models import (
    Chunk,
    Document,
    DocumentIndexingResult,
    DocumentIndexRecord,
    IndexingResult,
)
from ragforge.ports.chunkers import BaseChunker
from ragforge.ports.embeddings import BaseEmbeddingProvider
from ragforge.ports.lexical import BaseLexicalIndex
from ragforge.ports.loaders import BaseDocumentLoader
from ragforge.ports.state import BaseIndexStateStore
from ragforge.ports.vector_store import BaseVectorStore

logger = logging.getLogger(__name__)

DEFAULT_SUPPORTED_EXTENSIONS = {".txt", ".text", ".md", ".markdown"}


def _is_resolved_within_scope(candidate: str | Path, root: str | Path) -> bool:
    """Delegate scope checking to canonical loader path policy."""
    return is_path_within_scope(candidate, root)


def _is_json_native(value: Any) -> bool:
    """Return True iff value contains only deterministic JSON-native primitives/containers."""
    if value is None or isinstance(value, (bool, str, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, (list, tuple)):
        return all(_is_json_native(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _is_json_native(v) for k, v in value.items())
    return False


def discover_documents(
    path: str | Path,
    supported_extensions: set[str] | None = None,
) -> list[Path]:
    """Recursively discover supported document files under a given path.

    Internal directory and file symlinks pointing within the target directory are
    safely traversed with inode cycle detection; symlinks resolving outside the root
    and broken symlinks are skipped, and OS/permission errors surface as IngestionError.

    Args:
        path: Path to a file or directory.
        supported_extensions: Optional set of allowed lowercase file extensions.
            Defaults to {'.txt', '.text', '.md', '.markdown'}.

    Returns:
        Deterministically sorted list of unique, resolved Path objects.

    Raises:
        DocumentNotFoundError: If the supplied path does not exist.
        IngestionError: If top-level access or directory traversal hits OS/permission errors.
    """
    raw_path = Path(path)
    try:
        target = raw_path.resolve()
        target_stat = os.stat(target)
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise DocumentNotFoundError(f"Indexing target path does not exist: {raw_path}") from exc
    except OSError as exc:
        raise IngestionError(f"Cannot access indexing target path '{raw_path}': {exc}") from exc

    extensions = (
        {ext.lower() for ext in supported_extensions}
        if supported_extensions is not None
        else DEFAULT_SUPPORTED_EXTENSIONS
    )

    if target.is_file():
        if target.suffix.lower() in extensions:
            return [target]
        return []

    if not target.is_dir():
        raise IngestionError(f"Indexing target path is neither file nor directory: {target}")

    discovered: list[Path] = []
    seen_dirs: set[tuple[int, int]] = {(target_stat.st_dev, target_stat.st_ino)}
    walk_errors: list[OSError] = []

    def _on_walk_error(exc: OSError) -> None:
        walk_errors.append(exc)

    for current_dir, dirnames, filenames in os.walk(
        target,
        followlinks=True,
        onerror=_on_walk_error,
    ):
        next_dirs: list[str] = []
        for dname in sorted(dirnames):
            dpath = Path(current_dir) / dname
            try:
                resolved_dir = dpath.resolve()
            except OSError as exc:
                walk_errors.append(exc)
                continue

            if not _is_resolved_within_scope(resolved_dir, target):
                logger.warning(
                    "Skipping directory symlink escaping indexing root '%s': %s -> %s",
                    target,
                    dpath,
                    resolved_dir,
                )
                continue

            try:
                dstat = os.stat(resolved_dir)
            except FileNotFoundError:
                logger.warning("Skipping broken directory symlink during discovery: %s", dpath)
                continue
            except OSError as exc:
                walk_errors.append(exc)
                continue

            dir_identity = (dstat.st_dev, dstat.st_ino)
            if dir_identity in seen_dirs:
                logger.warning("Skipping cyclic directory reference during discovery: %s", dpath)
                continue
            seen_dirs.add(dir_identity)
            next_dirs.append(dname)

        dirnames[:] = next_dirs

        for fname in sorted(filenames):
            fpath = Path(current_dir) / fname
            try:
                resolved_file = fpath.resolve()
            except OSError as exc:
                walk_errors.append(exc)
                continue

            if not _is_resolved_within_scope(resolved_file, target):
                logger.warning(
                    "Skipping file or symlink outside indexing root '%s': %s -> %s",
                    target,
                    fpath,
                    resolved_file,
                )
                continue

            try:
                is_file = resolved_file.is_file()
            except OSError as exc:
                walk_errors.append(exc)
                continue

            if not is_file:
                if fpath.is_symlink():
                    logger.warning("Skipping broken file symlink during discovery: %s", fpath)
                continue

            if resolved_file.suffix.lower() in extensions:
                discovered.append(resolved_file)

    if walk_errors:
        raise IngestionError(
            f"Directory enumeration failed under '{target}': {walk_errors[0]}"
        ) from walk_errors[0]

    unique_paths = list(dict.fromkeys(discovered))
    unique_paths.sort(key=lambda p: p.as_posix())
    return unique_paths


JOURNAL_SCHEMA_VERSION = 1


@dataclass
class _PreparedDoc:
    path_str: str
    doc: Document
    chunks: list[Chunk]
    is_update: bool
    old_document_id: UUID | None
    content_hash: str
    indexing_fingerprint: str | None = None
    previous_state_key: str | None = None
    previous_state_record: DocumentIndexRecord | None = None
    existing_vector_chunks: list[Chunk] = field(default_factory=list)
    existing_lexical_chunks: list[Chunk] = field(default_factory=list)


@dataclass
class _DocCleanupItem:
    docs: list[_PreparedDoc]
    delete_vector_document_ids: list[str] = field(default_factory=list)
    delete_lexical_document_ids: list[str] = field(default_factory=list)
    delete_vector_chunk_ids: list[str] = field(default_factory=list)
    delete_lexical_chunk_ids: list[str] = field(default_factory=list)
    any_deleted: bool = False

    def is_empty(self) -> bool:
        return (
            not self.delete_vector_document_ids
            and not self.delete_lexical_document_ids
            and not self.delete_vector_chunk_ids
            and not self.delete_lexical_chunk_ids
        )


class IndexingService:
    """Production document indexing pipeline orchestrator.

    Coordinates document discovery, loading, chunking, content hashing,
    incremental change detection, batch embedding generation, stale chunk cleanup,
    and vector store upserting.
    """

    def __init__(
        self,
        embedding_provider: BaseEmbeddingProvider,
        vector_store: BaseVectorStore,
        chunker: BaseChunker | None = None,
        loaders: dict[str, BaseDocumentLoader] | None = None,
        state_store: BaseIndexStateStore | None = None,
        batch_size: int = 32,
        lexical_index: BaseLexicalIndex | None = None,
        collection_name: str | None = None,
        file_loader: ExtractedFileLoader | None = None,
        structure_chunker: BaseChunker | None = None,
    ) -> None:
        """Initialize the indexing service.

        Args:
            embedding_provider: Dense embedding provider adapter.
            vector_store: Target vector store adapter.
            chunker: Chunker adapter (defaults to DeterministicChunker).
            loaders: Mapping of extension to loader adapters.
            state_store: State persistence adapter (defaults to InMemoryIndexStateStore).
            batch_size: Batch size for embedding and upsert operations (must be > 0).
            lexical_index: Optional lexical index adapter for hybrid/BM25 retrieval.
            collection_name: Logical target collection name for fingerprint & prune scoping.
            file_loader: Also index PDF, DOCX and HTML files with this loader.
            structure_chunker: Chunker for them (defaults to StructureChunker).

        Raises:
            ValueError: If batch_size <= 0.
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be greater than 0, got {batch_size}")

        self._embedding_provider = embedding_provider
        self._vector_store = vector_store
        self._chunker = chunker or DeterministicChunker()
        self._file_loader = file_loader
        self._structure_chunker = structure_chunker or StructureChunker()
        self._state_store = state_store or InMemoryIndexStateStore()
        self._batch_size = batch_size
        self._lexical_index = lexical_index
        self._collection_name = (
            collection_name
            if collection_name is not None
            else getattr(vector_store, "collection_name", None)
        )

        if loaders is not None:
            self._loaders = loaders
        else:
            text_loader = TextDocumentLoader()
            md_loader = MarkdownDocumentLoader()
            self._loaders = {
                ".txt": text_loader,
                ".text": text_loader,
                ".md": md_loader,
                ".markdown": md_loader,
            }

    @property
    def supported_extensions(self) -> set[str]:
        """Set of supported lowercase file extensions."""
        extracted = self._file_loader.extensions if self._file_loader is not None else set()
        return set(self._loaders) | extracted

    def _embedding_fingerprint_payload(self) -> dict[str, Any] | None:
        """Extract stable embedding provider metadata, or None if unidentifiable."""
        payload_fn = getattr(self._embedding_provider, "fingerprint_payload", None)
        if callable(payload_fn):
            payload = payload_fn()
            if payload is None or not isinstance(payload, dict):
                return None
            return dict(payload)

        model_name = getattr(self._embedding_provider, "model_name", None)
        if not isinstance(model_name, str) or not model_name.strip():
            return None
        return {
            "provider": (
                f"{type(self._embedding_provider).__module__}."
                f"{type(self._embedding_provider).__qualname__}"
            ),
            "model_name": model_name,
            "dimension": self._embedding_provider.dimension,
        }

    def _chunker_fingerprint_payload(self) -> dict[str, Any] | None:
        """Extract stable chunker metadata, or None if custom/opaque config cannot be verified."""
        payload_fn = getattr(self._chunker, "fingerprint_payload", None)
        if callable(payload_fn):
            raw_payload = payload_fn()
            if raw_payload is None or not isinstance(raw_payload, dict):
                return None
            return dict(raw_payload)
        return None

    def _loaders_fingerprint_payload(self) -> dict[str, Any] | None:
        """Extract stable loader metadata for all configured extensions."""
        loaders_payload: dict[str, Any] = {}
        for ext, loader in sorted(self._loaders.items()):
            payload_fn = getattr(loader, "fingerprint_payload", None)
            if callable(payload_fn):
                loader_fp = payload_fn()
                if loader_fp is None or not isinstance(loader_fp, dict):
                    return None
                loaders_payload[ext] = dict(loader_fp)
            else:
                return None
        return loaders_payload

    def compute_indexing_fingerprint(self) -> str | None:
        """Compute deterministic hash of indexing parameters, or None to disable skip safely."""
        embedding_fp = self._embedding_fingerprint_payload()
        chunker_fp = self._chunker_fingerprint_payload()
        loaders_fp = self._loaders_fingerprint_payload()
        if embedding_fp is None or chunker_fp is None or loaders_fp is None:
            return None

        payload: dict[str, Any] = {
            "identity_version": DOCUMENT_IDENTITY_VERSION,
            "collection_name": self._collection_name,
            "embedding": embedding_fp,
            "chunker": chunker_fp,
            "loaders": loaders_fp,
        }
        if not _is_json_native(payload):
            logger.warning(
                "Component fingerprint_payload() returned non-JSON-native object; "
                "disabling incremental skip for safety."
            )
            return None
        try:
            encoded = json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            logger.warning(
                "Failed deterministic fingerprint serialization (%s); disabling skip.",
                exc,
            )
            return None
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _file_fingerprint(self, text_fingerprint: str | None) -> str | None:
        """Fingerprint of extracted files.

        Kept apart from that of text files, which would otherwise all be indexed again as
        soon as extraction is added or changed.
        """
        chunker = self._structure_chunker.fingerprint_payload()
        if text_fingerprint is None or chunker is None or self._file_loader is None:
            return None
        payload = [text_fingerprint, chunker, self._file_loader.fingerprint_payload()]
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    @staticmethod
    def _probe_path_exists(tracked_path: str) -> bool:
        """Return True if path exists, False if absent, or raise on OS/permission error."""
        try:
            os.stat(tracked_path)
            return True
        except (FileNotFoundError, NotADirectoryError):
            return False
        except OSError as exc:
            raise IngestionError(
                f"Cannot safely verify existence of '{tracked_path}': {exc}"
            ) from exc

    async def index_path(
        self,
        path: str | Path,
        force: bool = False,
        prune_missing: bool = False,
        **kwargs: Any,
    ) -> IndexingResult:
        """Discover and index documents from a directory or single file path.

        Args:
            path: Path to single document file or directory to crawl recursively.
            force: If True, bypass unchanged-content skip checks and reindex documents.
            prune_missing: Opt-in flag to delete stale records missing under a directory target.
            **kwargs: Extra parameters passed to index_files.

        Returns:
            Structured IndexingResult report.
        """
        files = discover_documents(path, supported_extensions=self.supported_extensions)
        target = Path(path).resolve()
        if prune_missing and target.is_file():
            raise ValueError(
                "prune_missing=True is only supported for directory indexing targets, "
                f"not single file: {target}"
            )

        result = await self.index_files(files, force=force, **kwargs)

        if target.is_dir():
            if not result.is_success:
                logger.warning(
                    "Skipping stale-document pruning under '%s' because %d document(s) failed.",
                    target,
                    result.failed_documents,
                )
                return result

            all_records = await self._state_store.get_all()
            stale_records: list[tuple[str, DocumentIndexRecord]] = []
            for tracked_path, rec in sorted(all_records.items(), key=lambda kv: kv[0]):
                if not self._is_within_scope(tracked_path, target):
                    continue
                if not self._record_matches_collection(rec):
                    continue
                try:
                    exists = self._probe_path_exists(tracked_path)
                except IngestionError as exc:
                    if prune_missing:
                        raise
                    logger.warning("%s (skipping stale check)", exc)
                    continue
                if not exists:
                    stale_records.append((tracked_path, rec))

            stale_paths = [tracked_path for tracked_path, _ in stale_records]
            pruned_count = 0
            if prune_missing and stale_records:
                for tracked_path, rec in stale_records:
                    deleted = await self.delete_document(tracked_path)
                    if deleted:
                        pruned_count += 1
                        result.documents.append(
                            DocumentIndexingResult(
                                file_path=tracked_path,
                                document_id=rec.document_id,
                                status=IndexingStatus.PRUNED,
                            )
                        )
                        logger.info(
                            "Pruned missing source document: %s (id: %s)",
                            tracked_path,
                            rec.document_id,
                        )
            elif stale_paths:
                logger.info(
                    "Detected %d stale tracked document(s) missing under %s "
                    "(pass prune_missing=True or --prune to remove).",
                    len(stale_paths),
                    target,
                )

            result = result.model_copy(
                update={
                    "pruned_documents": pruned_count,
                    "stale_documents": stale_paths,
                }
            )

        return result

    async def index_document(
        self,
        path: str | Path,
        force: bool = False,
        **kwargs: Any,
    ) -> DocumentIndexingResult:
        """Index a single document file.

        Args:
            path: Path to the document.
            force: If True, bypass unchanged-content skip checks and reindex document.
            **kwargs: Extra parameters.

        Returns:
            DocumentIndexingResult for the single document.
        """
        result = await self.index_files([path], force=force, **kwargs)
        if result.documents:
            return result.documents[0]
        return DocumentIndexingResult(
            file_path=str(Path(path).resolve()),
            status=IndexingStatus.FAILED,
            error="No indexing result produced for document.",
        )

    async def index_files(
        self,
        paths: Sequence[str | Path],
        force: bool = False,
        **kwargs: Any,
    ) -> IndexingResult:
        """Execute incremental indexing over a sequence of document file paths.

        Args:
            paths: Sequence of file paths to process.
            force: If True, bypass unchanged-content skip checks and reindex documents.
            **kwargs: Additional parameters.

        Returns:
            Aggregated IndexingResult with full statistics and document outcomes.
        """
        start_time = time.perf_counter()
        logger.info("Indexing started for %d file(s)", len(paths))

        discovered_count = len(paths)
        indexed_count = 0
        updated_count = 0
        skipped_count = 0
        failed_count = 0
        chunks_created_count = 0
        vectors_upserted_count = 0

        doc_results: list[DocumentIndexingResult] = []
        error_messages: list[str] = []
        warning_messages: list[str] = []
        prepared_docs: list[_PreparedDoc] = []

        await self._reconcile_journal()
        text_fingerprint = self.compute_indexing_fingerprint()
        file_fingerprint = self._file_fingerprint(text_fingerprint)
        if text_fingerprint is None:
            logger.info(
                "Indexing fingerprint unavailable for custom/opaque components; "
                "incremental unchanged-file skip is disabled for this run."
            )

        # Phase 1: Single-Read Loading, Change Detection, & Chunking
        for item_path in paths:
            resolved_path = Path(item_path).resolve()
            path_str = str(resolved_path)
            ext = resolved_path.suffix.lower()
            loader = self._loaders.get(ext)
            current_fingerprint, chunker = text_fingerprint, self._chunker
            if (
                loader is None
                and self._file_loader is not None
                and ext in self._file_loader.extensions
            ):
                loader = self._file_loader
                current_fingerprint, chunker = file_fingerprint, self._structure_chunker

            if loader is None:
                err_msg = f"Unsupported file extension '{ext}' for file: {path_str}"
                failed_count += 1
                doc_results.append(
                    DocumentIndexingResult(
                        file_path=path_str,
                        status=IndexingStatus.FAILED,
                        error=err_msg,
                    )
                )
                error_messages.append(err_msg)
                logger.error("Failed to index document %s: %s", path_str, err_msg)
                continue

            # Read file once through the loader to prevent TOCTOU drift between hashing & chunking
            try:
                doc = await loader.load(resolved_path)
            except (DocumentNotFoundError, EmptyDocumentError, IngestionError) as exc:
                err_msg = str(exc)
                failed_count += 1
                doc_results.append(
                    DocumentIndexingResult(
                        file_path=path_str,
                        status=IndexingStatus.FAILED,
                        error=err_msg,
                    )
                )
                error_messages.append(err_msg)
                logger.error("Document failure for %s: %s", path_str, err_msg)
                continue
            except Exception as exc:
                err_msg = f"Unexpected error loading '{path_str}': {exc}"
                failed_count += 1
                doc_results.append(
                    DocumentIndexingResult(
                        file_path=path_str,
                        status=IndexingStatus.FAILED,
                        error=err_msg,
                    )
                )
                error_messages.append(err_msg)
                logger.error("Document failure for %s: %s", path_str, err_msg)
                continue

            raw_text = doc.raw_content or ""
            content_hash = doc.content_hash or hashlib.sha256(raw_text.encode("utf-8")).hexdigest()

            # Incremental change detection via state store + indexing fingerprint
            state_key, existing_record = await self._find_state_record(resolved_path)
            lexical_missing = False
            if self._lexical_index is not None and existing_record is not None:
                has_doc = await self._lexical_index.has_document(existing_record.document_id)
                lexical_missing = not has_doc

            if (
                not force
                and current_fingerprint is not None
                and existing_record is not None
                and existing_record.identity_version == DOCUMENT_IDENTITY_VERSION
                and existing_record.content_hash == content_hash
                and existing_record.indexing_fingerprint == current_fingerprint
                and not lexical_missing
            ):
                skipped_count += 1
                doc_results.append(
                    DocumentIndexingResult(
                        file_path=path_str,
                        document_id=existing_record.document_id,
                        status=IndexingStatus.SKIPPED,
                        chunk_count=existing_record.chunk_count,
                        content_hash=content_hash,
                    )
                )
                logger.info(
                    "Document skipped (unchanged): %s (hash: %s)",
                    path_str,
                    content_hash,
                )
                continue

            is_update = existing_record is not None
            old_doc_id = existing_record.document_id if existing_record is not None else None

            # Chunk loaded document snapshot
            try:
                chunks = list(chunker.chunk(doc))
            except (EmptyDocumentError, IngestionError) as exc:
                err_msg = str(exc)
                failed_count += 1
                doc_results.append(
                    DocumentIndexingResult(
                        file_path=path_str,
                        status=IndexingStatus.FAILED,
                        error=err_msg,
                    )
                )
                error_messages.append(err_msg)
                logger.error("Document failure for %s: %s", path_str, err_msg)
                continue
            except Exception as exc:
                err_msg = f"Unexpected error processing '{path_str}': {exc}"
                failed_count += 1
                doc_results.append(
                    DocumentIndexingResult(
                        file_path=path_str,
                        status=IndexingStatus.FAILED,
                        error=err_msg,
                    )
                )
                error_messages.append(err_msg)
                logger.error("Document failure for %s: %s", path_str, err_msg)
                continue

            prepared_docs.append(
                _PreparedDoc(
                    path_str=path_str,
                    doc=doc,
                    chunks=chunks,
                    is_update=is_update,
                    old_document_id=old_doc_id,
                    content_hash=content_hash,
                    indexing_fingerprint=current_fingerprint,
                    previous_state_key=state_key if existing_record is not None else None,
                    previous_state_record=existing_record,
                )
            )

        # Phase 2: Batch Embedding Generation
        all_chunks: list[Chunk] = [c for p in prepared_docs for c in p.chunks]
        chunks_created_count = len(all_chunks)

        if all_chunks:
            for i in range(0, len(all_chunks), self._batch_size):
                batch_chunks = all_chunks[i : i + self._batch_size]
                texts = [c.content for c in batch_chunks]
                vectors = await self._embedding_provider.embed_texts(texts)
                for chunk, vec in zip(batch_chunks, vectors, strict=True):
                    chunk.dense_vector = vec

        # Snapshot pre-existing chunks for any documents being updated or re-indexed
        for p in prepared_docs:
            if p.is_update and p.old_document_id is not None:
                p.existing_vector_chunks = await self._vector_store.get_by_document_id(
                    p.old_document_id
                )
                if self._lexical_index is not None:
                    p.existing_lexical_chunks = await self._lexical_index.get_by_document_id(
                        p.old_document_id
                    )

        # Phase 3: Vector Store Upsert, Lexical Sync, Durable State Write, & Cleanup
        attempted_vector_chunk_ids: set[UUID] = set()
        attempted_lexical_chunk_ids: set[UUID] = set()
        if all_chunks:
            # 1. Upsert chunks into vector store in batches
            try:
                for i in range(0, len(all_chunks), self._batch_size):
                    batch_chunks = all_chunks[i : i + self._batch_size]
                    attempted_vector_chunk_ids.update(c.id for c in batch_chunks)
                    await self._vector_store.upsert(batch_chunks)
                vectors_upserted_count = len(all_chunks)
            except Exception as vec_exc:
                logger.error(
                    "Vector store upsert failed: %s. Attempting rollback.",
                    vec_exc,
                )
                await self._rollback_prepared_docs(
                    prepared_docs,
                    upserted_vector_chunk_ids=attempted_vector_chunk_ids,
                    upserted_lexical_chunk_ids=set(),
                    rollback_lexical=False,
                )
                raise

            # 2. Upsert chunks into lexical index in batches
            if self._lexical_index is not None:
                try:
                    for i in range(0, len(all_chunks), self._batch_size):
                        batch_chunks = all_chunks[i : i + self._batch_size]
                        attempted_lexical_chunk_ids.update(c.id for c in batch_chunks)
                        await self._lexical_index.index_chunks(batch_chunks)
                except Exception as exc:
                    logger.error(
                        "Lexical indexing failed after vector upsert: %s. Attempting rollback.",
                        exc,
                    )
                    await self._rollback_prepared_docs(
                        prepared_docs,
                        upserted_vector_chunk_ids=attempted_vector_chunk_ids,
                        upserted_lexical_chunk_ids=attempted_lexical_chunk_ids,
                        rollback_lexical=True,
                    )
                    raise

        # 3. Durably persist new state BEFORE deleting old chunks or legacy IDs
        persisted_docs: list[_PreparedDoc] = []
        if prepared_docs:
            try:
                for p in prepared_docs:
                    new_record = DocumentIndexRecord(
                        file_path=p.path_str,
                        document_id=p.doc.id,
                        content_hash=p.content_hash,
                        chunk_count=len(p.chunks),
                        identity_version=DOCUMENT_IDENTITY_VERSION,
                        indexing_fingerprint=p.indexing_fingerprint,
                        collection_name=self._collection_name,
                        metadata={
                            "title": p.doc.title,
                            "source_type": p.doc.source_type,
                            **p.doc.metadata,
                        },
                    )
                    await self._state_store.set(new_record)
                    persisted_docs.append(p)
            except Exception as state_exc:
                logger.error(
                    "State store persistence failed before cleanup: %s. Rolling back stores.",
                    state_exc,
                )
                restored_docs, unrecovered_persisted = await self._restore_state_records(
                    persisted_docs
                )
                rollback_eligible = [p for p in prepared_docs if p not in unrecovered_persisted]
                if rollback_eligible:
                    await self._rollback_prepared_docs(
                        rollback_eligible,
                        upserted_vector_chunk_ids=attempted_vector_chunk_ids,
                        upserted_lexical_chunk_ids=attempted_lexical_chunk_ids,
                        rollback_lexical=(self._lexical_index is not None),
                    )
                if unrecovered_persisted:
                    residual_plan = self._merge_cleanup_items(
                        await self._build_cleanup_items(unrecovered_persisted, warning_messages)
                    )
                    if self._has_pending_cleanup(residual_plan):
                        try:
                            self._write_journal(residual_plan)
                        except Exception as j_exc:
                            logger.error(
                                "Failed to record cleanup journal for persisted docs: %s",
                                j_exc,
                            )
                raise

        # 4. Write pending cleanup journal, execute per-doc cleanup, and clear stale aliases
        if prepared_docs:
            cleanup_items = await self._build_cleanup_items(prepared_docs, warning_messages)
            cleanup_plan = self._merge_cleanup_items(cleanup_items)
            journal_path = self._journal_path()
            wrote_journal = False
            if self._has_pending_cleanup(cleanup_plan):
                wrote_journal = self._write_journal(cleanup_plan)
            try:
                await self._execute_cleanup_items(cleanup_items)
                await self._cleanup_alias_state_keys(prepared_docs)
            except Exception as cleanup_exc:
                logger.error(
                    "Cleanup after state commit failed: %s. Reconciling recoverable state.",
                    cleanup_exc,
                )
                # Only restore state records for docs whose old chunks are untouched!
                # Docs whose old chunks were already deleted stay at new_record.
                untouched_docs: list[_PreparedDoc] = []
                touched_items: list[_DocCleanupItem] = []
                touched_docs: set[int] = set()
                for item in cleanup_items:
                    if item.any_deleted:
                        touched_items.append(item)
                        for d in item.docs:
                            touched_docs.add(id(d))
                for p in persisted_docs:
                    if id(p) not in touched_docs:
                        item_for_p = [it for it in cleanup_items if p in it.docs]
                        if not item_for_p or not any(it.any_deleted for it in item_for_p):
                            untouched_docs.append(p)

                _, failed_restores = await self._restore_state_records(untouched_docs)
                unreverted_docs = {id(d) for d in failed_restores}
                still_committed_items = [
                    it
                    for it in cleanup_items
                    if not it.is_empty()
                    and (it.any_deleted or any(id(d) in unreverted_docs for d in it.docs))
                ]
                remaining_plan = self._merge_cleanup_items(still_committed_items)
                if wrote_journal and journal_path is not None:
                    if self._has_pending_cleanup(remaining_plan):
                        try:
                            self._write_journal_file(journal_path, remaining_plan)
                        except Exception as j_exc:
                            logger.error("Failed updating cleanup journal: %s", j_exc)
                    else:
                        self._remove_journal(journal_path)
                raise
            else:
                if wrote_journal and journal_path is not None:
                    self._remove_journal(journal_path)

        # Phase 4: Reporting
        for p in prepared_docs:
            if p.is_update:
                updated_count += 1
                status = IndexingStatus.UPDATED
                logger.info(
                    "Document updated: %s (id: %s, chunks: %d)",
                    p.path_str,
                    p.doc.id,
                    len(p.chunks),
                )
            else:
                indexed_count += 1
                status = IndexingStatus.INDEXED
                logger.info(
                    "Document indexed: %s (id: %s, chunks: %d)",
                    p.path_str,
                    p.doc.id,
                    len(p.chunks),
                )

            doc_results.append(
                DocumentIndexingResult(
                    file_path=p.path_str,
                    document_id=p.doc.id,
                    status=status,
                    chunk_count=len(p.chunks),
                    content_hash=p.content_hash,
                )
            )

        duration = round(time.perf_counter() - start_time, 4)
        logger.info(
            "Indexing completed: %d indexed, %d updated, %d skipped, %d failed in %.2fs",
            indexed_count,
            updated_count,
            skipped_count,
            failed_count,
            duration,
        )

        return IndexingResult(
            discovered_documents=discovered_count,
            indexed_documents=indexed_count,
            updated_documents=updated_count,
            skipped_documents=skipped_count,
            failed_documents=failed_count,
            chunks_created=chunks_created_count,
            vectors_upserted=vectors_upserted_count,
            duration_seconds=duration,
            documents=doc_results,
            errors=error_messages,
            warnings=warning_messages,
        )

    @staticmethod
    def _is_within_scope(candidate_path: str, scope_dir: Path) -> bool:
        """Return True if candidate_path lives inside scope_dir using canonical path semantics."""
        return is_path_within_scope(candidate_path, scope_dir)

    def _record_matches_collection(self, record: DocumentIndexRecord) -> bool:
        """Return True when a state record belongs to this service's target collection."""
        if self._collection_name is None:
            return record.collection_name is None
        return record.collection_name in (None, self._collection_name)

    @staticmethod
    def _canonical_chunk_source(chunk: Chunk) -> str | None:
        """Extract canonical source path from a chunk's metadata if present."""
        raw_source = chunk.metadata.extra.get("file_path") or chunk.metadata.extra.get("source")
        if not isinstance(raw_source, str) or not raw_source.strip():
            return None
        return canonicalize_source_path(raw_source)

    async def _find_state_record(self, path: str | Path) -> tuple[str, DocumentIndexRecord | None]:
        """Look up a state record by exact resolved path or canonical path fallback."""
        resolved_str = str(Path(path).resolve())
        record = await self._state_store.get(resolved_str)
        if record is not None:
            return resolved_str, record

        target_canon = canonicalize_source_path(resolved_str)
        all_records = await self._state_store.get_all()
        for tracked_path, rec in all_records.items():
            if canonicalize_source_path(tracked_path) == target_canon:
                return tracked_path, rec
        return resolved_str, None

    def _legacy_journal_path(self) -> Path | None:
        """Return legacy single-path journal location when state store is file-backed."""
        file_path = getattr(self._state_store, "file_path", None)
        if file_path is None:
            return None
        return Path(file_path).with_suffix(".journal.json")

    def _journal_path(self) -> Path | None:
        """Return collection-scoped sidecar journal path when state store is file-backed."""
        file_path = getattr(self._state_store, "file_path", None)
        if file_path is None:
            return None
        path_obj = Path(file_path)
        if self._collection_name is None:
            return path_obj.with_name(f"{path_obj.stem}.default.journal.json")
        if not isinstance(self._collection_name, str) or not self._collection_name.strip():
            raise ValueError(
                f"Invalid 'collection_name' {self._collection_name!r} for indexing journal path: "
                "must be a non-empty string or None."
            )
        coll_digest = hashlib.sha256(self._collection_name.encode("utf-8")).hexdigest()[:12]
        return path_obj.with_name(f"{path_obj.stem}.coll_{coll_digest}.journal.json")

    @staticmethod
    def _has_pending_cleanup(cleanup_plan: dict[str, Any]) -> bool:
        """Return True if any cleanup list contains pending delete IDs."""
        return bool(
            cleanup_plan.get("delete_vector_document_ids")
            or cleanup_plan.get("delete_lexical_document_ids")
            or cleanup_plan.get("delete_vector_chunk_ids")
            or cleanup_plan.get("delete_lexical_chunk_ids")
        )

    @staticmethod
    def _validate_uuid_list(raw_val: Any, field_name: str, path: Path) -> list[str]:
        """Validate that raw_val is a list of valid UUID strings."""
        if not isinstance(raw_val, list):
            raise CorruptPersistenceError(
                f"Invalid indexing journal '{path}': '{field_name}' must be a list."
            )
        validated: list[str] = []
        for item in raw_val:
            if not isinstance(item, str):
                raise CorruptPersistenceError(
                    f"Invalid indexing journal '{path}': non-string UUID in '{field_name}'."
                )
            try:
                validated.append(str(UUID(item)))
            except ValueError as exc:
                raise CorruptPersistenceError(
                    f"Invalid indexing journal '{path}': malformed UUID {item!r} in '{field_name}'."
                ) from exc
        return validated

    def _validate_journal_payload(self, raw_text: str, path: Path) -> dict[str, Any]:
        """Parse and validate transaction journal JSON; raise CorruptPersistenceError on issues."""
        if not raw_text.strip():
            raise CorruptPersistenceError(
                f"Empty or truncated indexing journal '{path}'. Original file preserved."
            )
        try:
            data = json.loads(raw_text)
        except Exception as exc:
            raise CorruptPersistenceError(
                f"Corrupt JSON in indexing journal '{path}': {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise CorruptPersistenceError(
                f"Invalid indexing journal '{path}': top-level JSON must be an object."
            )

        raw_version = data.get("version")
        if (
            isinstance(raw_version, bool)
            or not isinstance(raw_version, int)
            or raw_version != JOURNAL_SCHEMA_VERSION
        ):
            raise CorruptPersistenceError(
                f"Invalid or unsupported journal version {raw_version!r} in '{path}'."
            )

        if "collection_name" not in data:
            raise CorruptPersistenceError(
                f"Indexing journal '{path}' lacks required 'collection_name'; "
                "cannot safely replay without guessing target collection."
            )
        coll = data["collection_name"]
        if coll is not None and (not isinstance(coll, str) or not coll.strip()):
            raise CorruptPersistenceError(
                f"Invalid 'collection_name' {coll!r} in indexing journal '{path}'."
            )

        vec_doc_ids = self._validate_uuid_list(
            data.get("delete_vector_document_ids", []),
            "delete_vector_document_ids",
            path,
        )
        lex_doc_ids = self._validate_uuid_list(
            data.get("delete_lexical_document_ids", []),
            "delete_lexical_document_ids",
            path,
        )
        if "delete_document_ids" in data:
            legacy_doc_ids = self._validate_uuid_list(
                data["delete_document_ids"],
                "delete_document_ids",
                path,
            )
            for d_id in legacy_doc_ids:
                if d_id not in vec_doc_ids:
                    vec_doc_ids.append(d_id)
                if d_id not in lex_doc_ids:
                    lex_doc_ids.append(d_id)

        vec_chunk_ids = self._validate_uuid_list(
            data.get("delete_vector_chunk_ids", []),
            "delete_vector_chunk_ids",
            path,
        )
        lex_chunk_ids = self._validate_uuid_list(
            data.get("delete_lexical_chunk_ids", []),
            "delete_lexical_chunk_ids",
            path,
        )

        return {
            "version": JOURNAL_SCHEMA_VERSION,
            "collection_name": coll,
            "delete_vector_document_ids": vec_doc_ids,
            "delete_lexical_document_ids": lex_doc_ids,
            "delete_vector_chunk_ids": vec_chunk_ids,
            "delete_lexical_chunk_ids": lex_chunk_ids,
        }

    def _write_journal_file(self, journal_path: Path, cleanup_plan: dict[str, Any]) -> None:
        """Atomically write validated collection-scoped journal payload with fsync."""
        payload = {
            "version": JOURNAL_SCHEMA_VERSION,
            "collection_name": self._collection_name,
            "delete_vector_document_ids": list(cleanup_plan["delete_vector_document_ids"]),
            "delete_lexical_document_ids": list(cleanup_plan["delete_lexical_document_ids"]),
            "delete_vector_chunk_ids": list(cleanup_plan["delete_vector_chunk_ids"]),
            "delete_lexical_chunk_ids": list(cleanup_plan["delete_lexical_chunk_ids"]),
        }
        journal_path.parent.mkdir(parents=True, exist_ok=True)
        temp_file = NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=journal_path.parent,
            delete=False,
        )
        try:
            temp_file.write(json.dumps(payload, sort_keys=True, separators=(",", ":")))
            temp_file.flush()
            os.fsync(temp_file.fileno())
            temp_file.close()
            os.replace(temp_file.name, journal_path)
        except Exception:
            if not temp_file.closed:
                try:
                    temp_file.close()
                except OSError:
                    pass
            if os.path.exists(temp_file.name):
                try:
                    os.remove(temp_file.name)
                except OSError:
                    pass
            raise

    def _write_journal(self, cleanup_plan: dict[str, Any]) -> bool:
        """Create a new journal file; refuse to overwrite an unreconciled existing journal."""
        journal_path = self._journal_path()
        if journal_path is None or not self._has_pending_cleanup(cleanup_plan):
            return False
        if journal_path.exists():
            raise PersistenceError(
                f"Refusing to overwrite unreconciled transaction journal '{journal_path}'."
            )
        self._write_journal_file(journal_path, cleanup_plan)
        return True

    @staticmethod
    def _remove_journal(journal_path: Path) -> None:
        """Remove settled transaction journal file."""
        if journal_path.exists():
            journal_path.unlink()

    async def _reconcile_journal(self) -> None:
        """Replay pending cleanup from matching collection journals; preserve on failure."""
        candidates: list[Path] = []
        scoped = self._journal_path()
        legacy = self._legacy_journal_path()
        if scoped is not None:
            candidates.append(scoped)
        if legacy is not None and legacy != scoped:
            candidates.append(legacy)

        for journal_path in candidates:
            if not journal_path.exists():
                continue

            raw_text = journal_path.read_text(encoding="utf-8")
            validated = self._validate_journal_payload(raw_text, journal_path)

            if validated["collection_name"] != self._collection_name:
                logger.info(
                    "Preserving journal '%s' owned by another collection (%r != %r).",
                    journal_path,
                    validated["collection_name"],
                    self._collection_name,
                )
                continue

            all_records = await self._state_store.get_all()
            active_doc_ids = {str(rec.document_id) for rec in all_records.values()}
            remaining_plan: dict[str, Any] = {
                "version": JOURNAL_SCHEMA_VERSION,
                "collection_name": self._collection_name,
                "delete_vector_document_ids": [
                    d_id
                    for d_id in validated["delete_vector_document_ids"]
                    if d_id not in active_doc_ids
                ],
                "delete_lexical_document_ids": [
                    d_id
                    for d_id in validated["delete_lexical_document_ids"]
                    if d_id not in active_doc_ids
                ],
                "delete_vector_chunk_ids": list(validated["delete_vector_chunk_ids"]),
                "delete_lexical_chunk_ids": list(validated["delete_lexical_chunk_ids"]),
            }

            try:
                await self._execute_cleanup_plan(remaining_plan)
            except Exception:
                # Preserve uncompleted delete operations atomically for next retry
                if self._has_pending_cleanup(remaining_plan):
                    self._write_journal_file(journal_path, remaining_plan)
                raise

            # Only remove journal once ALL cleanup operations succeeded cleanly
            self._remove_journal(journal_path)

    async def _restore_state_records(
        self, docs: Sequence[_PreparedDoc]
    ) -> tuple[list[_PreparedDoc], list[_PreparedDoc]]:
        """Best-effort restoration of pre-transaction state records; returns (ok, failed)."""
        restored: list[_PreparedDoc] = []
        failed: list[_PreparedDoc] = []
        for p in docs:
            try:
                if p.previous_state_record is not None:
                    await self._state_store.set(p.previous_state_record)
                else:
                    await self._state_store.delete(p.path_str)
                restored.append(p)
            except Exception as exc:
                failed.append(p)
                logger.error("Failed to restore state record for %s: %s", p.path_str, exc)
        return restored, failed

    async def _cleanup_alias_state_keys(self, prepared_docs: Sequence[_PreparedDoc]) -> None:
        """Remove canonical path alias state keys once the normalized key is persisted."""
        for p in prepared_docs:
            if (
                p.previous_state_key is not None
                and p.previous_state_key != p.path_str
                and canonicalize_source_path(p.previous_state_key)
                == canonicalize_source_path(p.path_str)
                and await self._state_store.get(p.path_str) is not None
            ):
                await self._state_store.delete(p.previous_state_key)

    async def _build_cleanup_items(
        self,
        prepared_docs: Sequence[_PreparedDoc],
        warning_messages: list[str],
    ) -> list[_DocCleanupItem]:
        """Compute safe per-document/group cleanup items preserving shared legacy IDs."""
        items: list[_DocCleanupItem] = []

        migrated_docs = [
            p
            for p in prepared_docs
            if p.is_update and p.old_document_id is not None and p.old_document_id != p.doc.id
        ]

        if migrated_docs:
            all_state_records = await self._state_store.get_all()
            migrating_canon_paths = {canonicalize_source_path(p.path_str) for p in prepared_docs}
            migrated_by_old_id: dict[UUID, list[_PreparedDoc]] = {}
            for p in migrated_docs:
                assert p.old_document_id is not None
                migrated_by_old_id.setdefault(p.old_document_id, []).append(p)

            for old_doc_id, docs_for_old_id in migrated_by_old_id.items():
                remaining_state_canon = {
                    canonicalize_source_path(rec.file_path)
                    for rec in all_state_records.values()
                    if rec.document_id == old_doc_id
                    and canonicalize_source_path(rec.file_path) not in migrating_canon_paths
                }
                migrated_sources = {canonicalize_source_path(d.path_str) for d in docs_for_old_id}

                all_old_chunks = [
                    c
                    for d in docs_for_old_id
                    for c in (d.existing_vector_chunks + d.existing_lexical_chunks)
                ]
                foreign_sources = {
                    src
                    for c in all_old_chunks
                    if (src := self._canonical_chunk_source(c)) is not None
                    and src not in migrated_sources
                    and src not in remaining_state_canon
                }

                if not remaining_state_canon and not foreign_sources:
                    items.append(
                        _DocCleanupItem(
                            docs=docs_for_old_id,
                            delete_vector_document_ids=[str(old_doc_id)],
                            delete_lexical_document_ids=(
                                [str(old_doc_id)] if self._lexical_index is not None else []
                            ),
                        )
                    )
                else:
                    if remaining_state_canon:
                        msg = (
                            f"Preserved legacy document ID {old_doc_id} chunks shared with "
                            f"unmigrated source(s): {', '.join(sorted(remaining_state_canon))}."
                        )
                    else:
                        msg = (
                            f"Preserved ambiguous legacy document ID {old_doc_id} chunks with "
                            f"foreign provenance: {', '.join(sorted(foreign_sources))}."
                        )
                    logger.warning(msg)
                    warning_messages.append(msg)

        for p in prepared_docs:
            if p.is_update and p.old_document_id is not None and p.old_document_id == p.doc.id:
                new_chunk_ids = {c.id for c in p.chunks}
                vec_ids = [str(c.id) for c in p.existing_vector_chunks if c.id not in new_chunk_ids]
                lex_ids = (
                    [str(c.id) for c in p.existing_lexical_chunks if c.id not in new_chunk_ids]
                    if self._lexical_index is not None
                    else []
                )
                if vec_ids or lex_ids:
                    items.append(
                        _DocCleanupItem(
                            docs=[p],
                            delete_vector_chunk_ids=vec_ids,
                            delete_lexical_chunk_ids=lex_ids,
                        )
                    )

        return items

    @staticmethod
    def _merge_cleanup_items(items: Sequence[_DocCleanupItem]) -> dict[str, list[str]]:
        """Merge pending per-doc cleanup items into a flat plan dictionary."""
        return {
            "delete_vector_document_ids": [
                d_id for item in items for d_id in item.delete_vector_document_ids
            ],
            "delete_lexical_document_ids": [
                d_id for item in items for d_id in item.delete_lexical_document_ids
            ],
            "delete_vector_chunk_ids": [
                c_id for item in items for c_id in item.delete_vector_chunk_ids
            ],
            "delete_lexical_chunk_ids": [
                c_id for item in items for c_id in item.delete_lexical_chunk_ids
            ],
        }

    async def _execute_cleanup_plan(self, cleanup_plan: dict[str, list[str]]) -> None:
        """Apply cleanup operations idempotently, popping completed IDs in place."""
        while cleanup_plan["delete_vector_document_ids"]:
            doc_id_str = cleanup_plan["delete_vector_document_ids"][0]
            await self._vector_store.delete_by_document_id(UUID(doc_id_str))
            cleanup_plan["delete_vector_document_ids"].pop(0)

        if self._lexical_index is not None:
            while cleanup_plan["delete_lexical_document_ids"]:
                doc_id_str = cleanup_plan["delete_lexical_document_ids"][0]
                await self._lexical_index.delete_by_document_id(UUID(doc_id_str))
                cleanup_plan["delete_lexical_document_ids"].pop(0)
        else:
            cleanup_plan["delete_lexical_document_ids"].clear()

        while cleanup_plan["delete_vector_chunk_ids"]:
            scid_str = cleanup_plan["delete_vector_chunk_ids"][0]
            await self._vector_store.delete_by_chunk_id(UUID(scid_str))
            cleanup_plan["delete_vector_chunk_ids"].pop(0)

        if self._lexical_index is not None:
            while cleanup_plan["delete_lexical_chunk_ids"]:
                scid_str = cleanup_plan["delete_lexical_chunk_ids"][0]
                await self._lexical_index.delete_by_chunk_id(UUID(scid_str))
                cleanup_plan["delete_lexical_chunk_ids"].pop(0)
        else:
            cleanup_plan["delete_lexical_chunk_ids"].clear()

    async def _execute_cleanup_items(self, items: Sequence[_DocCleanupItem]) -> None:
        """Execute cleanup item-by-item tracking exact per-document mutation status."""
        for item in items:
            while item.delete_vector_document_ids:
                doc_id_str = item.delete_vector_document_ids[0]
                await self._vector_store.delete_by_document_id(UUID(doc_id_str))
                item.any_deleted = True
                item.delete_vector_document_ids.pop(0)

            if self._lexical_index is not None:
                while item.delete_lexical_document_ids:
                    doc_id_str = item.delete_lexical_document_ids[0]
                    await self._lexical_index.delete_by_document_id(UUID(doc_id_str))
                    item.any_deleted = True
                    item.delete_lexical_document_ids.pop(0)
            else:
                item.delete_lexical_document_ids.clear()

            while item.delete_vector_chunk_ids:
                scid_str = item.delete_vector_chunk_ids[0]
                await self._vector_store.delete_by_chunk_id(UUID(scid_str))
                item.any_deleted = True
                item.delete_vector_chunk_ids.pop(0)

            if self._lexical_index is not None:
                while item.delete_lexical_chunk_ids:
                    scid_str = item.delete_lexical_chunk_ids[0]
                    await self._lexical_index.delete_by_chunk_id(UUID(scid_str))
                    item.any_deleted = True
                    item.delete_lexical_chunk_ids.pop(0)
            else:
                item.delete_lexical_chunk_ids.clear()

    async def delete_document(self, path: str | Path) -> bool:
        """Remove a document from the vector store, lexical index, and state store.

        Args:
            path: Path to the document file to delete.

        Returns:
            True if document was found in state store and deleted, False otherwise.
        """
        state_key, record = await self._find_state_record(path)
        if record is None:
            return False

        target_canon = canonicalize_source_path(record.file_path)
        all_records = await self._state_store.get_all()
        other_refs = [
            rec
            for tracked_path, rec in all_records.items()
            if tracked_path != state_key and rec.document_id == record.document_id
        ]

        existing_vec_chunks = await self._vector_store.get_by_document_id(record.document_id)
        existing_lex_chunks = (
            await self._lexical_index.get_by_document_id(record.document_id)
            if self._lexical_index is not None
            else []
        )
        foreign_chunks = [
            c
            for c in (existing_vec_chunks + existing_lex_chunks)
            if (src := self._canonical_chunk_source(c)) is not None and src != target_canon
        ]

        if not other_refs and not foreign_chunks:
            await self._vector_store.delete_by_document_id(record.document_id)
            if self._lexical_index is not None:
                await self._lexical_index.delete_by_document_id(record.document_id)
        else:
            logger.warning(
                "Document %s shares or has ambiguous legacy document_id %s; preserving "
                "shared store chunks while removing state entry.",
                state_key,
                record.document_id,
            )

        await self._state_store.delete(state_key)
        logger.info(
            "Deleted document %s (id: %s) from indexing stores",
            state_key,
            record.document_id,
        )
        return True

    async def _rollback_prepared_docs(
        self,
        prepared_docs: Sequence[_PreparedDoc],
        *,
        upserted_vector_chunk_ids: set[UUID] | None = None,
        upserted_lexical_chunk_ids: set[UUID] | None = None,
        rollback_lexical: bool = True,
    ) -> None:
        """Best-effort rollback of prepared docs preserving pre-existing committed chunks."""
        for p in prepared_docs:
            new_chunk_ids = {c.id for c in p.chunks}
            touched_vector_ids = (
                new_chunk_ids & upserted_vector_chunk_ids
                if upserted_vector_chunk_ids is not None
                else new_chunk_ids
            )
            touched_lexical_ids = (
                new_chunk_ids & upserted_lexical_chunk_ids
                if upserted_lexical_chunk_ids is not None
                else new_chunk_ids
            )

            if p.is_update and p.old_document_id is not None and p.old_document_id == p.doc.id:
                # Update/forced reindex with same document ID:
                # Only revert chunks that were actually touched; preserve untouched data.
                if touched_vector_ids:
                    try:
                        existing_vec_by_id = {c.id: c for c in p.existing_vector_chunks}
                        newly_introduced_vec_ids = [
                            cid for cid in touched_vector_ids if cid not in existing_vec_by_id
                        ]
                        overwritten_vec_chunks = [
                            existing_vec_by_id[cid]
                            for cid in touched_vector_ids
                            if cid in existing_vec_by_id
                        ]
                        for cid in newly_introduced_vec_ids:
                            await self._vector_store.delete_by_chunk_id(cid)
                        if overwritten_vec_chunks:
                            await self._vector_store.upsert(overwritten_vec_chunks)
                    except Exception as rb_exc:
                        logger.error(
                            "Vector store rollback/restore failed for document %s: %s",
                            p.doc.id,
                            rb_exc,
                        )

                if rollback_lexical and self._lexical_index is not None and touched_lexical_ids:
                    try:
                        existing_lex_by_id = {c.id: c for c in p.existing_lexical_chunks}
                        newly_introduced_lex_ids = [
                            cid for cid in touched_lexical_ids if cid not in existing_lex_by_id
                        ]
                        overwritten_lex_chunks = [
                            existing_lex_by_id[cid]
                            for cid in touched_lexical_ids
                            if cid in existing_lex_by_id
                        ]
                        for cid in newly_introduced_lex_ids:
                            await self._lexical_index.delete_by_chunk_id(cid)
                        if overwritten_lex_chunks:
                            await self._lexical_index.index_chunks(overwritten_lex_chunks)
                    except Exception as rb_lex_exc:
                        logger.error(
                            "Lexical index rollback/restore failed for document %s: %s",
                            p.doc.id,
                            rb_lex_exc,
                        )
            else:
                # Brand new document OR update with old_document_id != doc.id:
                # Pre-existing chunks are under old_document_id and were never modified.
                # Only delete the newly introduced chunks under p.doc.id.
                if touched_vector_ids:
                    try:
                        await self._vector_store.delete_by_document_id(p.doc.id)
                    except Exception as rb_exc:
                        logger.error(
                            "Rollback failed for document %s in vector store: %s",
                            p.doc.id,
                            rb_exc,
                        )
                if rollback_lexical and self._lexical_index is not None and touched_lexical_ids:
                    try:
                        await self._lexical_index.delete_by_document_id(p.doc.id)
                    except Exception as rb_lex_exc:
                        logger.error(
                            "Rollback failed for document %s in lexical index: %s",
                            p.doc.id,
                            rb_lex_exc,
                        )
