import hashlib
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from ragforge.adapters.chunkers import DeterministicChunker
from ragforge.adapters.embeddings import DeterministicEmbeddingProvider
from ragforge.adapters.lexical import BM25LexicalIndex
from ragforge.adapters.loaders import (
    DOCUMENT_IDENTITY_VERSION,
    generate_document_id,
    generate_document_id_for_source,
)
from ragforge.adapters.state import InMemoryIndexStateStore
from ragforge.adapters.vector_stores import InMemoryVectorStore
from ragforge.domain.enums import IndexingStatus
from ragforge.domain.exceptions import (
    DocumentNotFoundError,
    IngestionError,
    VectorDimensionMismatchError,
    VectorStoreError,
)
from ragforge.domain.models import Chunk, ChunkMetadata, DocumentIndexRecord
from ragforge.services.indexing import IndexingService, discover_documents


@pytest.fixture
def test_pipeline() -> tuple[IndexingService, InMemoryVectorStore, InMemoryIndexStateStore]:
    """Fixture providing an IndexingService wired with in-memory adapters."""
    dim = 16
    provider = DeterministicEmbeddingProvider(dimension=dim)
    store = InMemoryVectorStore(dimension=dim)
    state = InMemoryIndexStateStore()
    chunker = DeterministicChunker(chunk_size=100, chunk_overlap=20)
    service = IndexingService(
        embedding_provider=provider,
        vector_store=store,
        chunker=chunker,
        state_store=state,
        batch_size=4,
    )
    return service, store, state


# 1. Empty directory
@pytest.mark.asyncio
async def test_indexing_empty_directory(
    test_pipeline: tuple[IndexingService, InMemoryVectorStore, InMemoryIndexStateStore],
    tmp_path: Path,
) -> None:
    service, store, _ = test_pipeline
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()

    result = await service.index_path(empty_dir)

    assert result.discovered_documents == 0
    assert result.indexed_documents == 0
    assert result.updated_documents == 0
    assert result.skipped_documents == 0
    assert result.failed_documents == 0
    assert result.chunks_created == 0
    assert result.vectors_upserted == 0
    assert result.duration_seconds >= 0.0
    assert result.is_success is True
    assert await store.count() == 0


# 2. Missing path
@pytest.mark.asyncio
async def test_indexing_missing_path(
    test_pipeline: tuple[IndexingService, InMemoryVectorStore, InMemoryIndexStateStore],
    tmp_path: Path,
) -> None:
    service, _, _ = test_pipeline
    missing_path = tmp_path / "does_not_exist"

    with pytest.raises(DocumentNotFoundError, match="Indexing target path does not exist"):
        discover_documents(missing_path)

    with pytest.raises(DocumentNotFoundError, match="Indexing target path does not exist"):
        await service.index_path(missing_path)


# 3. Single document
@pytest.mark.asyncio
async def test_indexing_single_document(
    test_pipeline: tuple[IndexingService, InMemoryVectorStore, InMemoryIndexStateStore],
    tmp_path: Path,
) -> None:
    service, store, _ = test_pipeline
    doc_file = tmp_path / "single.txt"
    doc_file.write_text("This is a single document for testing.", encoding="utf-8")

    result = await service.index_path(doc_file)

    assert result.discovered_documents == 1
    assert result.indexed_documents == 1
    assert result.failed_documents == 0
    assert result.chunks_created >= 1
    assert result.vectors_upserted == result.chunks_created
    assert await store.count() == result.chunks_created

    # Test index_document helper directly
    doc2 = tmp_path / "single2.md"
    doc2.write_text("# Header\nMarkdown single document test.", encoding="utf-8")
    single_res = await service.index_document(doc2)
    assert single_res.status == IndexingStatus.INDEXED
    assert single_res.chunk_count >= 1


# 4. Recursive directory discovery
def test_recursive_directory_discovery(tmp_path: Path) -> None:
    (tmp_path / "dir_a" / "sub").mkdir(parents=True)
    (tmp_path / "dir_b").mkdir()

    file1 = tmp_path / "dir_a" / "doc1.txt"
    file2 = tmp_path / "dir_a" / "sub" / "doc2.md"
    file3 = tmp_path / "dir_b" / "doc3.markdown"
    file4 = tmp_path / "root.text"

    file1.write_text("content 1", encoding="utf-8")
    file2.write_text("content 2", encoding="utf-8")
    file3.write_text("content 3", encoding="utf-8")
    file4.write_text("content 4", encoding="utf-8")

    discovered = discover_documents(tmp_path)
    assert len(discovered) == 4
    resolved_discovered = [p.resolve() for p in discovered]
    assert file1.resolve() in resolved_discovered
    assert file2.resolve() in resolved_discovered
    assert file3.resolve() in resolved_discovered
    assert file4.resolve() in resolved_discovered


# 5. Unsupported file types ignored
def test_unsupported_file_types_ignored(tmp_path: Path) -> None:
    valid_txt = tmp_path / "doc.txt"
    valid_md = tmp_path / "doc.md"
    ignored_img = tmp_path / "image.png"
    ignored_json = tmp_path / "data.json"
    ignored_py = tmp_path / "script.py"

    valid_txt.write_text("valid text", encoding="utf-8")
    valid_md.write_text("# valid md", encoding="utf-8")
    ignored_img.write_bytes(b"\x89PNG\r\n\x1a\n")
    ignored_json.write_text('{"key": "value"}', encoding="utf-8")
    ignored_py.write_text("print('hello')", encoding="utf-8")

    discovered = discover_documents(tmp_path)
    assert len(discovered) == 2
    assert valid_txt.resolve() in discovered
    assert valid_md.resolve() in discovered


# 6. New document indexing
@pytest.mark.asyncio
async def test_new_document_indexing(
    test_pipeline: tuple[IndexingService, InMemoryVectorStore, InMemoryIndexStateStore],
    tmp_path: Path,
) -> None:
    service, store, state = test_pipeline
    doc_file = tmp_path / "new_doc.txt"
    doc_file.write_text("Indexing brand new document content.", encoding="utf-8")

    result = await service.index_path(doc_file)

    assert result.indexed_documents == 1
    assert result.updated_documents == 0
    assert result.skipped_documents == 0
    assert result.documents[0].status == IndexingStatus.INDEXED
    assert await state.count() == 1
    assert await store.count() > 0


# 7. Unchanged document skipped
@pytest.mark.asyncio
async def test_unchanged_document_skipped(
    test_pipeline: tuple[IndexingService, InMemoryVectorStore, InMemoryIndexStateStore],
    tmp_path: Path,
) -> None:
    service, store, state = test_pipeline
    doc_file = tmp_path / "doc_skip.txt"
    doc_file.write_text("Fixed content that will not change.", encoding="utf-8")

    # First run indexes
    first_res = await service.index_path(doc_file)
    assert first_res.indexed_documents == 1
    initial_chunks = await store.count()

    # Second run should skip
    second_res = await service.index_path(doc_file)
    assert second_res.discovered_documents == 1
    assert second_res.indexed_documents == 0
    assert second_res.updated_documents == 0
    assert second_res.skipped_documents == 1
    assert second_res.failed_documents == 0
    assert second_res.chunks_created == 0
    assert second_res.vectors_upserted == 0
    assert second_res.documents[0].status == IndexingStatus.SKIPPED

    # Ensure store count was completely untouched
    assert await store.count() == initial_chunks


# 8. Changed document re-indexed
@pytest.mark.asyncio
async def test_changed_document_reindexed(
    test_pipeline: tuple[IndexingService, InMemoryVectorStore, InMemoryIndexStateStore],
    tmp_path: Path,
) -> None:
    service, store, state = test_pipeline
    doc_file = tmp_path / "doc_mutate.txt"
    doc_file.write_text("Version 1 content before any changes.", encoding="utf-8")

    # Initial indexing
    res1 = await service.index_path(doc_file)
    assert res1.indexed_documents == 1
    assert res1.updated_documents == 0

    # Modify content
    doc_file.write_text("Version 2 radically different updated content.", encoding="utf-8")

    # Re-indexing
    res2 = await service.index_path(doc_file)
    assert res2.discovered_documents == 1
    assert res2.indexed_documents == 0
    assert res2.updated_documents == 1
    assert res2.skipped_documents == 0
    assert res2.documents[0].status == IndexingStatus.UPDATED


# 9. Stale chunks removed
@pytest.mark.asyncio
async def test_stale_chunks_removed_on_update(
    test_pipeline: tuple[IndexingService, InMemoryVectorStore, InMemoryIndexStateStore],
    tmp_path: Path,
) -> None:
    service, store, state = test_pipeline
    doc_file = tmp_path / "stale_test.txt"

    # Write long text generating multiple chunks
    paragraph = "Sentence testing chunking in RAGForge production pipeline. " * 10
    multi_chunk_text = f"Paragraph One:\n{paragraph}\n\nParagraph Two:\n{paragraph}"
    doc_file.write_text(multi_chunk_text, encoding="utf-8")

    res1 = await service.index_path(doc_file)
    assert res1.indexed_documents == 1
    old_chunk_count = res1.chunks_created
    assert old_chunk_count >= 2
    assert await store.count() == old_chunk_count

    # Replace with very short text generating only 1 chunk
    short_text = "Just a short single sentence."
    doc_file.write_text(short_text, encoding="utf-8")

    res2 = await service.index_path(doc_file)
    assert res2.updated_documents == 1
    assert res2.chunks_created == 1
    assert res2.vectors_upserted == 1

    # Stale chunks from version 1 must be gone; only the 1 new chunk remains
    assert await store.count() == 1


# 10. Batch embedding
@pytest.mark.asyncio
async def test_batch_embedding_chunk_batches(tmp_path: Path) -> None:
    dim = 16
    mock_provider = DeterministicEmbeddingProvider(dimension=dim)
    original_embed_texts = mock_provider.embed_texts

    recorded_batch_sizes: list[int] = []

    async def spy_embed_texts(texts: list[str]) -> list[list[float]]:
        recorded_batch_sizes.append(len(texts))
        return await original_embed_texts(texts)

    mock_provider.embed_texts = spy_embed_texts  # type: ignore[method-assign]

    store = InMemoryVectorStore(dimension=dim)
    chunker = DeterministicChunker(chunk_size=50, chunk_overlap=10)
    service = IndexingService(
        embedding_provider=mock_provider,
        vector_store=store,
        chunker=chunker,
        batch_size=3,  # small batch size to test batching
    )

    doc_file = tmp_path / "batch_test.txt"
    doc_file.write_text(
        "Section 1\nAlpha beta gamma delta.\n\n"
        "Section 2\nEpsilon zeta eta theta.\n\n"
        "Section 3\nIota kappa lambda mu.\n\n"
        "Section 4\nNu xi omicron pi rho.\n\n"
        "Section 5\nSigma tau upsilon phi chi psi omega.\n\n",
        encoding="utf-8",
    )

    result = await service.index_path(doc_file)
    assert result.chunks_created >= 4

    # All recorded batch sizes must be <= configured batch_size (3)
    assert len(recorded_batch_sizes) >= 2
    for b_size in recorded_batch_sizes:
        assert 0 < b_size <= 3


# 11. Multiple documents
@pytest.mark.asyncio
async def test_multiple_documents_indexing(
    test_pipeline: tuple[IndexingService, InMemoryVectorStore, InMemoryIndexStateStore],
    tmp_path: Path,
) -> None:
    service, store, _ = test_pipeline
    for i in range(5):
        (tmp_path / f"doc_{i}.txt").write_text(f"Content for document {i}", encoding="utf-8")

    result = await service.index_path(tmp_path)
    assert result.discovered_documents == 5
    assert result.indexed_documents == 5
    assert result.updated_documents == 0
    assert result.skipped_documents == 0
    assert result.failed_documents == 0
    assert result.chunks_created >= 5
    assert await store.count() == result.chunks_created


# 12. One document failure does not corrupt successful results
@pytest.mark.asyncio
async def test_one_document_failure_isolation(
    test_pipeline: tuple[IndexingService, InMemoryVectorStore, InMemoryIndexStateStore],
    tmp_path: Path,
) -> None:
    service, store, _ = test_pipeline
    good_doc = tmp_path / "good.txt"
    good_doc.write_text("Valid text that parses cleanly.", encoding="utf-8")

    empty_doc = tmp_path / "bad_empty.txt"
    empty_doc.write_text("   \n\t  ", encoding="utf-8")  # Whitespace only raises EmptyDocumentError

    result = await service.index_path(tmp_path)

    assert result.discovered_documents == 2
    assert result.indexed_documents == 1
    assert result.failed_documents == 1
    assert len(result.errors) == 1
    assert "empty or contains only whitespace" in result.errors[0]
    assert await store.count() >= 1


# 13. Deterministic processing order
def test_deterministic_processing_order(tmp_path: Path) -> None:
    names = ["zeta.txt", "alpha.txt", "beta.txt", "gamma.txt"]
    for name in names:
        (tmp_path / name).write_text(f"content {name}", encoding="utf-8")

    discovered = discover_documents(tmp_path)
    discovered_names = [p.name for p in discovered]
    assert discovered_names == sorted(names)


# 14. Provider abstraction works with deterministic embeddings
@pytest.mark.asyncio
async def test_provider_abstraction_with_deterministic_embeddings(tmp_path: Path) -> None:
    dim = 32
    provider = DeterministicEmbeddingProvider(dimension=dim)
    store = InMemoryVectorStore(dimension=dim)
    service = IndexingService(embedding_provider=provider, vector_store=store)

    doc = tmp_path / "det.txt"
    doc.write_text("Deterministic embedding test document.", encoding="utf-8")

    result = await service.index_path(doc)
    assert result.indexed_documents == 1

    # Search the vector store to verify embeddings are valid and searchable
    query_vec = await provider.embed_query("Deterministic embedding")
    search_res = await store.search(query_vec, top_k=1)
    assert len(search_res) == 1
    assert search_res[0].score > 0.0


# 15. Vector dimension mismatch is surfaced correctly
@pytest.mark.asyncio
async def test_vector_dimension_mismatch_surfaced(tmp_path: Path) -> None:
    provider = DeterministicEmbeddingProvider(dimension=32)
    store = InMemoryVectorStore(dimension=64)  # Mismatch: 64 != 32
    service = IndexingService(embedding_provider=provider, vector_store=store)

    doc = tmp_path / "mismatch.txt"
    doc.write_text("Mismatch testing content.", encoding="utf-8")

    with pytest.raises(VectorDimensionMismatchError, match="does not match store"):
        await service.index_path(doc)


# 16. Indexing statistics are correct
@pytest.mark.asyncio
async def test_indexing_statistics_correctness(
    test_pipeline: tuple[IndexingService, InMemoryVectorStore, InMemoryIndexStateStore],
    tmp_path: Path,
) -> None:
    service, _, _ = test_pipeline
    doc1 = tmp_path / "d1.txt"
    doc1.write_text("Doc 1 content", encoding="utf-8")
    doc2 = tmp_path / "d2.txt"
    doc2.write_text("Doc 2 content", encoding="utf-8")

    # Initial run: 2 new docs
    res1 = await service.index_path(tmp_path)
    assert res1.discovered_documents == 2
    assert res1.indexed_documents == 2
    assert res1.updated_documents == 0
    assert res1.skipped_documents == 0
    assert res1.failed_documents == 0
    assert res1.total_processed == 2
    assert res1.is_success is True
    assert res1.duration_seconds >= 0.0

    # Mutate 1 doc, leave 1 unchanged, add 1 bad doc
    doc1.write_text("Doc 1 MUTATED content", encoding="utf-8")
    bad = tmp_path / "bad.txt"
    bad.write_text("", encoding="utf-8")

    res2 = await service.index_path(tmp_path)
    assert res2.discovered_documents == 3
    assert res2.indexed_documents == 0
    assert res2.updated_documents == 1
    assert res2.skipped_documents == 1
    assert res2.failed_documents == 1
    assert res2.total_processed == 3
    assert res2.is_success is False
    assert len(res2.documents) == 3


# 17. Force reindex unchanged document
@pytest.mark.asyncio
async def test_force_reindex_unchanged_document(
    test_pipeline: tuple[IndexingService, InMemoryVectorStore, InMemoryIndexStateStore],
    tmp_path: Path,
) -> None:
    service, store, state = test_pipeline
    doc_file = tmp_path / "force_doc.txt"
    doc_file.write_text("Stable content for testing force reindex.", encoding="utf-8")

    # Initial indexing: newly indexed
    res1 = await service.index_path(doc_file)
    assert res1.indexed_documents == 1
    assert res1.updated_documents == 0
    assert res1.skipped_documents == 0
    assert res1.documents[0].status == IndexingStatus.INDEXED
    doc_id_1 = res1.documents[0].document_id

    # Second indexing without force: skipped
    res2 = await service.index_path(doc_file, force=False)
    assert res2.indexed_documents == 0
    assert res2.updated_documents == 0
    assert res2.skipped_documents == 1
    assert res2.documents[0].status == IndexingStatus.SKIPPED

    # Third indexing with force=True: reindexed as UPDATED, bypassing skip
    res3 = await service.index_path(doc_file, force=True)
    assert res3.indexed_documents == 0
    assert res3.updated_documents == 1
    assert res3.skipped_documents == 0
    assert res3.documents[0].status == IndexingStatus.UPDATED
    assert res3.documents[0].document_id == doc_id_1
    assert await store.count() > 0


# 18. Force reindex causes embedding and upsert work
@pytest.mark.asyncio
async def test_force_reindex_causes_embedding_and_upsert_work(
    tmp_path: Path,
) -> None:
    dim = 16
    mock_provider = DeterministicEmbeddingProvider(dimension=dim)
    store = InMemoryVectorStore(dimension=dim)
    state = InMemoryIndexStateStore()

    embed_call_count = 0
    original_embed = mock_provider.embed_texts

    async def spy_embed(texts: list[str]) -> list[list[float]]:
        nonlocal embed_call_count
        embed_call_count += 1
        return await original_embed(texts)

    mock_provider.embed_texts = spy_embed  # type: ignore[method-assign]

    service = IndexingService(
        embedding_provider=mock_provider,
        vector_store=store,
        state_store=state,
    )

    doc = tmp_path / "work_doc.txt"
    doc.write_text("Content to monitor embedding invocations.", encoding="utf-8")

    # First run: should embed
    await service.index_path(doc)
    assert embed_call_count == 1

    # Second run without force: should skip, no new embed call
    await service.index_path(doc, force=False)
    assert embed_call_count == 1

    # Third run with force=True: must trigger embed call
    await service.index_path(doc, force=True)
    assert embed_call_count == 2


# 19. Force reindex restores vectors when vector store was cleared
@pytest.mark.asyncio
async def test_force_reindex_restores_cleared_vector_store(
    test_pipeline: tuple[IndexingService, InMemoryVectorStore, InMemoryIndexStateStore],
    tmp_path: Path,
) -> None:
    service, store, state = test_pipeline
    doc_file = tmp_path / "recovery_doc.txt"
    doc_file.write_text("Content that survives state cache drift.", encoding="utf-8")

    res1 = await service.index_path(doc_file)
    assert res1.indexed_documents == 1
    original_chunks = await store.count()
    assert original_chunks > 0
    assert await state.count() == 1

    # Simulate Qdrant data loss / clear out-of-band while state store file remains
    await store.clear()
    assert await store.count() == 0

    # Normal run skips because state store still has record
    res2 = await service.index_path(doc_file, force=False)
    assert res2.skipped_documents == 1
    assert await store.count() == 0  # Still empty!

    # Run with force=True: repopulates vector store
    res3 = await service.index_path(doc_file, force=True)
    assert res3.updated_documents == 1
    assert res3.skipped_documents == 0
    assert await store.count() == original_chunks
    assert await state.count() == 1


# 20. Safe update order: new upsert failure leaves old vectors and state intact
@pytest.mark.asyncio
async def test_safe_update_order_upsert_failure_preserves_old_vectors(
    test_pipeline: tuple[IndexingService, InMemoryVectorStore, InMemoryIndexStateStore],
    tmp_path: Path,
) -> None:
    service, store, state = test_pipeline
    doc_file = tmp_path / "upsert_fail_doc.txt"
    doc_file.write_text("Version 1 original content.", encoding="utf-8")

    # Initial indexing: version 1
    res1 = await service.index_path(doc_file)
    assert res1.indexed_documents == 1
    v1_doc_id = res1.documents[0].document_id
    v1_chunk_count = await store.count()
    assert v1_chunk_count > 0

    # Modify content: version 2
    doc_file.write_text("Version 2 changed content that will fail during upsert.", encoding="utf-8")

    # Monkeypatch store.upsert to fail
    async def failing_upsert(chunks: object) -> None:
        raise VectorStoreError("Simulated network failure during vector upsert.")

    store.upsert = failing_upsert  # type: ignore[method-assign]

    # Run indexing: must raise VectorStoreError
    with pytest.raises(VectorStoreError, match="Simulated network failure"):
        await service.index_path(doc_file)

    # CRITICAL: Old vectors for v1 must STILL BE IN STORE (safe ordering guarantees no prior delete)
    assert await store.count() == v1_chunk_count
    for chunk in store._storage.values():
        assert chunk.document_id == v1_doc_id

    # CRITICAL: State store must still reflect version 1
    record = await state.get(str(doc_file.resolve()))
    assert record is not None
    assert record.document_id == v1_doc_id
    assert record.content_hash == res1.documents[0].content_hash


# 21. Safe update order: delete failure does not falsely persist state
@pytest.mark.asyncio
async def test_safe_update_order_delete_failure_preserves_recoverable_state(
    test_pipeline: tuple[IndexingService, InMemoryVectorStore, InMemoryIndexStateStore],
    tmp_path: Path,
) -> None:
    service, store, state = test_pipeline
    doc_file = tmp_path / "delete_fail_doc.txt"
    doc_file.write_text("Version 1 content.", encoding="utf-8")

    res1 = await service.index_path(doc_file)
    assert res1.indexed_documents == 1
    v1_doc_id = res1.documents[0].document_id

    doc_file.write_text("Version 2 updated content.", encoding="utf-8")

    # Monkeypatch delete_by_chunk_id to fail after upsert of the updated chunk
    async def failing_delete_chunk(chunk_id: object) -> bool:
        raise VectorStoreError("Simulated failure deleting old document chunk.")

    store.delete_by_chunk_id = failing_delete_chunk  # type: ignore[method-assign]

    with pytest.raises(VectorStoreError, match="Simulated failure deleting old document"):
        await service.index_path(doc_file)

    # State store must NOT have been updated to Version 2 (no false success)
    record = await state.get(str(doc_file.resolve()))
    assert record is not None
    assert record.document_id == v1_doc_id
    assert record.content_hash == res1.documents[0].content_hash


# 22. Safe update order: successful update replaces old vectors with new vectors
@pytest.mark.asyncio
async def test_safe_update_order_successful_update_replaces_vectors(
    test_pipeline: tuple[IndexingService, InMemoryVectorStore, InMemoryIndexStateStore],
    tmp_path: Path,
) -> None:
    service, store, state = test_pipeline
    doc_file = tmp_path / "clean_update_doc.txt"
    doc_file.write_text("Version 1 initial text.", encoding="utf-8")

    res1 = await service.index_path(doc_file)
    v1_doc_id = res1.documents[0].document_id
    v1_chunk_ids = {c.id for c in store._storage.values()}

    doc_file.write_text(
        "Version 2 updated text with completely different content.",
        encoding="utf-8",
    )
    res2 = await service.index_path(doc_file)
    assert res2.updated_documents == 1
    v2_doc_id = res2.documents[0].document_id
    # Source-based document identity stays stable across content edits
    assert v1_doc_id == v2_doc_id

    # Verify old chunks were replaced by new chunks for the same document ID
    assert await store.count() > 0
    for chunk in store._storage.values():
        assert chunk.document_id == v2_doc_id
        assert chunk.id not in v1_chunk_ids

    # Verify state reflects new content hash and identity_version=2
    record = await state.get(str(doc_file.resolve()))
    assert record is not None
    assert record.document_id == v2_doc_id
    assert record.identity_version == DOCUMENT_IDENTITY_VERSION


# ---------------------------------------------------------------------------
# Stage 11 Step 3: Hybrid Indexing Synchronization Tests (20 to 26 + delete)
# ---------------------------------------------------------------------------


@pytest.fixture
def hybrid_pipeline() -> tuple[
    IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
]:
    dim = 16
    provider = DeterministicEmbeddingProvider(dimension=dim)
    store = InMemoryVectorStore(dimension=dim)
    lexical = BM25LexicalIndex()
    state = InMemoryIndexStateStore()
    chunker = DeterministicChunker(chunk_size=100, chunk_overlap=20)
    service = IndexingService(
        embedding_provider=provider,
        vector_store=store,
        chunker=chunker,
        state_store=state,
        batch_size=4,
        lexical_index=lexical,
    )
    return service, store, lexical, state


@pytest.mark.asyncio
async def test_hybrid_indexing_new_document_indexes_both_stores(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """20. Verify new document indexes both vector store and lexical index."""
    service, store, lexical, state = hybrid_pipeline
    doc_file = tmp_path / "new_doc.txt"
    doc_file.write_text("Unique terminology for indexing test.", encoding="utf-8")

    result = await service.index_path(doc_file)
    assert result.indexed_documents == 1
    assert result.chunks_created >= 1
    assert await store.count() == result.chunks_created
    assert await lexical.count() == result.chunks_created

    # Verify document is searchable in lexical index
    lex_results = await lexical.search("terminology")
    assert len(lex_results) >= 1

    # Verify state store has the record
    record = await state.get(str(doc_file.resolve()))
    assert record is not None
    assert record.chunk_count == result.chunks_created


@pytest.mark.asyncio
async def test_hybrid_indexing_unchanged_document_skips_both_stores(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """21. Verify unchanged document skips both stores."""
    service, store, lexical, _ = hybrid_pipeline
    doc_file = tmp_path / "unchanged.txt"
    doc_file.write_text("Constant static content that does not change.", encoding="utf-8")

    res1 = await service.index_path(doc_file)
    assert res1.indexed_documents == 1
    initial_store_count = await store.count()
    initial_lex_count = await lexical.count()

    res2 = await service.index_path(doc_file)
    assert res2.skipped_documents == 1
    assert res2.indexed_documents == 0
    assert await store.count() == initial_store_count
    assert await lexical.count() == initial_lex_count


@pytest.mark.asyncio
async def test_hybrid_indexing_changed_document_updates_both_stores(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """22. Verify changed document updates both stores and old terms disappear."""
    service, store, lexical, state = hybrid_pipeline
    doc_file = tmp_path / "mutate.txt"
    doc_file.write_text("Alpha zebra original content.", encoding="utf-8")

    await service.index_path(doc_file)
    assert len(await lexical.search("zebra")) >= 1

    # Update document with new content
    doc_file.write_text("Beta giraffe revised updated content.", encoding="utf-8")
    res2 = await service.index_path(doc_file)
    assert res2.updated_documents == 1

    # Old term 'zebra' should not match, new term 'giraffe' should match
    assert len(await lexical.search("zebra")) == 0
    assert len(await lexical.search("giraffe")) >= 1

    # Vector store count matches new chunk count
    assert await store.count() == res2.chunks_created
    assert await lexical.count() == res2.chunks_created


@pytest.mark.asyncio
async def test_hybrid_indexing_stale_chunks_removed_from_both_stores(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """23. Verify stale chunks are removed from both stores when chunk count decreases."""
    service, store, lexical, _ = hybrid_pipeline
    doc_file = tmp_path / "stale_hybrid.txt"

    # Multi-chunk document
    paragraph = "Sentence with enough length to create multiple distinct chunks. " * 8
    doc_file.write_text(f"P1: {paragraph}\n\nP2: {paragraph}", encoding="utf-8")

    res1 = await service.index_path(doc_file)
    assert res1.chunks_created >= 2
    assert await store.count() == res1.chunks_created
    assert await lexical.count() == res1.chunks_created

    # Replace with single chunk document
    doc_file.write_text("Short single sentence.", encoding="utf-8")
    res2 = await service.index_path(doc_file)
    assert res2.updated_documents == 1
    assert res2.chunks_created == 1

    assert await store.count() == 1
    assert await lexical.count() == 1


@pytest.mark.asyncio
async def test_hybrid_indexing_force_refreshes_both_stores(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """24. Verify force indexing refreshes both vector and lexical stores."""
    service, store, lexical, _ = hybrid_pipeline
    doc_file = tmp_path / "force_test.txt"
    doc_file.write_text("Document to force reindex.", encoding="utf-8")

    await service.index_path(doc_file)
    assert await store.count() >= 1
    assert await lexical.count() >= 1

    res_force = await service.index_path(doc_file, force=True)
    assert res_force.updated_documents == 1
    assert res_force.skipped_documents == 0
    assert await store.count() == res_force.chunks_created
    assert await lexical.count() == res_force.chunks_created


@pytest.mark.asyncio
async def test_hybrid_indexing_failure_not_silently_swallowed(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """25. Verify lexical indexing failure raises exception and is not silently swallowed."""
    service, _, lexical, _ = hybrid_pipeline
    doc_file = tmp_path / "fail_doc.txt"
    doc_file.write_text("Testing error propagation.", encoding="utf-8")

    async def failing_index_chunks(chunks: list) -> None:
        raise RuntimeError("Lexical store IO error")

    lexical.index_chunks = failing_index_chunks  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="Lexical store IO error"):
        await service.index_path(doc_file)


@pytest.mark.asyncio
async def test_hybrid_indexing_state_not_persisted_on_unsuccessful_sync(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """26. Verify state is NOT persisted when lexical indexing fails, and rollback is attempted."""
    service, store, lexical, state = hybrid_pipeline
    doc_file = tmp_path / "rollback_doc.txt"
    doc_file.write_text("Content that fails during lexical indexing.", encoding="utf-8")

    async def failing_index_chunks(chunks: list) -> None:
        raise RuntimeError("Disk full in lexical index")

    lexical.index_chunks = failing_index_chunks  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="Disk full in lexical index"):
        await service.index_path(doc_file)

    # State store must have NO record of this document
    record = await state.get(str(doc_file.resolve()))
    assert record is None

    # Rollback must have deleted the newly upserted chunks from vector store
    assert await store.count() == 0


@pytest.mark.asyncio
async def test_hybrid_indexing_delete_document_removes_from_all_stores(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """27. Verify delete_document purges document from vector store, lexical index, and state."""
    service, store, lexical, state = hybrid_pipeline
    doc_file = tmp_path / "to_delete.txt"
    doc_file.write_text("Content to be deleted.", encoding="utf-8")

    await service.index_path(doc_file)
    assert await store.count() >= 1
    assert await lexical.count() >= 1
    assert await state.get(str(doc_file.resolve())) is not None

    deleted = await service.delete_document(doc_file)
    assert deleted is True
    assert await store.count() == 0
    assert await lexical.count() == 0
    assert await state.get(str(doc_file.resolve())) is None

    # Deleting again returns False
    assert await service.delete_document(doc_file) is False


@pytest.mark.asyncio
async def test_hybrid_indexing_partial_lexical_failure_rolls_back_both_stores(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """28. Verify partial lexical failure rolls back chunks from BOTH stores."""
    service, store, lexical, state = hybrid_pipeline
    doc_file = tmp_path / "partial_fail.txt"
    doc_file.write_text(
        "Testing partial lexical rollback consistency across stores.", encoding="utf-8"
    )

    real_index_chunks = lexical.index_chunks

    async def partially_failing_index_chunks(chunks: list) -> None:
        # Index into lexical index partially first, then raise an exception
        await real_index_chunks(chunks)
        raise RuntimeError("Disk full after partial write to lexical index")

    lexical.index_chunks = partially_failing_index_chunks  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="Disk full after partial write"):
        await service.index_path(doc_file)

    # State store must have NO record of this document
    record = await state.get(str(doc_file.resolve()))
    assert record is None

    # Rollback must have deleted chunks from BOTH vector store AND lexical index
    assert await store.count() == 0
    assert await lexical.count() == 0


@pytest.mark.asyncio
async def test_hybrid_indexing_reindexes_when_lexical_index_is_missing_document(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """29. Verify unchanged document is reindexed when lexical index is missing its chunks."""
    service, store, lexical, state = hybrid_pipeline
    doc_file = tmp_path / "missing_lexical.txt"
    doc_file.write_text(
        "Content that was indexed in vector store but missing from lexical index.",
        encoding="utf-8",
    )

    # First, run normal indexing
    res1 = await service.index_path(doc_file)
    assert res1.indexed_documents == 1
    assert await store.count() >= 1
    assert await lexical.count() >= 1

    # Simulate empty lexical index (e.g. after restart or previous dense-only indexing)
    await lexical.clear()
    assert await lexical.count() == 0

    # Second run without force: state store hash matches, BUT lexical index is missing chunks
    res2 = await service.index_path(doc_file, force=False)
    # Must NOT skip! Must reindex so lexical store is restored
    assert res2.skipped_documents == 0
    assert res2.updated_documents == 1
    assert await store.count() == res2.chunks_created
    assert await lexical.count() == res2.chunks_created


@pytest.mark.asyncio
async def test_forced_reindex_succeeds_both_stores(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """A. Verify forced reindex succeeds and updates both vector and lexical stores."""
    service, store, lexical, state = hybrid_pipeline
    doc_file = tmp_path / "force_success.txt"
    doc_file.write_text("Original document content for force reindex success.", encoding="utf-8")

    # Initial indexing
    res1 = await service.index_path(doc_file)
    assert res1.indexed_documents == 1
    assert await store.count() >= 1
    assert await lexical.count() >= 1
    doc_id = res1.documents[0].document_id

    # Forced reindex
    res2 = await service.index_path(doc_file, force=True)
    assert res2.is_success is True
    assert res2.updated_documents == 1
    assert res2.skipped_documents == 0
    assert await store.count() == res1.chunks_created
    assert await lexical.count() == res1.chunks_created

    # Verify document record preserved in state
    rec = await state.get(str(doc_file.resolve()))
    assert rec is not None
    assert rec.document_id == doc_id


@pytest.mark.asyncio
async def test_forced_reindex_failure_restores_committed_chunks_when_doc_id_matches(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """B, C, D, F, G. Verify forced reindex failure restores previously committed chunks.

    Specifically tests when old_document_id == new_document_id, ensuring
    previously committed chunks in both vector store and BM25 index survive
    the rollback and state store is not falsely updated.
    """
    service, store, lexical, state = hybrid_pipeline
    doc_file = tmp_path / "force_fail.txt"
    doc_file.write_text("Critical data that must survive forced reindex failure.", encoding="utf-8")

    # 1. Initial successful indexing
    res1 = await service.index_path(doc_file)
    assert res1.indexed_documents == 1
    doc_id = res1.documents[0].document_id
    initial_chunks = await store.count()
    assert initial_chunks >= 1
    assert await lexical.count() == initial_chunks

    # Record initial chunk contents and IDs
    original_vector_chunks = await store.get_by_document_id(doc_id)
    original_lexical_chunks = await lexical.get_by_document_id(doc_id)
    assert len(original_vector_chunks) == initial_chunks
    assert len(original_lexical_chunks) == initial_chunks

    initial_state_record = await state.get(str(doc_file.resolve()))
    assert initial_state_record is not None
    assert initial_state_record.document_id == doc_id

    # 2. Simulate failure during lexical indexing (after vector store has already written chunks)
    real_lexical_index_chunks = lexical.index_chunks

    async def failing_lexical_index(chunks: list) -> None:
        # Write some chunks into lexical store then fail
        await real_lexical_index_chunks(chunks)
        raise RuntimeError("Simulated crash during lexical write on forced reindex")

    lexical.index_chunks = failing_lexical_index  # type: ignore[method-assign]

    # 3. Execute forced reindex: must raise RuntimeError
    with pytest.raises(RuntimeError, match="Simulated crash during lexical write"):
        await service.index_path(doc_file, force=True)

    # 4. Assert D: Previously committed chunks remain available after rollback in both stores
    assert await store.count() == initial_chunks
    assert await lexical.count() == initial_chunks

    restored_vector_chunks = await store.get_by_document_id(doc_id)
    assert len(restored_vector_chunks) == initial_chunks
    assert {c.id for c in restored_vector_chunks} == {c.id for c in original_vector_chunks}
    for orig in original_vector_chunks:
        c = await store.get(orig.id)
        assert c is not None
        assert c.content == orig.content
        assert c.dense_vector == orig.dense_vector

    restored_lexical_chunks = await lexical.get_by_document_id(doc_id)
    assert len(restored_lexical_chunks) == initial_chunks
    assert {c.id for c in restored_lexical_chunks} == {c.id for c in original_lexical_chunks}
    for orig in original_lexical_chunks:
        c = await lexical.get(orig.id)
        assert c is not None
        assert c.content == orig.content

    # Lexical search still functions on committed content
    search_res = await lexical.search("critical data", top_k=5)
    assert len(search_res) >= 1
    assert search_res[0].chunk.document_id == doc_id

    # 5. Assert F: State store is not updated after failure
    state_after = await state.get(str(doc_file.resolve()))
    assert state_after is not None
    assert state_after.document_id == doc_id
    assert state_after.content_hash == initial_state_record.content_hash

    # 6. Assert G: Vector and lexical indexes remain consistent
    assert await store.count() == await lexical.count()


@pytest.mark.asyncio
async def test_forced_reindex_failure_removes_newly_introduced_chunks(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """E. Verify newly introduced chunks from a failed reindex attempt are purged on rollback."""
    service, store, lexical, state = hybrid_pipeline
    doc_file = tmp_path / "new_chunks.txt"
    doc_file.write_text("Committed initial chunk content.", encoding="utf-8")

    # Initial indexing: 1 chunk
    res1 = await service.index_path(doc_file)
    assert res1.indexed_documents == 1
    doc_id = res1.documents[0].document_id
    assert await store.count() == 1
    initial_chunk_id = (await store.get_by_document_id(doc_id))[0].id

    # Monkeypatch chunker to inject an extra, newly introduced chunk during forced reindex
    original_chunk_method = service._chunker.chunk
    extra_chunk_id = uuid4()

    def modified_chunk(doc: object) -> list:
        normal_chunks = original_chunk_method(doc)  # type: ignore[arg-type]
        extra_chunk = Chunk(
            id=extra_chunk_id,
            document_id=doc_id,
            chunk_index=len(normal_chunks),
            content="Transient newly introduced chunk that must be removed on failure.",
            token_count=10,
            content_hash="transient_hash",
        )
        return normal_chunks + [extra_chunk]

    service._chunker.chunk = modified_chunk  # type: ignore[method-assign]

    # Inject failure during lexical indexing (fails on first call, succeeds on restore)
    real_lexical_index = lexical.index_chunks
    call_count = 0

    async def failing_lexical_once(chunks: list) -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("Lexical indexing aborted")
        await real_lexical_index(chunks)

    lexical.index_chunks = failing_lexical_once  # type: ignore[method-assign]

    # Run forced reindex with failure
    with pytest.raises(RuntimeError, match="Lexical indexing aborted"):
        await service.index_path(doc_file, force=True)

    # CRITICAL: The newly introduced chunk MUST be purged from vector store
    assert await store.get(extra_chunk_id) is None
    assert await lexical.get(extra_chunk_id) is None

    # CRITICAL: The original chunk MUST remain present
    assert await store.get(initial_chunk_id) is not None
    assert await store.count() == 1
    assert await lexical.count() == 1


# ---------------------------------------------------------------------------
# Stage 1 Step 4: Source-Based Document Identity & Legacy Migration Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_identical_content_at_distinct_paths_and_same_filename_across_dirs(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """Verify distinct paths and same filenames across dirs get distinct IDs and isolate deletes."""
    service, store, lexical, state = hybrid_pipeline
    shared_text = "Identical compliance policy clause repeated in multiple locations."

    dir_a = tmp_path / "team_a"
    dir_b = tmp_path / "team_b"
    dir_a.mkdir()
    dir_b.mkdir()

    file_a = dir_a / "policy.txt"
    file_b = dir_b / "policy.txt"
    file_a.write_text(shared_text, encoding="utf-8")
    file_b.write_text(shared_text, encoding="utf-8")

    res = await service.index_path(tmp_path)
    assert res.indexed_documents == 2
    assert await store.count() == 2
    assert await lexical.count() == 2

    rec_a = await state.get(str(file_a.resolve()))
    rec_b = await state.get(str(file_b.resolve()))
    assert rec_a is not None and rec_b is not None
    assert rec_a.document_id != rec_b.document_id
    assert rec_a.identity_version == DOCUMENT_IDENTITY_VERSION
    assert rec_b.identity_version == DOCUMENT_IDENTITY_VERSION

    # Provenance of each chunk must point to its own source file
    chunks_a = await store.get_by_document_id(rec_a.document_id)
    chunks_b = await store.get_by_document_id(rec_b.document_id)
    assert chunks_a[0].metadata.extra["file_path"] == str(file_a.resolve())
    assert chunks_b[0].metadata.extra["file_path"] == str(file_b.resolve())

    # Updating file_a must not disturb file_b
    file_a.write_text("Updated unique text for team_a only.", encoding="utf-8")
    upd = await service.index_path(tmp_path)
    assert upd.updated_documents == 1
    assert upd.skipped_documents == 1
    assert (await store.get_by_document_id(rec_b.document_id))[0].content == shared_text

    # Deleting file_a must leave file_b intact and searchable in both vector & lexical stores
    assert await service.delete_document(file_a) is True
    assert await state.get(str(file_a.resolve())) is None
    assert await state.get(str(file_b.resolve())) is not None
    assert await store.count() == 1
    assert await lexical.count() == 1
    assert len(await store.get_by_document_id(rec_b.document_id)) == 1
    lex_hits = await lexical.search("compliance policy", top_k=5)
    assert len(lex_hits) == 1
    assert lex_hits[0].chunk.document_id == rec_b.document_id


@pytest.mark.asyncio
async def test_repeated_indexing_same_path_is_deterministic(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """Verify re-indexing the same path deterministically preserves document and chunk IDs."""
    service, store, lexical, state = hybrid_pipeline
    doc = tmp_path / "stable.txt"
    doc.write_text("Deterministic source identity check.", encoding="utf-8")

    res1 = await service.index_path(doc)
    doc_id_1 = res1.documents[0].document_id
    chunk_ids_1 = {c.id for c in await store.get_by_document_id(doc_id_1)}

    res2 = await service.index_path(doc, force=True)
    doc_id_2 = res2.documents[0].document_id
    chunk_ids_2 = {c.id for c in await store.get_by_document_id(doc_id_2)}

    assert doc_id_1 == doc_id_2
    assert chunk_ids_1 == chunk_ids_2
    assert await store.count() == 1
    assert await lexical.count() == 1
    assert (await state.get(str(doc.resolve()))) is not None


@pytest.mark.asyncio
async def test_legacy_v1_migration_unambiguous_and_idempotent(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """Verify legacy v1 content-hash records migrate cleanly and idempotently to v2."""
    service, store, lexical, state = hybrid_pipeline
    doc = tmp_path / "legacy_single.txt"
    content = "Legacy v1 content awaiting migration."
    doc.write_text(content, encoding="utf-8")
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    old_doc_id = generate_document_id(content_hash)

    old_chunk = Chunk(
        id=uuid4(),
        document_id=old_doc_id,
        chunk_index=0,
        content=content,
        token_count=6,
        content_hash=content_hash,
        metadata=ChunkMetadata(extra={"file_path": str(doc.resolve())}),
        dense_vector=await service._embedding_provider.embed_query(content),
    )
    await store.upsert([old_chunk])
    await lexical.index_chunks([old_chunk])
    await state.set(
        DocumentIndexRecord(
            file_path=str(doc.resolve()),
            document_id=old_doc_id,
            content_hash=content_hash,
            chunk_count=1,
            identity_version=1,
        )
    )

    # Normal run (force=False) must detect identity_version=1 and migrate
    res1 = await service.index_path(doc, force=False)
    assert res1.updated_documents == 1
    assert res1.warnings == []

    new_doc_id = generate_document_id_for_source(doc)
    assert new_doc_id != old_doc_id
    assert await store.get_by_document_id(old_doc_id) == []
    assert await lexical.get_by_document_id(old_doc_id) == []
    assert len(await store.get_by_document_id(new_doc_id)) == 1
    assert len(await lexical.get_by_document_id(new_doc_id)) == 1

    rec = await state.get(str(doc.resolve()))
    assert rec is not None
    assert rec.document_id == new_doc_id
    assert rec.identity_version == DOCUMENT_IDENTITY_VERSION

    # Repeated migration run skips idempotently
    res2 = await service.index_path(doc, force=False)
    assert res2.skipped_documents == 1
    assert res2.updated_documents == 0


@pytest.mark.asyncio
async def test_legacy_shared_id_migration_preserves_unmigrated_sibling_and_warns(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """Verify migrating one file sharing a legacy v1 ID preserves the sibling until it migrates."""
    service, store, lexical, state = hybrid_pipeline
    shared_text = "Duplicate legacy content shared by two files."
    file_a = tmp_path / "dup_a.txt"
    file_b = tmp_path / "dup_b.txt"
    file_a.write_text(shared_text, encoding="utf-8")
    file_b.write_text(shared_text, encoding="utf-8")

    content_hash = hashlib.sha256(shared_text.encode("utf-8")).hexdigest()
    shared_old_id = generate_document_id(content_hash)
    vec = await service._embedding_provider.embed_query(shared_text)

    # Simulate legacy overwrite where shared chunk carries file_b's provenance
    legacy_chunk = Chunk(
        id=uuid4(),
        document_id=shared_old_id,
        chunk_index=0,
        content=shared_text,
        token_count=7,
        content_hash=content_hash,
        metadata=ChunkMetadata(extra={"file_path": str(file_b.resolve())}),
        dense_vector=vec,
    )
    await store.upsert([legacy_chunk])
    await lexical.index_chunks([legacy_chunk])
    for fp in (file_a, file_b):
        await state.set(
            DocumentIndexRecord(
                file_path=str(fp.resolve()),
                document_id=shared_old_id,
                content_hash=content_hash,
                chunk_count=1,
                identity_version=1,
            )
        )

    # Migrate ONLY file_a: must NOT delete shared_old_id because file_b still uses it
    res_a = await service.index_path(file_a)
    assert res_a.updated_documents == 1
    assert len(res_a.warnings) == 1
    assert "shared" in res_a.warnings[0].lower()
    assert len(await store.get_by_document_id(shared_old_id)) == 1
    assert len(await lexical.get_by_document_id(shared_old_id)) == 1

    # Now migrate file_b: no unmigrated sibling remains, so shared_old_id is cleaned up
    res_b = await service.index_path(file_b)
    assert res_b.updated_documents == 1
    assert res_b.warnings == []
    assert await store.get_by_document_id(shared_old_id) == []
    assert await lexical.get_by_document_id(shared_old_id) == []
    assert await store.count() == 2
    assert await lexical.count() == 2


@pytest.mark.asyncio
async def test_ambiguous_legacy_identity_preserves_foreign_chunks_and_reports_warning(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """Verify foreign-provenance chunks under an old ID are preserved when ambiguous."""
    service, store, lexical, state = hybrid_pipeline
    doc = tmp_path / "migrating.txt"
    text = "Legacy ambiguous content."
    doc.write_text(text, encoding="utf-8")
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    old_doc_id = generate_document_id(content_hash)

    foreign_chunk = Chunk(
        id=uuid4(),
        document_id=old_doc_id,
        chunk_index=0,
        content=text,
        token_count=4,
        content_hash=content_hash,
        metadata=ChunkMetadata(extra={"file_path": str((tmp_path / "untracked.txt").resolve())}),
        dense_vector=await service._embedding_provider.embed_query(text),
    )
    await store.upsert([foreign_chunk])
    await lexical.index_chunks([foreign_chunk])
    await state.set(
        DocumentIndexRecord(
            file_path=str(doc.resolve()),
            document_id=old_doc_id,
            content_hash=content_hash,
            chunk_count=1,
            identity_version=1,
        )
    )

    res = await service.index_path(doc)
    assert res.updated_documents == 1
    assert len(res.warnings) == 1
    assert "ambiguous" in res.warnings[0].lower()
    # Foreign chunk must NOT be blindly deleted
    assert await store.get(foreign_chunk.id) is not None
    assert await lexical.get(foreign_chunk.id) is not None


@pytest.mark.asyncio
async def test_legacy_migration_interruption_recovers_cleanly_on_retry(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """Verify interrupted legacy migration leaves v1 state retryable and recovers cleanly."""
    service, store, lexical, state = hybrid_pipeline
    doc = tmp_path / "interrupted.txt"
    text = "Content undergoing interrupted legacy migration."
    doc.write_text(text, encoding="utf-8")
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    old_doc_id = generate_document_id(content_hash)

    old_chunk = Chunk(
        id=uuid4(),
        document_id=old_doc_id,
        chunk_index=0,
        content=text,
        token_count=6,
        content_hash=content_hash,
        metadata=ChunkMetadata(extra={"file_path": str(doc.resolve())}),
        dense_vector=await service._embedding_provider.embed_query(text),
    )
    await store.upsert([old_chunk])
    await lexical.index_chunks([old_chunk])
    await state.set(
        DocumentIndexRecord(
            file_path=str(doc.resolve()),
            document_id=old_doc_id,
            content_hash=content_hash,
            chunk_count=1,
            identity_version=1,
        )
    )

    real_delete = store.delete_by_document_id
    fail_once = True

    async def failing_once(document_id: object) -> None:
        nonlocal fail_once
        if fail_once:
            fail_once = False
            raise VectorStoreError("Interrupted during legacy cleanup")
        await real_delete(document_id)  # type: ignore[arg-type]

    store.delete_by_document_id = failing_once  # type: ignore[method-assign]

    with pytest.raises(VectorStoreError, match="Interrupted during legacy cleanup"):
        await service.index_path(doc)

    # State still points to v1 so retry will re-attempt migration
    mid_rec = await state.get(str(doc.resolve()))
    assert mid_rec is not None
    assert mid_rec.identity_version == 1
    assert mid_rec.document_id == old_doc_id

    # Retry succeeds and cleans up old legacy ID
    res_retry = await service.index_path(doc)
    assert res_retry.updated_documents == 1
    new_doc_id = generate_document_id_for_source(doc)
    assert await store.get_by_document_id(old_doc_id) == []
    assert await lexical.get_by_document_id(old_doc_id) == []
    assert len(await store.get_by_document_id(new_doc_id)) == 1
    final_rec = await state.get(str(doc.resolve()))
    assert final_rec is not None
    assert final_rec.identity_version == DOCUMENT_IDENTITY_VERSION
    assert final_rec.document_id == new_doc_id


# ---------------------------------------------------------------------------
# Stage 1 Step 5: Indexing Fingerprints, Single-Read Loading, & Scoped Pruning
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fingerprint_invalidation_matrix_and_runtime_setting_stability(
    tmp_path: Path,
) -> None:
    """Verify parameter changes invalidate skip checks while runtime batch_size does not."""

    class NamedModelEmbeddingProvider(DeterministicEmbeddingProvider):
        def __init__(self, dimension: int, model_name: str) -> None:
            super().__init__(dimension=dimension)
            self.model_name = model_name

    doc = tmp_path / "fp_doc.txt"
    doc.write_text(
        "Fingerprint validation sentence repeated for chunk splitting. " * 6,
        encoding="utf-8",
    )

    state = InMemoryIndexStateStore()
    store_16 = InMemoryVectorStore(dimension=16)
    lexical = BM25LexicalIndex()

    svc_base = IndexingService(
        embedding_provider=NamedModelEmbeddingProvider(16, "model-v1"),
        vector_store=store_16,
        chunker=DeterministicChunker(chunk_size=100, chunk_overlap=20),
        state_store=state,
        batch_size=4,
        lexical_index=lexical,
        collection_name="coll_a",
    )
    res0 = await svc_base.index_path(doc)
    assert res0.indexed_documents == 1

    # Same logical params, different runtime batch_size -> MUST SKIP
    svc_runtime = IndexingService(
        embedding_provider=NamedModelEmbeddingProvider(16, "model-v1"),
        vector_store=store_16,
        chunker=DeterministicChunker(chunk_size=100, chunk_overlap=20),
        state_store=state,
        batch_size=64,
        lexical_index=lexical,
        collection_name="coll_a",
    )
    res_skip = await svc_runtime.index_path(doc)
    assert res_skip.skipped_documents == 1
    assert res_skip.updated_documents == 0

    # 1. Changed embedding model -> MUST REINDEX
    svc_model = IndexingService(
        embedding_provider=NamedModelEmbeddingProvider(16, "model-v2"),
        vector_store=store_16,
        chunker=DeterministicChunker(chunk_size=100, chunk_overlap=20),
        state_store=state,
        batch_size=4,
        lexical_index=lexical,
        collection_name="coll_a",
    )
    res_model = await svc_model.index_path(doc)
    assert res_model.updated_documents == 1
    assert (await svc_model.index_path(doc)).skipped_documents == 1

    # 2. Changed embedding dimension (with matching 32-d vector store) -> MUST REINDEX
    store_32 = InMemoryVectorStore(dimension=32)
    svc_dim = IndexingService(
        embedding_provider=NamedModelEmbeddingProvider(32, "model-v2"),
        vector_store=store_32,
        chunker=DeterministicChunker(chunk_size=100, chunk_overlap=20),
        state_store=state,
        batch_size=4,
        lexical_index=lexical,
        collection_name="coll_a",
    )
    res_dim = await svc_dim.index_path(doc)
    assert res_dim.updated_documents == 1
    assert (await svc_dim.index_path(doc)).skipped_documents == 1

    # 3. Changed chunk_size / chunk_overlap -> MUST REINDEX
    svc_chunk_size = IndexingService(
        embedding_provider=NamedModelEmbeddingProvider(32, "model-v2"),
        vector_store=store_32,
        chunker=DeterministicChunker(chunk_size=60, chunk_overlap=20),
        state_store=state,
        batch_size=4,
        lexical_index=lexical,
        collection_name="coll_a",
    )
    assert (await svc_chunk_size.index_path(doc)).updated_documents == 1

    svc_overlap = IndexingService(
        embedding_provider=NamedModelEmbeddingProvider(32, "model-v2"),
        vector_store=store_32,
        chunker=DeterministicChunker(chunk_size=60, chunk_overlap=10),
        state_store=state,
        batch_size=4,
        lexical_index=lexical,
        collection_name="coll_a",
    )
    assert (await svc_overlap.index_path(doc)).updated_documents == 1

    # 4. Changed chunker algorithm/version -> MUST REINDEX
    class UpgradedChunker(DeterministicChunker):
        CHUNKER_VERSION = 2

    svc_version = IndexingService(
        embedding_provider=NamedModelEmbeddingProvider(32, "model-v2"),
        vector_store=store_32,
        chunker=UpgradedChunker(chunk_size=60, chunk_overlap=10),
        state_store=state,
        batch_size=4,
        lexical_index=lexical,
        collection_name="coll_a",
    )
    assert (await svc_version.index_path(doc)).updated_documents == 1

    # 5. Changed target collection identity -> MUST REINDEX
    svc_coll = IndexingService(
        embedding_provider=NamedModelEmbeddingProvider(32, "model-v2"),
        vector_store=store_32,
        chunker=UpgradedChunker(chunk_size=60, chunk_overlap=10),
        state_store=state,
        batch_size=4,
        lexical_index=lexical,
        collection_name="coll_b",
    )
    assert (await svc_coll.index_path(doc)).updated_documents == 1
    assert (await svc_coll.index_path(doc)).skipped_documents == 1


@pytest.mark.asyncio
async def test_single_read_loading_and_snapshot_consistency(
    test_pipeline: tuple[IndexingService, InMemoryVectorStore, InMemoryIndexStateStore],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify files are read once per pass and state hashes match the indexed snapshot."""
    service, store, state = test_pipeline
    doc = tmp_path / "single_read.txt"
    v1_text = "Original atomic snapshot content."
    doc.write_text(v1_text, encoding="utf-8")

    read_calls = 0
    real_read_text = Path.read_text

    def spy_read_text(self: Path, *args: object, **kwargs: object) -> str:
        nonlocal read_calls
        if self.resolve() == doc.resolve():
            read_calls += 1
        return real_read_text(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "read_text", spy_read_text)

    # First index reads file exactly once
    res1 = await service.index_path(doc)
    assert res1.indexed_documents == 1
    assert read_calls == 1

    # Unchanged re-index also reads file at most once
    res2 = await service.index_path(doc)
    assert res2.skipped_documents == 1
    assert read_calls == 2

    # Simulate concurrent disk modification AFTER loader read but BEFORE chunking finishes
    v2_text = "Modified content during indexing run."
    v3_text = "Concurrently overwritten third version on disk."
    doc.write_text(v2_text, encoding="utf-8")

    orig_chunk = service._chunker.chunk

    def mutating_chunk(loaded_doc: object) -> object:
        doc.write_text(v3_text, encoding="utf-8")
        return orig_chunk(loaded_doc)  # type: ignore[arg-type]

    service._chunker.chunk = mutating_chunk  # type: ignore[method-assign]
    res3 = await service.index_path(doc)
    assert res3.updated_documents == 1

    # Stored hash and stored vector chunk content must BOTH match v2_text (no hash/content tear)
    rec = await state.get(str(doc.resolve()))
    assert rec is not None
    expected_v2_hash = hashlib.sha256(v2_text.encode("utf-8")).hexdigest()
    assert rec.content_hash == expected_v2_hash
    stored_chunks = await store.get_by_document_id(rec.document_id)
    assert len(stored_chunks) == 1
    assert stored_chunks[0].content == v2_text
    assert stored_chunks[0].content_hash == expected_v2_hash


@pytest.mark.asyncio
async def test_pruning_disabled_by_default_and_opt_in_scoping_and_failure_safety(
    tmp_path: Path,
) -> None:
    """Verify pruning is opt-in, scoped to dir & collection, and surfaces delete failures."""
    dim = 16
    provider = DeterministicEmbeddingProvider(dimension=dim)
    store = InMemoryVectorStore(dimension=dim)
    lexical = BM25LexicalIndex()
    state = InMemoryIndexStateStore()
    service_a = IndexingService(
        embedding_provider=provider,
        vector_store=store,
        state_store=state,
        lexical_index=lexical,
        collection_name="coll_a",
    )

    target_dir = tmp_path / "docs"
    sibling_dir = tmp_path / "docs_sibling"
    (target_dir / "nested").mkdir(parents=True)
    sibling_dir.mkdir()

    keep_file = target_dir / "keep.txt"
    stale_file = target_dir / "nested" / "stale.txt"
    sibling_stale = sibling_dir / "other_stale.txt"
    other_coll_stale = target_dir / "other_coll.txt"

    keep_file.write_text("Retained target document.", encoding="utf-8")
    stale_file.write_text("Target stale document.", encoding="utf-8")
    sibling_stale.write_text("Sibling directory stale document.", encoding="utf-8")
    other_coll_stale.write_text("Other collection stale document.", encoding="utf-8")

    await service_a.index_path(target_dir)
    await service_a.index_path(sibling_dir)

    # Index a separate file into collection "coll_b" using the same shared state/stores
    service_b = IndexingService(
        embedding_provider=provider,
        vector_store=store,
        state_store=state,
        lexical_index=lexical,
        collection_name="coll_b",
    )
    await service_b.index_path(other_coll_stale)

    # Now re-index target_dir excluding other_coll_stale only after deleting stale files on disk
    stale_file.unlink()
    sibling_stale.unlink()
    other_coll_stale.unlink()

    # 1. Default prune_missing=False -> detects stale_file only, deletes NOTHING
    res_no_prune = await service_a.index_path(target_dir)
    assert res_no_prune.pruned_documents == 0
    assert res_no_prune.stale_documents == [str(stale_file.resolve())]
    assert await state.get(str(stale_file.resolve())) is not None
    assert await store.count() == 4
    assert await lexical.count() == 4

    # 2. Single-file target with prune_missing=True -> rejected loudly
    with pytest.raises(ValueError, match="only supported for directory"):
        await service_a.index_path(keep_file, prune_missing=True)

    # 3. Simulated vector delete error during pruning -> surfaces error, keeps state intact
    real_delete = store.delete_by_document_id

    async def failing_delete(doc_id: object) -> None:
        raise VectorStoreError("Delete failed mid-prune")

    store.delete_by_document_id = failing_delete  # type: ignore[method-assign]
    with pytest.raises(VectorStoreError, match="Delete failed mid-prune"):
        await service_a.index_path(target_dir, prune_missing=True)
    assert await state.get(str(stale_file.resolve())) is not None
    store.delete_by_document_id = real_delete  # type: ignore[method-assign]

    # 4. Successful scoped prune_missing=True removes ONLY target_dir/coll_a missing file
    res_prune = await service_a.index_path(target_dir, prune_missing=True)
    assert res_prune.pruned_documents == 1
    assert res_prune.stale_documents == [str(stale_file.resolve())]
    assert any(
        d.file_path == str(stale_file.resolve()) and d.status == IndexingStatus.PRUNED
        for d in res_prune.documents
    )
    assert await state.get(str(stale_file.resolve())) is None
    assert await state.get(str(keep_file.resolve())) is not None
    # Sibling dir and coll_b records were NEVER touched
    assert await state.get(str(sibling_stale.resolve())) is not None
    assert await state.get(str(other_coll_stale.resolve())) is not None
    assert await store.count() == 3
    assert await lexical.count() == 3


# ---------------------------------------------------------------------------
# Stage 1 Release Blocker Remediation Tests (RF-AUD-001 through RF-AUD-007)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_legacy_shared_id_reverse_migration_and_deletes_preserve_searchable_sibling(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
) -> None:
    """Verify RF-AUD-001: migrating/deleting file_b first never strips file_a's shared chunks."""
    service, store, lexical, state = hybrid_pipeline
    shared_text = "Shared legacy content indexed under content-hash v1 ID."
    file_a = tmp_path / "alpha.txt"
    file_b = tmp_path / "beta.txt"
    file_a.write_text(shared_text, encoding="utf-8")
    file_b.write_text(shared_text, encoding="utf-8")

    content_hash = hashlib.sha256(shared_text.encode("utf-8")).hexdigest()
    old_doc_id = generate_document_id(content_hash)
    vec = await service._embedding_provider.embed_query(shared_text)

    async def _seed_legacy_shared() -> None:
        await store.clear()
        await lexical.clear()
        await state.clear()
        # Simulate v1 overwrite: single shared chunk carries file_b provenance
        shared_chunk = Chunk(
            id=uuid4(),
            document_id=old_doc_id,
            chunk_index=0,
            content=shared_text,
            token_count=9,
            content_hash=content_hash,
            metadata=ChunkMetadata(extra={"file_path": str(file_b.resolve())}),
            dense_vector=vec,
        )
        await store.upsert([shared_chunk])
        await lexical.index_chunks([shared_chunk])
        for fp in (file_a, file_b):
            await state.set(
                DocumentIndexRecord(
                    file_path=str(fp.resolve()),
                    document_id=old_doc_id,
                    content_hash=content_hash,
                    chunk_count=1,
                    identity_version=1,
                )
            )

    # Case 1: Migrate file_b (whose provenance sits on the shared chunk) FIRST
    await _seed_legacy_shared()
    res_b = await service.index_path(file_b)
    assert res_b.updated_documents == 1
    assert len(res_b.warnings) == 1
    assert "shared" in res_b.warnings[0].lower()

    # CRITICAL: file_a still points to old_doc_id and stays searchable in both stores
    rec_a = await state.get(str(file_a.resolve()))
    assert rec_a is not None and rec_a.document_id == old_doc_id
    assert len(await store.get_by_document_id(old_doc_id)) == 1
    assert len(await lexical.get_by_document_id(old_doc_id)) == 1
    lex_hits = await lexical.search("content-hash", top_k=5)
    assert {h.chunk.document_id for h in lex_hits} == {
        old_doc_id,
        generate_document_id_for_source(file_b),
    }

    # Retry migrating file_b skips cleanly without touching old_doc_id
    res_b_retry = await service.index_path(file_b)
    assert res_b_retry.skipped_documents == 1
    assert len(await store.get_by_document_id(old_doc_id)) == 1
    assert len(await lexical.get_by_document_id(old_doc_id)) == 1

    # Then migrate file_a: ambiguous provenance (file_b on chunk) stays safely preserved
    res_a = await service.index_path(file_a)
    assert res_a.updated_documents == 1
    assert len(await store.get_by_document_id(generate_document_id_for_source(file_a))) == 1
    assert len(await store.get_by_document_id(old_doc_id)) == 1

    # Case 2: delete_document(file_b) while file_a remains -> preserves old_doc_id
    await _seed_legacy_shared()
    assert await service.delete_document(file_b) is True
    assert await state.get(str(file_b.resolve())) is None
    assert await state.get(str(file_a.resolve())) is not None
    assert len(await store.get_by_document_id(old_doc_id)) == 1
    assert len(await lexical.get_by_document_id(old_doc_id)) == 1
    assert len(await lexical.search("content-hash", top_k=5)) == 1

    # Case 3: delete_document(file_a) while file_b remains -> preserves old_doc_id
    await _seed_legacy_shared()
    assert await service.delete_document(file_a) is True
    assert await state.get(str(file_a.resolve())) is None
    assert await state.get(str(file_b.resolve())) is not None
    assert len(await store.get_by_document_id(old_doc_id)) == 1
    assert len(await lexical.get_by_document_id(old_doc_id)) == 1


@pytest.mark.asyncio
async def test_pruning_skips_on_indexing_failure_disappeared_file_and_permission_errors(
    hybrid_pipeline: tuple[
        IndexingService, InMemoryVectorStore, BM25LexicalIndex, InMemoryIndexStateStore
    ],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify RF-AUD-003: failures and permission errors never trigger accidental pruning."""
    import os

    service, store, lexical, state = hybrid_pipeline
    docs = tmp_path / "docs"
    nested = docs / "restricted"
    nested.mkdir(parents=True)

    keep = docs / "keep.txt"
    gone = docs / "gone.txt"
    disappeared = docs / "disappeared.txt"
    keep.write_text("Retained valid content.", encoding="utf-8")
    gone.write_text("Already deleted before next run.", encoding="utf-8")
    disappeared.write_text("Vanishes between discover and load.", encoding="utf-8")

    await service.index_path(docs)
    assert await store.count() == 3
    assert await lexical.count() == 3

    # 1. File vanishes between discover and load -> FAILED once, no PRUNED, no deletion
    gone.unlink()
    orig_loader = service._loaders[".txt"]
    orig_load = orig_loader.load

    async def vanish_on_load(source: object, **kwargs: object) -> object:
        if Path(str(source)).resolve() == disappeared.resolve() and disappeared.exists():
            disappeared.unlink()
        return await orig_load(source, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(orig_loader, "load", vanish_on_load)
    res_vanish = await service.index_path(docs, prune_missing=True)
    monkeypatch.undo()

    assert res_vanish.is_success is False
    assert res_vanish.failed_documents == 1
    assert res_vanish.pruned_documents == 0
    assert len([d for d in res_vanish.documents if d.file_path == str(disappeared.resolve())]) == 1
    assert res_vanish.documents[0].status == IndexingStatus.FAILED
    assert await state.get(str(gone.resolve())) is not None
    assert await state.get(str(disappeared.resolve())) is not None

    # 2. Partial indexing failure (empty file present alongside missing file) -> skips pruning
    disappeared.write_text("Restored valid file.", encoding="utf-8")
    empty_bad = docs / "empty.txt"
    empty_bad.write_text("   ", encoding="utf-8")
    res_partial = await service.index_path(docs, prune_missing=True)
    assert res_partial.failed_documents == 1
    assert res_partial.pruned_documents == 0
    assert await state.get(str(gone.resolve())) is not None
    empty_bad.unlink()

    # 3. PermissionError probing a tracked file aborts pruning without deleting records
    real_stat = os.stat
    gone_targets = {
        os.path.normcase(os.path.abspath(os.fspath(gone))),
        os.path.normcase(os.fspath(gone.resolve())),
    }

    def perm_denied_stat(path: object, *args: object, **kwargs: object) -> object:
        if isinstance(path, (str, os.PathLike)):
            candidate = os.fspath(path)
            if isinstance(candidate, str) and (
                os.path.normcase(os.path.abspath(candidate)) in gone_targets
            ):
                raise PermissionError("Access denied reading file metadata")
        return real_stat(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "stat", perm_denied_stat)
    with pytest.raises(IngestionError, match="Cannot safely verify existence"):
        await service.index_path(docs, prune_missing=True)
    monkeypatch.undo()
    assert await state.get(str(gone.resolve())) is not None

    # 4. PermissionError enumerating nested directory aborts discovery & pruning cleanly
    real_walk = os.walk

    def perm_denied_walk(top: object, *args: object, **kwargs: object) -> object:
        onerror = kwargs.get("onerror")
        if callable(onerror):
            onerror(PermissionError("Access denied to nested directory"))
        return real_walk(top, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "walk", perm_denied_walk)
    with pytest.raises(IngestionError, match="Directory enumeration failed"):
        await service.index_path(docs, prune_missing=True)
    monkeypatch.undo()
    assert await state.get(str(gone.resolve())) is not None


@pytest.mark.asyncio
async def test_symlink_scope_safety_and_broken_nested_symlinks(
    test_pipeline: tuple[IndexingService, InMemoryVectorStore, InMemoryIndexStateStore],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify RF-AUD-005: escaping and broken symlinks are ignored; in-root symlinks work."""
    import os

    service, store, state = test_pipeline
    root_dir = tmp_path / "root"
    sub_dir = root_dir / "nested"
    outside_dir = tmp_path / "outside"
    root_dir.mkdir()
    sub_dir.mkdir()
    outside_dir.mkdir()

    inside_file = sub_dir / "inside.txt"
    outside_file = outside_dir / "secret.txt"
    inside_file.write_text("Authorized document inside root.", encoding="utf-8")
    outside_file.write_text("External secret outside root.", encoding="utf-8")

    # Attempt real OS symlinks first; simulate symlink resolution if Windows blocks WinError 1314
    escape_link = root_dir / "escape.txt"
    broken_link = root_dir / "broken.txt"
    internal_link = root_dir / "nested_link.txt"
    try:
        os.symlink(outside_file, escape_link)
        os.symlink(root_dir / "nonexistent_target.txt", broken_link)
        os.symlink(inside_file, internal_link)
        created_real = True
    except OSError:
        created_real = False

    if created_real:
        res = await service.index_path(root_dir)
        assert res.indexed_documents == 1
        assert await state.get(str(inside_file.resolve())) is not None
        assert await state.get(str(outside_file.resolve())) is None
    else:
        escape_link.write_text("placeholder", encoding="utf-8")
        broken_link.write_text("placeholder", encoding="utf-8")
        internal_link.write_text("placeholder", encoding="utf-8")

        real_resolve = Path.resolve
        real_is_symlink = Path.is_symlink
        real_is_file = Path.is_file

        def sim_is_symlink(self: Path) -> bool:
            if self.name in {"escape.txt", "broken.txt", "nested_link.txt"}:
                return True
            return real_is_symlink(self)

        def sim_resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "escape.txt":
                return real_resolve(outside_file)
            if self.name == "broken.txt":
                return real_resolve(root_dir / "nonexistent_target.txt")
            if self.name == "nested_link.txt":
                return real_resolve(inside_file)
            return real_resolve(self, strict=strict)

        def sim_is_file(self: Path) -> bool:
            if self == real_resolve(root_dir / "nonexistent_target.txt"):
                return False
            return real_is_file(self)

        monkeypatch.setattr(Path, "is_symlink", sim_is_symlink)
        monkeypatch.setattr(Path, "resolve", sim_resolve)
        monkeypatch.setattr(Path, "is_file", sim_is_file)

        res = await service.index_path(root_dir)
        monkeypatch.undo()

        assert res.indexed_documents == 1
        assert await state.get(str(inside_file.resolve())) is not None
        assert await state.get(str(outside_file.resolve())) is None


@pytest.mark.asyncio
async def test_cross_store_partial_batch_state_failure_rollback_failure_and_journal_recovery(
    tmp_path: Path,
) -> None:
    """Verify RF-AUD-004: partial batch upsert, state_store failure, rollback error, & journal."""
    from ragforge.adapters.state import JsonFileIndexStateStore

    dim = 16
    provider = DeterministicEmbeddingProvider(dimension=dim)
    store = InMemoryVectorStore(dimension=dim)
    lexical = BM25LexicalIndex(index_file=tmp_path / "bm25.json")
    state_file = tmp_path / "state.json"
    state = JsonFileIndexStateStore(file_path=state_file)
    chunker = DeterministicChunker(chunk_size=50, chunk_overlap=10)
    service = IndexingService(
        embedding_provider=provider,
        vector_store=store,
        chunker=chunker,
        state_store=state,
        batch_size=1,
        lexical_index=lexical,
        collection_name="recovery_coll",
    )

    doc_file = tmp_path / "multi.txt"
    doc_file.write_text(
        "Alpha chunk sentence one for multi batching.\n\n"
        "Beta chunk sentence two for multi batching.",
        encoding="utf-8",
    )

    # 1. Partial single-call batch apply + failure inside vector_store.upsert -> full rollback
    real_upsert = store.upsert
    chunk_count_before = await store.count()
    assert chunk_count_before == 0

    async def partial_failing_upsert(chunks: object) -> None:
        chunk_seq = list(chunks)  # type: ignore[arg-type]
        if len(store._storage) >= 1:
            # Partial mutate before raising inside second call
            raise VectorStoreError("Partial vector upsert failure")
        await real_upsert(chunk_seq)

    store.upsert = partial_failing_upsert  # type: ignore[method-assign]
    with pytest.raises(VectorStoreError, match="Partial vector upsert failure"):
        await service.index_path(doc_file)
    store.upsert = real_upsert  # type: ignore[method-assign]
    assert await store.count() == 0
    assert await lexical.count() == 0

    # Succeed initial index (v1)
    res1 = await service.index_path(doc_file)
    assert res1.indexed_documents == 1
    assert await store.count() >= 2
    v1_hash = res1.documents[0].content_hash
    v1_ids = {c.id for c in store._storage.values()}

    # 2. Failure during state_store.set AFTER vector & lexical upserts:
    #    last recoverable v1 copy MUST remain untouched in vector & lexical stores!
    doc_file.write_text(
        "Gamma updated version two text with distinct tokens.\n\nDelta paragraph two.",
        encoding="utf-8",
    )
    real_state_set = state.set

    async def failing_state_set(rec: DocumentIndexRecord) -> None:
        raise OSError("Simulated disk full writing state")

    state.set = failing_state_set  # type: ignore[method-assign]
    with pytest.raises(OSError, match="Simulated disk full writing state"):
        await service.index_path(doc_file)
    state.set = real_state_set  # type: ignore[method-assign]

    # v1 state and v1 vectors/lexical MUST still be intact; v2 vectors/lexical rolled back!
    rec_after_state_fail = await state.get(str(doc_file.resolve()))
    assert rec_after_state_fail is not None
    assert rec_after_state_fail.content_hash == v1_hash
    assert {c.id for c in store._storage.values()} == v1_ids
    assert await lexical.count() == len(v1_ids)

    # 3. Retry succeeds cleanly
    res2 = await service.index_path(doc_file)
    assert res2.updated_documents == 1
    v2_ids = {c.id for c in store._storage.values()}
    assert v2_ids.isdisjoint(v1_ids)

    # 4. Rollback failure itself is handled cleanly without masking original cause
    doc_file.write_text("Epsilon v3 text.\n\nZeta paragraph.", encoding="utf-8")
    real_lex_index = lexical.index_chunks
    real_vec_delete = store.delete_by_chunk_id

    async def fail_lex(chunks: object) -> None:
        raise RuntimeError("Primary lexical outage")

    async def fail_rollback_delete(cid: object) -> bool:
        raise VectorStoreError("Secondary rollback outage")

    lexical.index_chunks = fail_lex  # type: ignore[method-assign]
    store.delete_by_chunk_id = fail_rollback_delete  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="Primary lexical outage"):
        await service.index_path(doc_file)
    lexical.index_chunks = real_lex_index  # type: ignore[method-assign]
    store.delete_by_chunk_id = real_vec_delete  # type: ignore[method-assign]

    # 5. Simulated crash between state commit and cleanup via persisted .journal.json ->
    #    reconciled automatically on next run even when doc itself is skipped!
    res3 = await service.index_path(doc_file)
    assert res3.updated_documents == 1

    orphaned_chunk = Chunk(
        id=uuid4(),
        document_id=res3.documents[0].document_id,
        chunk_index=99,
        content="Orphaned chunk left behind by simulated crash during cleanup.",
        token_count=9,
        content_hash="orphan_hash",
        dense_vector=await provider.embed_query("orphan"),
    )
    await store.upsert([orphaned_chunk])
    await lexical.index_chunks([orphaned_chunk])

    import json as _json

    journal_path = state_file.with_suffix(".journal.json")
    journal_path.write_text(
        _json.dumps(
            {
                "version": 1,
                "collection_name": "recovery_coll",
                "delete_document_ids": [],
                "delete_vector_chunk_ids": [str(orphaned_chunk.id)],
                "delete_lexical_chunk_ids": [str(orphaned_chunk.id)],
            }
        ),
        encoding="utf-8",
    )
    # Next run with unchanged doc skips doc_file AND replays journal cleanup!
    res4 = await service.index_path(doc_file)
    assert res4.skipped_documents == 1
    assert await store.get(orphaned_chunk.id) is None
    assert await lexical.get(orphaned_chunk.id) is None
    assert not journal_path.exists()


@pytest.mark.asyncio
async def test_fingerprint_disables_skip_for_opaque_custom_components_and_cleans_alias_keys(
    tmp_path: Path,
) -> None:
    """Verify opaque custom components disable skip and alias keys clean up safely."""
    from ragforge.domain.enums import MimeType
    from ragforge.domain.models import Document
    from ragforge.ports.chunkers import BaseChunker
    from ragforge.ports.embeddings import BaseEmbeddingProvider
    from ragforge.ports.loaders import BaseDocumentLoader

    doc_file = tmp_path / "CustomFile.txt"
    doc_file.write_text("Custom component fingerprint check content.", encoding="utf-8")

    # 1. Custom provider without model_name or fingerprint_payload() -> fingerprint is None
    class NamelessProvider(BaseEmbeddingProvider):
        @property
        def dimension(self) -> int:
            return 8

        async def embed_texts(self, texts: object) -> list[list[float]]:
            return [[0.1] * 8 for _ in list(texts)]  # type: ignore[arg-type]

        async def embed_query(self, query: str) -> list[float]:
            return [0.1] * 8

    svc_nameless = IndexingService(
        embedding_provider=NamelessProvider(),
        vector_store=InMemoryVectorStore(dimension=8),
    )
    assert svc_nameless.compute_indexing_fingerprint() is None
    r1 = await svc_nameless.index_path(doc_file)
    r2 = await svc_nameless.index_path(doc_file)
    assert r1.indexed_documents == 1
    # Never skips blindly when fingerprint is unavailable
    assert r2.updated_documents == 1
    assert r2.skipped_documents == 0

    # 2. Custom BaseChunker without fingerprint_payload() -> fingerprint is None
    class BareChunker(BaseChunker):
        def chunk(self, document: Document) -> list[Chunk]:
            return DeterministicChunker().chunk(document)

    svc_bare_chunker = IndexingService(
        embedding_provider=DeterministicEmbeddingProvider(dimension=8),
        vector_store=InMemoryVectorStore(dimension=8),
        chunker=BareChunker(),
    )
    assert svc_bare_chunker.compute_indexing_fingerprint() is None

    # 3. Custom BaseDocumentLoader without fingerprint_payload() -> fingerprint is None
    class BareLoader(BaseDocumentLoader):
        async def load(self, source: object, **kwargs: object) -> Document:
            return Document(
                title="Bare",
                source_type=MimeType.PLAIN_TEXT,
                content_hash="abc",
                raw_content="Bare content",
            )

    svc_bare_loader = IndexingService(
        embedding_provider=DeterministicEmbeddingProvider(dimension=8),
        vector_store=InMemoryVectorStore(dimension=8),
        loaders={".txt": BareLoader()},
    )
    assert svc_bare_loader.compute_indexing_fingerprint() is None

    # 4. Opaque callable counter instances on DeterministicChunker -> fingerprint is None
    class ScaleCounter:
        def __init__(self, scale: int) -> None:
            self.scale = scale

        def __call__(self, text: str) -> int:
            return max(1, len(text) // self.scale)

    svc_opaque_counter = IndexingService(
        embedding_provider=DeterministicEmbeddingProvider(dimension=8),
        vector_store=InMemoryVectorStore(dimension=8),
        chunker=DeterministicChunker(token_counter=ScaleCounter(2)),
    )
    assert svc_opaque_counter.compute_indexing_fingerprint() is None

    # 5. Stale alias state key cleaned up safely for non-canonical path segments (all OSes)
    #    and differing casing (Windows case-insensitive filesystems).
    import os

    resolved_str = str(doc_file.resolve())
    dot_alias = os.path.join(str(doc_file.parent.resolve()), ".", doc_file.name)
    assert dot_alias != resolved_str

    state = InMemoryIndexStateStore()
    store = InMemoryVectorStore(dimension=8)
    svc_norm = IndexingService(
        embedding_provider=DeterministicEmbeddingProvider(dimension=8),
        vector_store=store,
        state_store=state,
    )
    await state.set(
        DocumentIndexRecord(
            file_path=dot_alias,
            document_id=generate_document_id_for_source(doc_file),
            content_hash="old_hash",
            chunk_count=1,
            identity_version=DOCUMENT_IDENTITY_VERSION,
        )
    )
    res_alias = await svc_norm.index_path(doc_file)
    assert res_alias.updated_documents == 1
    assert await state.get(resolved_str) is not None
    assert await state.get(dot_alias) is None

    if os.name == "nt":
        case_alias = (
            resolved_str.lower() if resolved_str != resolved_str.lower() else resolved_str.upper()
        )
        if case_alias != resolved_str:
            case_state = InMemoryIndexStateStore()
            svc_case = IndexingService(
                embedding_provider=DeterministicEmbeddingProvider(dimension=8),
                vector_store=InMemoryVectorStore(dimension=8),
                state_store=case_state,
            )
            await case_state.set(
                DocumentIndexRecord(
                    file_path=case_alias,
                    document_id=generate_document_id_for_source(doc_file),
                    content_hash="old_hash",
                    chunk_count=1,
                    identity_version=DOCUMENT_IDENTITY_VERSION,
                )
            )
            res_case = await svc_case.index_path(doc_file)
            assert res_case.updated_documents == 1
            assert await case_state.get(resolved_str) is not None
            assert await case_state.get(case_alias) is None


# ---------------------------------------------------------------------------
# RF-VER-001 through RF-VER-006 Targeted Regression Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_journal_recovery_failure_preservation_validation_and_collection_isolation(
    tmp_path: Path,
) -> None:
    """Verify RF-VER-001/002: retryable/corrupt journals, overwrite guard, & collection safety."""
    import json as _json

    from ragforge.adapters.state import JsonFileIndexStateStore
    from ragforge.domain.exceptions import CorruptPersistenceError, PersistenceError

    dim = 16
    provider = DeterministicEmbeddingProvider(dimension=dim)
    store_a = InMemoryVectorStore(dimension=dim)
    store_b = InMemoryVectorStore(dimension=dim)
    lexical_a = BM25LexicalIndex(index_file=tmp_path / "lex_a.json")
    lexical_b = BM25LexicalIndex(index_file=tmp_path / "lex_b.json")
    state_file = tmp_path / "shared_state.json"
    state_a = JsonFileIndexStateStore(file_path=state_file)
    state_b = JsonFileIndexStateStore(file_path=state_file)

    svc_a = IndexingService(
        embedding_provider=provider,
        vector_store=store_a,
        state_store=state_a,
        lexical_index=lexical_a,
        collection_name="coll_a",
    )
    svc_b = IndexingService(
        embedding_provider=provider,
        vector_store=store_b,
        state_store=state_b,
        lexical_index=lexical_b,
        collection_name="coll_b",
    )

    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    doc_a = dir_a / "a.txt"
    doc_b = dir_b / "b.txt"
    doc_a.write_text("Collection A initial text.", encoding="utf-8")
    doc_b.write_text("Collection B initial text.", encoding="utf-8")

    await svc_a.index_path(doc_a)
    await svc_b.index_path(doc_b)

    # 1. Seed a pending journal for coll_a with two chunk deletions
    orphan_1 = Chunk(
        id=uuid4(),
        document_id=generate_document_id_for_source(doc_a),
        chunk_index=10,
        content="Orphan 1 in coll_a",
        token_count=4,
        content_hash="o1",
        dense_vector=await provider.embed_query("o1"),
    )
    orphan_2 = Chunk(
        id=uuid4(),
        document_id=generate_document_id_for_source(doc_a),
        chunk_index=11,
        content="Orphan 2 in coll_a",
        token_count=4,
        content_hash="o2",
        dense_vector=await provider.embed_query("o2"),
    )
    await store_a.upsert([orphan_1, orphan_2])
    await lexical_a.index_chunks([orphan_1, orphan_2])

    journal_a = svc_a._journal_path()
    assert journal_a is not None
    svc_a._write_journal_file(
        journal_a,
        {
            "delete_vector_document_ids": [],
            "delete_lexical_document_ids": [],
            "delete_vector_chunk_ids": [str(orphan_1.id), str(orphan_2.id)],
            "delete_lexical_chunk_ids": [str(orphan_1.id), str(orphan_2.id)],
        },
    )
    assert journal_a.exists()

    # 2. coll_b sharing state_file indexes & updates without touching/deleting coll_a's journal!
    doc_b.write_text("Collection B updated text.", encoding="utf-8")
    res_b = await svc_b.index_path(doc_b)
    assert res_b.updated_documents == 1
    assert journal_a.exists()
    assert await store_a.get(orphan_1.id) is not None

    # Even a legacy-named .journal.json tagged with collection_name="coll_a" is ignored by coll_b
    legacy_named = state_file.with_suffix(".journal.json")
    svc_a._write_journal_file(
        legacy_named,
        {
            "delete_vector_document_ids": [],
            "delete_lexical_document_ids": [],
            "delete_vector_chunk_ids": [],
            "delete_lexical_chunk_ids": [],
        },
    )
    doc_b.write_text("Collection B third version.", encoding="utf-8")
    assert (await svc_b.index_path(doc_b)).updated_documents == 1
    assert legacy_named.exists()
    legacy_named.unlink()

    # 3. Attempt overwrite existing unreconciled journal -> refused with PersistenceError
    with pytest.raises(PersistenceError, match="unreconciled transaction journal"):
        svc_a._write_journal(
            {
                "delete_vector_document_ids": [],
                "delete_lexical_document_ids": [],
                "delete_vector_chunk_ids": [str(uuid4())],
                "delete_lexical_chunk_ids": [],
            }
        )

    # 4. Partial replay failure preserves remaining journal for repeated restart retry!
    real_del = store_a.delete_by_chunk_id
    fail_second = True

    async def fail_on_second_chunk(cid: UUID) -> bool:
        nonlocal fail_second
        if cid == orphan_2.id and fail_second:
            fail_second = False
            raise VectorStoreError("Transient outage deleting orphan_2")
        return await real_del(cid)

    store_a.delete_by_chunk_id = fail_on_second_chunk  # type: ignore[method-assign]
    with pytest.raises(VectorStoreError, match="Transient outage"):
        await svc_a.index_path(doc_a)
    store_a.delete_by_chunk_id = real_del  # type: ignore[method-assign]

    # CRITICAL: orphan_1 completed, orphan_2 failed -> journal MUST survive with orphan_2!
    assert await store_a.get(orphan_1.id) is None
    assert await store_a.get(orphan_2.id) is not None
    assert journal_a.exists()
    saved_after_fail = _json.loads(journal_a.read_text(encoding="utf-8"))
    assert str(orphan_1.id) not in saved_after_fail["delete_vector_chunk_ids"]
    assert str(orphan_2.id) in saved_after_fail["delete_vector_chunk_ids"]

    # Subsequent retry completes remaining cleanup and removes journal!
    res_retry = await svc_a.index_path(doc_a)
    assert res_retry.skipped_documents == 1
    assert await store_a.get(orphan_2.id) is None
    assert await lexical_a.get(orphan_1.id) is None
    assert await lexical_a.get(orphan_2.id) is None
    assert not journal_a.exists()

    # 5. Corrupt JSON, bad UUID, unsupported version, and legacy missing collection_name
    #    must fail closed with CorruptPersistenceError AND preserve original bytes!
    bad_payloads = [
        "{corrupt json!",
        _json.dumps(
            {
                "version": 1,
                "collection_name": "coll_a",
                "delete_vector_chunk_ids": ["not-a-uuid"],
            }
        ),
        _json.dumps({"version": 99, "collection_name": "coll_a"}),
        _json.dumps(
            {
                "version": 1,
                "delete_vector_chunk_ids": [str(uuid4())],
            }
        ),
    ]
    for raw_bad in bad_payloads:
        journal_a.write_text(raw_bad, encoding="utf-8")
        with pytest.raises(CorruptPersistenceError):
            await svc_a.index_path(doc_a)
        assert journal_a.read_text(encoding="utf-8") == raw_bad
    journal_a.unlink()


@pytest.mark.asyncio
async def test_multi_doc_state_persistence_and_partial_cleanup_recovery(
    tmp_path: Path,
) -> None:
    """Verify RF-VER-003: multi-doc state fail & doc1-cleaned/doc2-failed preserve consistency."""
    from ragforge.adapters.state import JsonFileIndexStateStore

    dim = 16
    provider = DeterministicEmbeddingProvider(dimension=dim)
    store = InMemoryVectorStore(dimension=dim)
    lexical = BM25LexicalIndex(index_file=tmp_path / "bm25.json")
    state_file = tmp_path / "state.json"
    state = JsonFileIndexStateStore(file_path=state_file)
    service = IndexingService(
        embedding_provider=provider,
        vector_store=store,
        chunker=DeterministicChunker(chunk_size=100, chunk_overlap=20),
        state_store=state,
        lexical_index=lexical,
        collection_name="multi_coll",
    )

    doc1 = tmp_path / "01_first.txt"
    doc2 = tmp_path / "02_second.txt"
    doc1.write_text("Doc 1 v1 initial content.", encoding="utf-8")
    doc2.write_text("Doc 2 v1 initial content.", encoding="utf-8")
    await service.index_path(tmp_path)

    old1_hash = (await state.get(str(doc1.resolve()))).content_hash  # type: ignore[union-attr]
    old2_hash = (await state.get(str(doc2.resolve()))).content_hash  # type: ignore[union-attr]
    old1_cid = (await store.get_by_document_id(generate_document_id_for_source(doc1)))[0].id
    old2_cid = (await store.get_by_document_id(generate_document_id_for_source(doc2)))[0].id

    # Part A: doc2 fails during state_store.set after doc1 state persisted cleanly
    doc1.write_text("Doc 1 v2 updated content.", encoding="utf-8")
    doc2.write_text("Doc 2 v2 updated content.", encoding="utf-8")
    real_set = state.set
    set_calls = 0

    async def fail_second_set(rec: DocumentIndexRecord) -> None:
        nonlocal set_calls
        set_calls += 1
        if set_calls == 2:
            raise OSError("Simulated failure writing doc2 state")
        await real_set(rec)

    state.set = fail_second_set  # type: ignore[method-assign]
    with pytest.raises(OSError, match="Simulated failure writing doc2 state"):
        await service.index_path(tmp_path)
    state.set = real_set  # type: ignore[method-assign]

    # Clean restore reverted doc1 & doc2 to v1 and rolled back v2 chunks
    assert (await state.get(str(doc1.resolve()))).content_hash == old1_hash  # type: ignore[union-attr]
    assert (await state.get(str(doc2.resolve()))).content_hash == old2_hash  # type: ignore[union-attr]
    assert await store.get(old1_cid) is not None
    assert await store.get(old2_cid) is not None
    assert await store.count() == 2 and await lexical.count() == 2

    # Retry succeeds and leaves both at v2
    assert (await service.index_path(tmp_path)).updated_documents == 2
    v2_1_cid = (await store.get_by_document_id(generate_document_id_for_source(doc1)))[0].id
    v2_2_cid = (await store.get_by_document_id(generate_document_id_for_source(doc2)))[0].id

    # Part B: Double-fault during state_store.set (doc2 fails AND restoring doc1 also fails)
    # State keeps v2 for doc1 -> doc1's v2 chunks MUST NOT be wiped out from under doc1's state!
    doc1.write_text("Doc 1 v3 text.", encoding="utf-8")
    doc2.write_text("Doc 2 v3 text.", encoding="utf-8")
    calls_b = 0

    async def fail_doc2_and_restore(rec: DocumentIndexRecord) -> None:
        nonlocal calls_b
        calls_b += 1
        if calls_b >= 2:
            raise OSError("Disk read-only after doc1 persisted")
        await real_set(rec)

    state.set = fail_doc2_and_restore  # type: ignore[method-assign]
    with pytest.raises(OSError, match="Disk read-only"):
        await service.index_path(tmp_path)
    state.set = real_set  # type: ignore[method-assign]

    rec1_after_df = await state.get(str(doc1.resolve()))
    assert rec1_after_df is not None
    v3_1_cid = [
        c.id
        for c in await store.get_by_document_id(rec1_after_df.document_id)
        if c.content_hash == rec1_after_df.content_hash
    ]
    assert len(v3_1_cid) == 1
    assert await lexical.get(v3_1_cid[0]) is not None
    assert (await service.index_path(tmp_path)).updated_documents == 1
    v2_1_cid = (await store.get_by_document_id(generate_document_id_for_source(doc1)))[0].id
    v2_2_cid = (await store.get_by_document_id(generate_document_id_for_source(doc2)))[0].id

    # Part C: Cleanup succeeds on doc1 (v2_1_cid deleted!) and fails BEFORE deleting doc2 (v2_2_cid)
    doc1.write_text("Doc 1 v4 text.", encoding="utf-8")
    doc2.write_text("Doc 2 v4 text.", encoding="utf-8")
    v4_1_hash = hashlib.sha256(b"Doc 1 v4 text.").hexdigest()
    v2_2_hash = hashlib.sha256(b"Doc 2 v3 text.").hexdigest()

    real_del = store.delete_by_chunk_id

    async def fail_on_doc2_cleanup(cid: UUID) -> bool:
        if cid == v2_2_cid:
            raise VectorStoreError("Cleanup failure on doc2 stale chunk")
        return await real_del(cid)

    store.delete_by_chunk_id = fail_on_doc2_cleanup  # type: ignore[method-assign]
    with pytest.raises(VectorStoreError, match="Cleanup failure on doc2"):
        await service.index_path(tmp_path)
    store.delete_by_chunk_id = real_del  # type: ignore[method-assign]

    # CRITICAL: doc1's old chunk v2_1_cid WAS deleted -> doc1 MUST stay at v4 state (not reverted!)
    assert await store.get(v2_1_cid) is None
    assert (await state.get(str(doc1.resolve()))).content_hash == v4_1_hash  # type: ignore[union-attr]
    # CRITICAL: doc2's old chunk v2_2_cid was NOT deleted -> doc2 safely stays at v3 for retry!
    assert await store.get(v2_2_cid) is not None
    assert (await state.get(str(doc2.resolve()))).content_hash == v2_2_hash  # type: ignore[union-attr]

    # Retry skips doc1 cleanly and finishes doc2!
    res_recover = await service.index_path(tmp_path)
    assert res_recover.skipped_documents == 1
    assert res_recover.updated_documents == 1
    assert await store.get(v2_2_cid) is None
    assert await store.count() == 2 and await lexical.count() == 2


@pytest.mark.asyncio
async def test_directory_symlinks_cycles_external_and_top_level_permission_error(
    test_pipeline: tuple[IndexingService, InMemoryVectorStore, InMemoryIndexStateStore],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify RF-VER-004: internal dir symlinks, cycles, escaping dirs, and top-level errors."""
    import os

    service, store, state = test_pipeline
    root_dir = tmp_path / "root"
    sub_dir = root_dir / "real_sub"
    outside_dir = tmp_path / "outside_dir"
    root_dir.mkdir()
    sub_dir.mkdir()
    outside_dir.mkdir()

    inside_doc = sub_dir / "inside.txt"
    outside_doc = outside_dir / "outside.txt"
    inside_doc.write_text("Inside subdir document.", encoding="utf-8")
    outside_doc.write_text("Outside subdir document.", encoding="utf-8")

    # 1. Top-level PermissionError raises IngestionError, NOT DocumentNotFoundError
    real_stat = os.stat
    root_targets = {
        os.path.normcase(os.path.abspath(os.fspath(root_dir))),
        os.path.normcase(os.fspath(root_dir.resolve())),
    }

    def deny_root_stat(p: object, *args: object, **kwargs: object) -> object:
        if isinstance(p, (str, os.PathLike)):
            candidate = os.fspath(p)
            if isinstance(candidate, str) and (
                os.path.normcase(os.path.abspath(candidate)) in root_targets
            ):
                raise PermissionError("Access denied on root directory")
        return real_stat(p, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "stat", deny_root_stat)
    with pytest.raises(IngestionError, match="Cannot access indexing target path"):
        discover_documents(root_dir)
    monkeypatch.undo()

    # 2. Internal directory symlink, cycle symlink, escaping dir symlink, broken link
    try:
        os.symlink(sub_dir, root_dir / "internal_dir_link", target_is_directory=True)
        os.symlink(root_dir, sub_dir / "cycle_to_root", target_is_directory=True)
        os.symlink(outside_dir, root_dir / "external_dir_link", target_is_directory=True)
        os.symlink(root_dir / "missing_sub", root_dir / "broken_dir_link", target_is_directory=True)
        real_symlinks_created = True
    except OSError:
        real_symlinks_created = False

    if real_symlinks_created:
        discovered = discover_documents(root_dir)
        assert discovered == [inside_doc.resolve()]
    else:
        # Platform fallback on unprivileged Windows (WinError 1314): simulate os.walk & resolve
        internal_alias = root_dir / "internal_dir_link"
        cycle_link = sub_dir / "cycle_to_root"
        external_alias = root_dir / "external_dir_link"
        broken_dir = root_dir / "broken_dir_link"
        broken_missing_resolved = root_dir / "_broken_missing_target"

        real_resolve = Path.resolve
        real_os_walk = os.walk

        def sim_walk(top: object, **kwargs: object) -> object:
            yield (
                str(root_dir),
                ["broken_dir_link", "external_dir_link", "internal_dir_link", "real_sub"],
                [],
            )
            # Only internal_dir_link / real_sub should be descended into after filter
            yield (str(internal_alias), ["cycle_to_root"], ["inside.txt"])

        def sim_resolve(self: Path, strict: bool = False) -> Path:
            if self == internal_alias:
                return real_resolve(sub_dir)
            if self == cycle_link:
                return real_resolve(root_dir)
            if self == external_alias:
                return real_resolve(outside_dir)
            if self == broken_dir:
                return broken_missing_resolved
            if self.parent == internal_alias and self.name == "inside.txt":
                return real_resolve(inside_doc)
            return real_resolve(self, strict=strict)

        def sim_stat(p: object, *args: object, **kwargs: object) -> object:
            if Path(str(p)) == broken_missing_resolved:
                raise FileNotFoundError("Broken symlink target")
            return real_stat(p, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(os, "walk", sim_walk)
        monkeypatch.setattr(Path, "resolve", sim_resolve)
        monkeypatch.setattr(os, "stat", sim_stat)
        discovered = discover_documents(root_dir)
        monkeypatch.undo()

        assert discovered == [inside_doc.resolve()]
        _ = real_os_walk


@pytest.mark.asyncio
async def test_fingerprint_rejects_non_json_native_and_tracks_partial_lexical_writes(
    tmp_path: Path,
) -> None:
    """Verify non-JSON-native payloads disable skip and partial lexical write rolls back."""

    class NonJsonProvider(DeterministicEmbeddingProvider):
        def fingerprint_payload(self) -> dict[str, object]:
            return {
                "provider": "custom.NonJsonProvider",
                "dimension": self.dimension,
                "opaque_handle": object(),
            }

    class NanFloatProvider(DeterministicEmbeddingProvider):
        def fingerprint_payload(self) -> dict[str, object]:
            return {
                "provider": "custom.NanFloatProvider",
                "dimension": self.dimension,
                "bad_float": float("nan"),
            }

    doc = tmp_path / "rf006.txt"
    doc.write_text(
        "Chunk one content sentence here.\n\nChunk two content sentence here.",
        encoding="utf-8",
    )

    store_bad = InMemoryVectorStore(dimension=8)
    svc_bad = IndexingService(
        embedding_provider=NonJsonProvider(dimension=8),
        vector_store=store_bad,
    )
    assert svc_bad.compute_indexing_fingerprint() is None
    assert (await svc_bad.index_path(doc)).indexed_documents == 1
    assert (await svc_bad.index_path(doc)).updated_documents == 1

    svc_nan = IndexingService(
        embedding_provider=NanFloatProvider(dimension=8),
        vector_store=InMemoryVectorStore(dimension=8),
    )
    assert svc_nan.compute_indexing_fingerprint() is None

    # Partial multi-batch lexical failure tracks attempted_lexical_chunk_ids accurately
    store = InMemoryVectorStore(dimension=16)
    lexical = BM25LexicalIndex(index_file=tmp_path / "bm25_partial.json")
    service = IndexingService(
        embedding_provider=DeterministicEmbeddingProvider(dimension=16),
        vector_store=store,
        chunker=DeterministicChunker(chunk_size=45, chunk_overlap=5),
        state_store=InMemoryIndexStateStore(),
        batch_size=1,
        lexical_index=lexical,
    )

    real_lex_index = lexical.index_chunks
    lex_batches = 0

    async def fail_second_lex_batch(chunks: object) -> None:
        nonlocal lex_batches
        lex_batches += 1
        if lex_batches == 2:
            raise RuntimeError("Simulated lexical failure on batch 2")
        await real_lex_index(chunks)  # type: ignore[arg-type]

    lexical.index_chunks = fail_second_lex_batch  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="Simulated lexical failure on batch 2"):
        await service.index_path(doc)
    lexical.index_chunks = real_lex_index  # type: ignore[method-assign]

    assert await store.count() == 0
    assert await lexical.count() == 0


@pytest.mark.parametrize("blank_name", ["", "   ", "\t\n"])
def test_journal_path_rejects_blank_collection_name(tmp_path: Path, blank_name: str) -> None:
    """_journal_path rejects empty/whitespace collection names."""
    from ragforge.adapters.state import JsonFileIndexStateStore

    svc = IndexingService(
        embedding_provider=DeterministicEmbeddingProvider(dimension=16),
        vector_store=InMemoryVectorStore(dimension=16),
        state_store=JsonFileIndexStateStore(tmp_path / "index_state.json"),
        collection_name=blank_name,
    )
    with pytest.raises(ValueError, match="collection_name"):
        svc._journal_path()
