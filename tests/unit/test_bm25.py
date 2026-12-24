"""Unit tests for Okapi BM25 lexical search index adapter."""

import json
from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest

from ragforge.adapters.lexical import BM25LexicalIndex, tokenize
from ragforge.adapters.lexical.bm25 import LEXICAL_INDEX_SCHEMA_VERSION
from ragforge.domain.exceptions import CorruptPersistenceError, PersistenceError
from ragforge.domain.models import Chunk, ChunkMetadata


def _create_chunk(
    content: str,
    doc_id: UUID | None = None,
    chunk_id: UUID | None = None,
    extra: dict | None = None,
) -> Chunk:
    """Helper creating a domain Chunk instance for lexical indexing tests."""
    c_id = chunk_id or uuid4()
    d_id = doc_id or uuid4()
    metadata = ChunkMetadata(extra=extra or {})
    return Chunk(
        id=c_id,
        document_id=d_id,
        chunk_index=0,
        content=content,
        token_count=len(content.split()),
        content_hash=f"hash-{c_id}",
        metadata=metadata,
    )


class TestBM25LexicalIndex:
    """Test suite verifying BM25LexicalIndex indexing, scoring, filtering, and lifecycle."""

    def test_invalid_init_parameters(self) -> None:
        """Verify constructor validates k1 and b parameters."""
        with pytest.raises(ValueError, match="k1 cannot be negative"):
            BM25LexicalIndex(k1=-0.5)

        with pytest.raises(ValueError, match="b must be between 0.0 and 1.0"):
            BM25LexicalIndex(b=-0.1)

        with pytest.raises(ValueError, match="b must be between 0.0 and 1.0"):
            BM25LexicalIndex(b=1.2)

    @pytest.mark.asyncio
    async def test_empty_index_returns_empty_list(self) -> None:
        """Searching an unpopulated index returns an empty list without error."""
        index = BM25LexicalIndex()
        assert await index.count() == 0
        assert len(index) == 0

        results = await index.search("python programming", top_k=5)
        assert results == []

    @pytest.mark.asyncio
    async def test_single_document_exact_match(self) -> None:
        """Indexing a single chunk and querying an exact term retrieves it with correct schema."""
        index = BM25LexicalIndex()
        chunk = _create_chunk("Deep learning architectures require massive training datasets.")
        await index.index_chunks([chunk])

        assert await index.count() == 1
        stored = await index.get(chunk.id)
        assert stored is not None
        assert stored.id == chunk.id

        results = await index.search("architectures", top_k=10)
        assert len(results) == 1
        item = results[0]
        assert item.chunk.id == chunk.id
        assert item.score > 0.0
        assert item.lexical_score == item.score
        assert item.dense_score is None
        assert item.retrieval_type == "lexical"
        assert item.rank == 1

    @pytest.mark.asyncio
    async def test_multi_term_query_ranking(self) -> None:
        """Multi-term queries reward documents matching more query terms."""
        index = BM25LexicalIndex()
        c1 = _create_chunk("neural network optimization methods")
        c2 = _create_chunk("database query optimization techniques")
        c3 = _create_chunk("unrelated cooking recipes for dinner")
        await index.index_chunks([c1, c2, c3])

        results = await index.search("neural network optimization", top_k=5)
        assert len(results) == 2
        # c1 matches all 3 terms; c2 matches only 1 term ("optimization")
        assert results[0].chunk.id == c1.id
        assert results[1].chunk.id == c2.id
        assert results[0].score > results[1].score

    @pytest.mark.asyncio
    async def test_case_normalization(self) -> None:
        """Query and index terms match regardless of casing."""
        index = BM25LexicalIndex()
        chunk = _create_chunk("Python and Rust provide high performance.")
        await index.index_chunks([chunk])

        res_lower = await index.search("python", top_k=5)
        res_upper = await index.search("PYTHON", top_k=5)
        res_mixed = await index.search("PyThOn", top_k=5)

        assert len(res_lower) == 1
        assert len(res_upper) == 1
        assert len(res_mixed) == 1
        assert res_lower[0].score == pytest.approx(res_upper[0].score)
        assert res_lower[0].score == pytest.approx(res_mixed[0].score)

    @pytest.mark.asyncio
    async def test_punctuation_normalization(self) -> None:
        """Punctuation differences do not prevent term matching."""
        index = BM25LexicalIndex()
        chunk = _create_chunk("Hello, world! Welcome to RAGForge; ready for search?")
        await index.index_chunks([chunk])

        results = await index.search("world ragforge search", top_k=5)
        assert len(results) == 1
        assert results[0].chunk.id == chunk.id

    @pytest.mark.asyncio
    async def test_unknown_query_terms(self) -> None:
        """Unknown terms do not match; queries with mixed terms score only known terms."""
        index = BM25LexicalIndex()
        chunk = _create_chunk("Vector database indexing with embeddings.")
        await index.index_chunks([chunk])

        # All unknown
        assert await index.search("astronaut spaceship", top_k=5) == []

        # Partially unknown
        results = await index.search("database astronaut", top_k=5)
        assert len(results) == 1
        assert results[0].chunk.id == chunk.id

    @pytest.mark.asyncio
    async def test_ranking_by_bm25_score(self) -> None:
        """Documents with higher term frequency rank ahead of documents with lower frequency."""
        index = BM25LexicalIndex()
        c1 = _create_chunk("hybrid hybrid hybrid retrieval approach")
        c2 = _create_chunk("hybrid search technique with vector store")
        await index.index_chunks([c1, c2])

        results = await index.search("hybrid", top_k=5)
        assert len(results) == 2
        assert results[0].chunk.id == c1.id
        assert results[1].chunk.id == c2.id
        assert results[0].score > results[1].score

    @pytest.mark.asyncio
    async def test_document_length_normalization(self) -> None:
        """Equal term frequency in shorter documents yields higher BM25 score than in long ones."""
        index = BM25LexicalIndex(k1=1.5, b=0.75)
        # Short document with 1 occurrence of "quantum"
        short_chunk = _create_chunk("quantum computing breakthroughs")
        # Long document with 1 occurrence of "quantum" padded with filler words
        filler = " ".join(["algorithm"] * 60)
        long_chunk = _create_chunk(f"quantum {filler}")

        await index.index_chunks([short_chunk, long_chunk])

        results = await index.search("quantum", top_k=5)
        assert len(results) == 2
        assert results[0].chunk.id == short_chunk.id
        assert results[1].chunk.id == long_chunk.id
        assert results[0].score > results[1].score

    @pytest.mark.asyncio
    async def test_term_frequency_saturation(self) -> None:
        """BM25 term frequency saturation: marginal gain decreases as tf increases."""
        index = BM25LexicalIndex(k1=1.5, b=0.75)

        # Baseline chunks of equal length to isolate tf effect
        c1 = _create_chunk("term filler1 filler2 filler3")
        c2 = _create_chunk("term term filler2 filler3")
        c9 = _create_chunk("term term term term term term term term term filler3")
        c10 = _create_chunk("term term term term term term term term term term")

        await index.index_chunks([c1, c2, c9, c10])
        res = {r.chunk.id: r.score for r in await index.search("term", top_k=10)}

        # Marginal gain from tf=1 to tf=2 should exceed marginal gain from tf=9 to tf=10
        gain_1_to_2 = res[c2.id] - res[c1.id]
        gain_9_to_10 = res[c10.id] - res[c9.id]
        assert gain_1_to_2 > gain_9_to_10 > 0

    @pytest.mark.asyncio
    async def test_repeated_chunk_update(self) -> None:
        """Re-indexing a chunk replaces postings and length without duplication."""
        index = BM25LexicalIndex()
        shared_id = uuid4()
        c_v1 = _create_chunk("initial ruby on rails framework", chunk_id=shared_id)
        await index.index_chunks([c_v1])

        assert await index.count() == 1
        assert len(await index.search("ruby", top_k=5)) == 1
        assert len(await index.search("golang", top_k=5)) == 0

        # Update chunk with new content containing "golang" and removing "ruby"
        c_v2 = _create_chunk("modern golang microservices architecture", chunk_id=shared_id)
        await index.index_chunks([c_v2])

        assert await index.count() == 1
        # Old term "ruby" must no longer match
        assert len(await index.search("ruby", top_k=5)) == 0
        # New term "golang" matches
        results = await index.search("golang", top_k=5)
        assert len(results) == 1
        assert results[0].chunk.id == shared_id

    @pytest.mark.asyncio
    async def test_delete_by_chunk_id(self) -> None:
        """Deleting a chunk removes its postings and returns True; nonexistent returns False."""
        index = BM25LexicalIndex()
        c1 = _create_chunk("alpha beta gamma")
        c2 = _create_chunk("delta epsilon zeta")
        await index.index_chunks([c1, c2])

        assert await index.count() == 2
        deleted = await index.delete_by_chunk_id(c1.id)
        assert deleted is True
        assert await index.count() == 1
        assert await index.get(c1.id) is None

        # Searching for terms from c1 returns nothing
        assert await index.search("alpha", top_k=5) == []
        # c2 remains intact
        assert len(await index.search("delta", top_k=5)) == 1

        # Idempotent deletion of non-existent chunk returns False
        assert await index.delete_by_chunk_id(c1.id) is False
        assert await index.delete_by_chunk_id(uuid4()) is False

    @pytest.mark.asyncio
    async def test_delete_by_document_id(self) -> None:
        """Deleting by document ID purges all chunks for that document and preserves others."""
        index = BM25LexicalIndex()
        target_doc_id = uuid4()
        other_doc_id = uuid4()

        c1 = _create_chunk("distributed storage system part one", doc_id=target_doc_id)
        c2 = _create_chunk("distributed storage system part two", doc_id=target_doc_id)
        c3 = _create_chunk("unrelated relational database notes", doc_id=other_doc_id)

        await index.index_chunks([c1, c2, c3])
        assert await index.count() == 3

        await index.delete_by_document_id(target_doc_id)
        assert await index.count() == 1

        # Target document chunks no longer match
        assert await index.search("storage", top_k=5) == []
        # Other document chunk still matches
        results = await index.search("relational", top_k=5)
        assert len(results) == 1
        assert results[0].chunk.id == c3.id

        # Idempotent re-deletion
        await index.delete_by_document_id(target_doc_id)
        assert await index.count() == 1

    @pytest.mark.asyncio
    async def test_get_by_document_id(self) -> None:
        """Retrieving by document ID returns all chunks for that document, or [] if missing."""
        index = BM25LexicalIndex()
        doc_a = uuid4()
        doc_b = uuid4()

        c1 = _create_chunk("alpha chunk", doc_id=doc_a)
        c2 = _create_chunk("beta chunk", doc_id=doc_a)
        c3 = _create_chunk("gamma chunk", doc_id=doc_b)

        await index.index_chunks([c1, c2, c3])

        chunks_a = await index.get_by_document_id(doc_a)
        assert len(chunks_a) == 2
        assert {c.id for c in chunks_a} == {c1.id, c2.id}

        chunks_b = await index.get_by_document_id(doc_b)
        assert len(chunks_b) == 1
        assert chunks_b[0].id == c3.id

        assert await index.get_by_document_id(uuid4()) == []

    @pytest.mark.asyncio
    async def test_clear(self) -> None:
        """Clearing the index resets all storage, lengths, and inverted index state."""
        index = BM25LexicalIndex()
        chunks = [_create_chunk(f"chunk number {i}") for i in range(5)]
        await index.index_chunks(chunks)

        assert await index.count() == 5
        await index.clear()

        assert await index.count() == 0
        assert len(index) == 0
        assert await index.search("chunk", top_k=5) == []

    @pytest.mark.asyncio
    async def test_deterministic_ordering_tie_breaking(self) -> None:
        """Chunks with identical scores are ordered deterministically by string chunk ID."""
        index = BM25LexicalIndex()
        # Create identical chunks with known sorted IDs
        id_a = UUID("00000000-0000-0000-0000-000000000001")
        id_b = UUID("00000000-0000-0000-0000-000000000002")
        id_c = UUID("00000000-0000-0000-0000-000000000003")

        c_b = _create_chunk("deterministic token stream", chunk_id=id_b)
        c_a = _create_chunk("deterministic token stream", chunk_id=id_a)
        c_c = _create_chunk("deterministic token stream", chunk_id=id_c)

        # Index in non-sorted order
        await index.index_chunks([c_b, c_c, c_a])

        results = await index.search("deterministic", top_k=10)
        assert len(results) == 3
        # Scores are all identical
        assert results[0].score == results[1].score == results[2].score
        # Tie-break order must be id_a, id_b, id_c
        assert [r.chunk.id for r in results] == [id_a, id_b, id_c]

    @pytest.mark.asyncio
    async def test_metadata_filtering(self) -> None:
        """Metadata filters restrict candidate results matching InMemoryVectorStore semantics."""
        index = BM25LexicalIndex()
        doc_id = uuid4()
        c1 = _create_chunk(
            "machine learning pipeline",
            doc_id=doc_id,
            extra={"category": "ai", "status": "active"},
        )
        c2 = _create_chunk(
            "machine learning framework",
            doc_id=doc_id,
            extra={"category": "ai", "status": "deprecated"},
        )
        c3 = _create_chunk(
            "machine learning platform",
            doc_id=uuid4(),
            extra={"category": "infra", "status": "active"},
        )

        await index.index_chunks([c1, c2, c3])

        # Filter by document_id
        res_doc = await index.search("learning", filters={"document_id": doc_id})
        assert len(res_doc) == 2
        assert {r.chunk.id for r in res_doc} == {c1.id, c2.id}

        # Filter by extra metadata key
        res_active_ai = await index.search(
            "learning",
            filters={"category": "ai", "status": "active"},
        )
        assert len(res_active_ai) == 1
        assert res_active_ai[0].chunk.id == c1.id

    @pytest.mark.asyncio
    async def test_top_k_behavior(self) -> None:
        """top_k restricts the number of results, and invalid top_k raises ValueError."""
        index = BM25LexicalIndex()
        chunks = [_create_chunk(f"common keyword document index {i}") for i in range(10)]
        await index.index_chunks(chunks)

        results_3 = await index.search("keyword", top_k=3)
        assert len(results_3) == 3
        assert [r.rank for r in results_3] == [1, 2, 3]

        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            await index.search("keyword", top_k=0)

        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            await index.search("keyword", top_k=-2)

    @pytest.mark.asyncio
    async def test_empty_query(self) -> None:
        """Empty or whitespace-only queries return an empty list without error."""
        index = BM25LexicalIndex()
        await index.index_chunks([_create_chunk("Valid indexed content")])

        assert await index.search("") == []
        assert await index.search("   ") == []
        assert await index.search("!@#$%^&*()") == []

    @pytest.mark.asyncio
    async def test_duplicate_query_terms(self) -> None:
        """Queries containing repeated terms produce consistent scores without duplication error."""
        index = BM25LexicalIndex()
        chunk = _create_chunk("search query processing")
        await index.index_chunks([chunk])

        res_single = await index.search("search", top_k=5)
        res_dup = await index.search("search search search", top_k=5)

        assert len(res_single) == 1
        assert len(res_dup) == 1
        assert res_single[0].score == pytest.approx(res_dup[0].score)

    @pytest.mark.asyncio
    async def test_no_stale_postings_after_deletion_and_update(self) -> None:
        """Internal inverted index removes terms completely when last posting is removed."""
        index = BM25LexicalIndex()
        c1 = _create_chunk("unique_keyword_a and common_term")
        c2 = _create_chunk("unique_keyword_b and common_term")
        await index.index_chunks([c1, c2])

        assert "unique_keyword_a" in index._inverted_index
        assert "unique_keyword_b" in index._inverted_index
        assert "common_term" in index._inverted_index

        # Delete c1 -> unique_keyword_a must be completely removed from _inverted_index
        await index.delete_by_chunk_id(c1.id)
        assert "unique_keyword_a" not in index._inverted_index
        assert "common_term" in index._inverted_index
        assert len(index._inverted_index["common_term"]) == 1

        # Update c2 to remove common_term
        c2_updated = _create_chunk("completely new terms", chunk_id=c2.id)
        await index.index_chunks([c2_updated])
        assert "common_term" not in index._inverted_index
        assert "unique_keyword_b" not in index._inverted_index
        assert "new" in index._inverted_index

    @pytest.mark.asyncio
    async def test_has_document(self) -> None:
        """Verify has_document correctly checks presence of chunks for a document ID."""
        index = BM25LexicalIndex()
        doc_id1 = uuid4()
        doc_id2 = uuid4()

        assert await index.has_document(doc_id1) is False

        c1 = _create_chunk("Document 1 chunk content", doc_id=doc_id1)
        await index.index_chunks([c1])
        assert await index.has_document(doc_id1) is True
        assert await index.has_document(doc_id2) is False

        await index.delete_by_document_id(doc_id1)
        assert await index.has_document(doc_id1) is False

    @pytest.mark.asyncio
    async def test_file_persistence_save_and_reload(self, tmp_path: Path) -> None:
        """Verify chunks persisted to disk survive process restart and load cleanly."""
        index_file = tmp_path / "lexical_index.json"
        index1 = BM25LexicalIndex(index_file=index_file)
        assert await index1.count() == 0

        chunk1 = _create_chunk("Persisted distributed systems architecture", chunk_id=uuid4())
        chunk2 = _create_chunk("Machine learning neural network models", chunk_id=uuid4())
        await index1.index_chunks([chunk1, chunk2])
        assert await index1.count() == 2
        assert index_file.exists()

        # Simulate fresh process startup / restart
        index2 = BM25LexicalIndex(index_file=index_file)
        assert await index2.count() == 2
        assert await index2.has_document(chunk1.document_id) is True
        assert await index2.has_document(chunk2.document_id) is True

        results = await index2.search("distributed systems", top_k=5)
        assert len(results) >= 1
        assert results[0].chunk.id == chunk1.id

    @pytest.mark.asyncio
    async def test_file_persistence_auto_reload_on_mtime_change(self, tmp_path: Path) -> None:
        """Verify API index instance detects disk modifications from external CLI process."""
        index_file = tmp_path / "shared_index.json"
        api_index = BM25LexicalIndex(index_file=index_file)
        cli_index = BM25LexicalIndex(index_file=index_file)

        assert await api_index.count() == 0
        assert await cli_index.count() == 0

        # CLI process indexes a chunk
        chunk = _create_chunk("Cross process synchronized lexical indexing")
        await cli_index.index_chunks([chunk])
        assert await cli_index.count() == 1

        # API process automatically detects file mtime change on next read
        assert await api_index.count() == 1
        results = await api_index.search("synchronized", top_k=5)
        assert len(results) == 1
        assert results[0].chunk.id == chunk.id

    @pytest.mark.asyncio
    async def test_file_persistence_delete_updates_disk(self, tmp_path: Path) -> None:
        """Verify chunk and document deletions persist to disk."""
        index_file = tmp_path / "delete_test.json"
        index = BM25LexicalIndex(index_file=index_file)
        chunk = _create_chunk("Ephemeral chunk to be removed")
        await index.index_chunks([chunk])
        assert await index.count() == 1

        await index.delete_by_chunk_id(chunk.id)
        assert await index.count() == 0

        # Re-read from disk to confirm deletion persisted
        fresh_index = BM25LexicalIndex(index_file=index_file)
        assert await fresh_index.count() == 0

    @pytest.mark.asyncio
    async def test_file_persistence_corrupted_file_recovery(self, tmp_path: Path) -> None:
        """Verify corrupted JSON fails loudly with CorruptPersistenceError and keeps raw bytes."""
        index_file = tmp_path / "corrupted.json"
        raw = "{invalid json content!@#$"
        index_file.write_text(raw, encoding="utf-8")

        with pytest.raises(CorruptPersistenceError):
            BM25LexicalIndex(index_file=index_file)

        assert index_file.read_text(encoding="utf-8") == raw

    @pytest.mark.asyncio
    async def test_file_persistence_structurally_invalid_json(self, tmp_path: Path) -> None:
        """Verify invalid top-level or chunk schema raises CorruptPersistenceError."""
        index_file = tmp_path / "not_dict.json"
        raw_list = '["item1", "item2"]'
        index_file.write_text(raw_list, encoding="utf-8")

        with pytest.raises(CorruptPersistenceError):
            BM25LexicalIndex(index_file=index_file)
        assert index_file.read_text(encoding="utf-8") == raw_list

        bad_chunk_file = tmp_path / "bad_chunk.json"
        raw_bad_chunk = json.dumps(
            {
                "version": 2,
                "k1": 1.5,
                "b": 0.75,
                "chunks": [{"id": "not-a-uuid", "content": "broken"}],
            }
        )
        bad_chunk_file.write_text(raw_bad_chunk, encoding="utf-8")

        with pytest.raises(PersistenceError):
            BM25LexicalIndex(index_file=bad_chunk_file)
        assert bad_chunk_file.read_text(encoding="utf-8") == raw_bad_chunk

    @pytest.mark.asyncio
    async def test_file_persistence_deleted_file_resets_in_memory_state(
        self, tmp_path: Path
    ) -> None:
        """Verify deleting index file on disk causes next read to clear in-memory state."""
        index_file = tmp_path / "deletable.json"
        index = BM25LexicalIndex(index_file=index_file)
        chunk = _create_chunk("Content that will be deleted along with file")
        await index.index_chunks([chunk])
        assert await index.count() == 1
        assert index_file.exists()

        index_file.unlink()
        assert not index_file.exists()
        assert await index.count() == 0
        assert await index.has_document(chunk.document_id) is False

    @pytest.mark.asyncio
    async def test_compact_v2_schema_excludes_vectors_and_preserves_provenance(
        self, tmp_path: Path
    ) -> None:
        """Verify v2 persistence omits dense_vector/sparse_vector while keeping full metadata."""
        index_file = tmp_path / "compact_v2.json"
        index = BM25LexicalIndex(index_file=index_file)

        doc_id = uuid4()
        chunk = Chunk(
            id=uuid4(),
            document_id=doc_id,
            chunk_index=3,
            content="Compact BM25 lexical persistence test content.",
            token_count=7,
            content_hash="hash_compact_v2",
            metadata=ChunkMetadata(
                page_number=2,
                section_header="Persistence",
                start_char_idx=100,
                end_char_idx=146,
                extra={"file_path": "/docs/spec.md", "document_title": "Spec"},
            ),
            dense_vector=[0.123456] * 384,
            sparse_vector={10: 0.5, 42: 1.2},
        )

        await index.index_chunks([chunk])
        # Caller's Chunk object must not be mutated
        assert chunk.dense_vector is not None
        assert chunk.sparse_vector is not None

        raw = json.loads(index_file.read_text(encoding="utf-8"))
        assert raw["version"] == LEXICAL_INDEX_SCHEMA_VERSION == 2
        assert len(raw["chunks"]) == 1
        persisted_chunk = raw["chunks"][0]
        assert "dense_vector" not in persisted_chunk
        assert "sparse_vector" not in persisted_chunk
        assert persisted_chunk["id"] == str(chunk.id)
        assert persisted_chunk["document_id"] == str(doc_id)
        assert persisted_chunk["chunk_index"] == 3
        assert persisted_chunk["metadata"]["page_number"] == 2
        assert persisted_chunk["metadata"]["section_header"] == "Persistence"
        assert persisted_chunk["metadata"]["extra"]["file_path"] == "/docs/spec.md"

        # Round-trip reconstruction and retrieval equivalence
        reloaded = BM25LexicalIndex(index_file=index_file)
        assert await reloaded.count() == 1
        loaded_chunk = await reloaded.get(chunk.id)
        assert loaded_chunk is not None
        assert loaded_chunk.dense_vector is None
        assert loaded_chunk.sparse_vector is None
        assert loaded_chunk.metadata == chunk.metadata

        res_orig = await index.search("compact lexical persistence", top_k=5)
        res_reloaded = await reloaded.search("compact lexical persistence", top_k=5)
        assert len(res_reloaded) == len(res_orig) == 1
        assert res_reloaded[0].chunk.id == res_orig[0].chunk.id
        assert res_reloaded[0].score == pytest.approx(res_orig[0].score)

    @pytest.mark.asyncio
    async def test_loads_legacy_v1_with_dense_vectors_and_migrates_to_v2(
        self, tmp_path: Path
    ) -> None:
        """Verify legacy v1 files with dense vectors load safely and migrate cleanly to v2."""
        index_file = tmp_path / "legacy_v1.json"
        doc_id = uuid4()
        chunk_id = uuid4()
        legacy_payload = {
            "version": 1,
            "k1": 1.5,
            "b": 0.75,
            "chunks": [
                {
                    "id": str(chunk_id),
                    "document_id": str(doc_id),
                    "chunk_index": 0,
                    "content": "Legacy v1 hybrid lexical chunk with embedded vector bloat.",
                    "token_count": 9,
                    "content_hash": "legacy_hash",
                    "metadata": {
                        "page_number": None,
                        "section_header": "Legacy",
                        "start_char_idx": 0,
                        "end_char_idx": 58,
                        "extra": {"file_path": "/docs/legacy.md"},
                    },
                    "dense_vector": [0.25] * 384,
                    "sparse_vector": None,
                }
            ],
        }
        index_file.write_text(json.dumps(legacy_payload, indent=2), encoding="utf-8")

        index = BM25LexicalIndex(index_file=index_file)
        assert await index.count() == 1
        loaded = await index.get(chunk_id)
        assert loaded is not None
        assert loaded.dense_vector is None
        assert loaded.metadata.section_header == "Legacy"

        results = await index.search("legacy vector bloat", top_k=5)
        assert len(results) == 1
        assert results[0].chunk.id == chunk_id

        # Explicit migration rewrites disk file to compact v2
        migrated = await index.migrate()
        assert migrated is True
        migrated_again = await index.migrate()
        assert migrated_again is False

        migrated_json = json.loads(index_file.read_text(encoding="utf-8"))
        assert migrated_json["version"] == 2
        assert "dense_vector" not in migrated_json["chunks"][0]
        assert "sparse_vector" not in migrated_json["chunks"][0]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad_version", [0, 3, 99, "2", True])
    async def test_unsupported_schema_version_raises_deterministically(
        self, tmp_path: Path, bad_version: object
    ) -> None:
        """Verify unsupported schema versions fail deterministically without silent wiping."""
        index_file = tmp_path / "future_version.json"
        raw_content = json.dumps({"version": bad_version, "k1": 1.5, "b": 0.75, "chunks": []})
        index_file.write_text(raw_content, encoding="utf-8")

        with pytest.raises(ValueError, match="Unsupported lexical index schema version"):
            BM25LexicalIndex(index_file=index_file)

        # File on disk must remain untouched
        assert index_file.read_text(encoding="utf-8") == raw_content

    @pytest.mark.asyncio
    async def test_failed_atomic_write_preserves_previous_valid_index(self, tmp_path: Path) -> None:
        """Verify write failure leaves previous disk file and in-memory index intact."""
        index_file = tmp_path / "atomic_guard.json"
        index = BM25LexicalIndex(index_file=index_file)

        c1 = _create_chunk("Original valid indexed chunk alpha.")
        await index.index_chunks([c1])
        original_disk = index_file.read_text(encoding="utf-8")

        c2 = _create_chunk("Second chunk beta that fails during atomic replace.")
        with patch(
            "ragforge.adapters.lexical.bm25.os.replace",
            side_effect=OSError("Simulated disk full during replace"),
        ):
            with pytest.raises(OSError, match="Simulated disk full"):
                await index.index_chunks([c2])

        # Disk file must still contain the previous valid v2 snapshot
        assert index_file.read_text(encoding="utf-8") == original_disk
        # In-memory index must also be rolled back consistently
        assert await index.count() == 1
        assert await index.get(c1.id) is not None
        assert await index.get(c2.id) is None
        assert await index.search("beta") == []

    @pytest.mark.asyncio
    async def test_empty_index_and_clear_persistence(self, tmp_path: Path) -> None:
        """Verify empty file handling and clearing persists valid empty v2 state."""
        index_file = tmp_path / "empty_state.json"
        index_file.write_text("   \n ", encoding="utf-8")

        index = BM25LexicalIndex(index_file=index_file)
        assert await index.count() == 0
        assert await index.search("anything") == []

        await index.index_chunks([_create_chunk("Temporary chunk")])
        assert await index.count() == 1
        await index.clear()
        assert await index.count() == 0

        persisted = json.loads(index_file.read_text(encoding="utf-8"))
        assert persisted["version"] == 2
        assert persisted["chunks"] == []

    @pytest.mark.asyncio
    async def test_migrate_empty_corrupt_and_failed_write_preserves_original_bytes(
        self, tmp_path: Path
    ) -> None:
        """Verify migrate rejects corrupt files, leaves empty files, and preserves bytes."""
        # 1. Empty file: migrate() returns False and preserves exact file bytes
        empty_file = tmp_path / "empty_migrate.json"
        empty_raw = "   \n "
        empty_file.write_text(empty_raw, encoding="utf-8")
        empty_idx = BM25LexicalIndex(index_file=empty_file)
        assert await empty_idx.migrate() is False
        assert empty_file.read_text(encoding="utf-8") == empty_raw

        # 2. Corrupt file mutated after initial load: migrate() raises and preserves raw bytes
        corrupt_file = tmp_path / "corrupt_migrate.json"
        corrupt_idx = BM25LexicalIndex(index_file=corrupt_file)
        corrupt_raw = "{broken-after-init"
        corrupt_file.write_text(corrupt_raw, encoding="utf-8")
        with pytest.raises(CorruptPersistenceError):
            await corrupt_idx.migrate()
        assert corrupt_file.read_text(encoding="utf-8") == corrupt_raw

        # 3. Failed disk write during valid v1 migration preserves original v1 bytes
        v1_file = tmp_path / "v1_fail_write.json"
        v1_raw = json.dumps(
            {
                "version": 1,
                "k1": 1.5,
                "b": 0.75,
                "chunks": [
                    {
                        "id": str(uuid4()),
                        "document_id": str(uuid4()),
                        "chunk_index": 0,
                        "content": "Valid v1 migration rollback check.",
                        "token_count": 5,
                        "content_hash": "v1_hash",
                        "metadata": {"extra": {}},
                        "dense_vector": [0.5] * 16,
                    }
                ],
            }
        )
        v1_file.write_text(v1_raw, encoding="utf-8")
        v1_idx = BM25LexicalIndex(index_file=v1_file)
        with patch(
            "ragforge.adapters.lexical.bm25.os.replace",
            side_effect=OSError("Write aborted during v1 migration"),
        ):
            with pytest.raises(OSError, match="Write aborted"):
                await v1_idx.migrate()
        assert v1_file.read_text(encoding="utf-8") == v1_raw

    @pytest.mark.asyncio
    async def test_deterministic_serialization_across_insertion_orders(
        self, tmp_path: Path
    ) -> None:
        """Verify identical chunks indexed in different orders yield byte-identical JSON."""
        id_a = UUID("00000000-0000-0000-0000-000000000001")
        id_b = UUID("00000000-0000-0000-0000-000000000002")
        doc_id = UUID("11111111-1111-1111-1111-111111111111")

        c_a = _create_chunk("Alpha chunk text.", doc_id=doc_id, chunk_id=id_a)
        c_b = _create_chunk("Beta chunk text.", doc_id=doc_id, chunk_id=id_b)

        file_1 = tmp_path / "order_1.json"
        file_2 = tmp_path / "order_2.json"

        idx_1 = BM25LexicalIndex(index_file=file_1)
        idx_2 = BM25LexicalIndex(index_file=file_2)

        await idx_1.index_chunks([c_a, c_b])
        await idx_2.index_chunks([c_b, c_a])

        assert file_1.read_text(encoding="utf-8") == file_2.read_text(encoding="utf-8")


def test_tokenize_helper() -> None:
    """Verify tokenize produces normalized alphanumeric tokens."""
    tokens = tokenize("  Hello, World! 123-abc_def...  ")
    assert tokens == ["hello", "world", "123", "abc_def"]
    assert tokenize("") == []
