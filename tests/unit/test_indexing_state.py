from pathlib import Path
from uuid import uuid4

import pytest

from ragforge.adapters.state.in_memory import InMemoryIndexStateStore
from ragforge.adapters.state.json_file import JsonFileIndexStateStore
from ragforge.domain.exceptions import CorruptPersistenceError
from ragforge.domain.models import DocumentIndexRecord


def _make_record(path: str = "/docs/test.txt", hash_val: str = "hash123") -> DocumentIndexRecord:
    return DocumentIndexRecord(
        file_path=path,
        document_id=uuid4(),
        content_hash=hash_val,
        chunk_count=3,
        metadata={"title": "Test Title"},
    )


@pytest.mark.asyncio
async def test_in_memory_state_store_lifecycle() -> None:
    """Verify CRUD and count operations on InMemoryIndexStateStore."""
    store = InMemoryIndexStateStore()
    assert await store.count() == 0
    assert await store.get("/path/doc1.txt") is None

    rec1 = _make_record("/path/doc1.txt", "hash_aaa")
    rec2 = _make_record("/path/doc2.txt", "hash_bbb")

    await store.set(rec1)
    await store.set(rec2)

    assert await store.count() == 2
    fetched = await store.get("/path/doc1.txt")
    assert fetched is not None
    assert fetched.content_hash == "hash_aaa"
    assert fetched.document_id == rec1.document_id

    all_records = await store.get_all()
    assert len(all_records) == 2
    assert "/path/doc1.txt" in all_records
    assert "/path/doc2.txt" in all_records

    # Delete
    deleted = await store.delete("/path/doc1.txt")
    assert deleted is True
    assert await store.count() == 1
    assert await store.get("/path/doc1.txt") is None

    # Delete non-existent
    assert await store.delete("/non/existent.txt") is False

    # Clear
    await store.clear()
    assert await store.count() == 0
    assert await store.get_all() == {}


@pytest.mark.asyncio
async def test_json_file_state_store_persistence(tmp_path: Path) -> None:
    """Verify JsonFileIndexStateStore persists data to disk and reloads on new instance."""
    state_file = tmp_path / "subdir" / "index_state.json"
    store1 = JsonFileIndexStateStore(file_path=state_file)
    assert await store1.count() == 0

    rec1 = _make_record(str(tmp_path / "doc1.txt"), "hash_111")
    rec2 = _make_record(str(tmp_path / "doc2.txt"), "hash_222")

    await store1.set(rec1)
    await store1.set(rec2)
    assert await store1.count() == 2
    assert state_file.exists()

    # Re-instantiate pointing to the same file on disk
    store2 = JsonFileIndexStateStore(file_path=state_file)
    assert await store2.count() == 2
    loaded_rec1 = await store2.get(str(tmp_path / "doc1.txt"))
    assert loaded_rec1 is not None
    assert loaded_rec1.document_id == rec1.document_id
    assert loaded_rec1.content_hash == "hash_111"
    assert loaded_rec1.chunk_count == 3
    assert loaded_rec1.metadata.get("title") == "Test Title"

    # Delete in store2
    deleted = await store2.delete(str(tmp_path / "doc1.txt"))
    assert deleted is True
    assert await store2.count() == 1

    # Re-instantiate third instance to verify deletion persisted
    store3 = JsonFileIndexStateStore(file_path=state_file)
    assert await store3.count() == 1
    assert await store3.get(str(tmp_path / "doc1.txt")) is None
    assert await store3.get(str(tmp_path / "doc2.txt")) is not None

    # Clear
    await store3.clear()
    assert await store3.count() == 0
    store4 = JsonFileIndexStateStore(file_path=state_file)
    assert await store4.count() == 0


@pytest.mark.asyncio
async def test_json_file_state_store_corrupt_file_handling(tmp_path: Path) -> None:
    """Verify corrupt state files raise CorruptPersistenceError and preserve original bytes."""
    state_file = tmp_path / "corrupt_state.json"
    raw_corrupt = "{ not valid json !!! }"
    state_file.write_text(raw_corrupt, encoding="utf-8")

    store = JsonFileIndexStateStore(file_path=state_file)
    with pytest.raises(CorruptPersistenceError):
        await store.count()
    with pytest.raises(CorruptPersistenceError):
        await store.get("/any/path.txt")
    # Attempting set() must not silently overwrite corrupt disk state
    with pytest.raises(CorruptPersistenceError):
        await store.set(_make_record(str(tmp_path / "new.txt"), "hash_new"))
    assert state_file.read_text(encoding="utf-8") == raw_corrupt

    # Invalid top-level schema and invalid record payload also raise without overwriting
    bad_top = tmp_path / "bad_top.json"
    bad_top_raw = '["not", "a", "dict"]'
    bad_top.write_text(bad_top_raw, encoding="utf-8")
    with pytest.raises(CorruptPersistenceError):
        await JsonFileIndexStateStore(file_path=bad_top).get_all()
    assert bad_top.read_text(encoding="utf-8") == bad_top_raw

    bad_rec = tmp_path / "bad_rec.json"
    bad_rec_raw = '{"/a.txt": {"document_id": "invalid-uuid"}}'
    bad_rec.write_text(bad_rec_raw, encoding="utf-8")
    with pytest.raises(CorruptPersistenceError):
        await JsonFileIndexStateStore(file_path=bad_rec).get_all()
    assert bad_rec.read_text(encoding="utf-8") == bad_rec_raw

    # Empty / whitespace file still loads cleanly as empty state and accepts new writes
    empty_file = tmp_path / "empty_state.json"
    empty_file.write_text("  \n ", encoding="utf-8")
    empty_store = JsonFileIndexStateStore(file_path=empty_file)
    assert await empty_store.count() == 0
    rec = _make_record(str(tmp_path / "recovered.txt"), "hash_rec")
    await empty_store.set(rec)
    assert await JsonFileIndexStateStore(file_path=empty_file).count() == 1


@pytest.mark.asyncio
async def test_json_file_state_store_write_failure_rolls_back_in_memory_and_preserves_disk(
    tmp_path: Path,
) -> None:
    """Verify failed set/delete/clear restores self._records and leaves disk bytes untouched."""
    from unittest.mock import patch

    state_file = tmp_path / "rollback_state.json"
    store = JsonFileIndexStateStore(file_path=state_file)
    rec1 = _make_record(str(tmp_path / "doc1.txt"), "hash_1")
    rec2 = _make_record(str(tmp_path / "doc2.txt"), "hash_2")
    await store.set(rec1)
    baseline_disk = state_file.read_text(encoding="utf-8")

    # 1. Failed set()
    with patch(
        "ragforge.adapters.state.json_file.os.replace",
        side_effect=OSError("Simulated disk full on set"),
    ):
        with pytest.raises(OSError, match="Simulated disk full on set"):
            await store.set(rec2)
    assert state_file.read_text(encoding="utf-8") == baseline_disk
    assert await store.count() == 1
    assert await store.get(rec1.file_path) is not None
    assert await store.get(rec2.file_path) is None

    # 2. Failed delete()
    with patch(
        "ragforge.adapters.state.json_file.os.replace",
        side_effect=OSError("Simulated disk full on delete"),
    ):
        with pytest.raises(OSError, match="Simulated disk full on delete"):
            await store.delete(rec1.file_path)
    assert state_file.read_text(encoding="utf-8") == baseline_disk
    assert await store.count() == 1
    assert await store.get(rec1.file_path) is not None

    # 3. Failed clear()
    with patch(
        "ragforge.adapters.state.json_file.os.replace",
        side_effect=OSError("Simulated disk full on clear"),
    ):
        with pytest.raises(OSError, match="Simulated disk full on clear"):
            await store.clear()
    assert state_file.read_text(encoding="utf-8") == baseline_disk
    assert await store.count() == 1
    assert await store.get(rec1.file_path) is not None
