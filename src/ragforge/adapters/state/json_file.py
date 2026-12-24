import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ragforge.domain.exceptions import CorruptPersistenceError
from ragforge.domain.models import DocumentIndexRecord
from ragforge.ports.state import BaseIndexStateStore

logger = logging.getLogger(__name__)


class JsonFileIndexStateStore(BaseIndexStateStore):
    """File-backed index state store persisting document indexing provenance to JSON.

    Provides durable state persistence across CLI invocations and application restarts.
    Uses atomic file replacement to prevent state corruption in case of unexpected termination.
    """

    def __init__(self, file_path: str | Path) -> None:
        self.file_path = Path(file_path).resolve()
        self._loaded = False
        self._records: dict[str, DocumentIndexRecord] = {}

    def _ensure_loaded(self) -> None:
        """Load records from disk if not already loaded."""
        if self._loaded:
            return

        if self.file_path.exists():
            try:
                content = self.file_path.read_text(encoding="utf-8").strip()
                if content:
                    data = json.loads(content)
                    if not isinstance(data, dict):
                        raise ValueError(
                            f"Expected top-level JSON object in '{self.file_path}', "
                            f"got {type(data).__name__}"
                        )
                    records: dict[str, DocumentIndexRecord] = {}
                    for path, rec in data.items():
                        if not isinstance(path, str):
                            raise ValueError(
                                f"Expected string key in '{self.file_path}', "
                                f"got {type(path).__name__}"
                            )
                        records[path] = DocumentIndexRecord.model_validate(rec)
                    self._records = records
                else:
                    self._records = {}
            except Exception as exc:
                logger.error(
                    "Corrupt or unreadable index state file '%s': %s. Original file preserved.",
                    self.file_path,
                    exc,
                )
                raise CorruptPersistenceError(
                    f"Failed to load corrupt index state from '{self.file_path}': {exc}"
                ) from exc

        self._loaded = True

    def _save_to_disk(self) -> None:
        """Atomically persist records dictionary to JSON file."""
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        serialized_data = {path: rec.model_dump(mode="json") for path, rec in self._records.items()}
        json_text = json.dumps(serialized_data, indent=2, sort_keys=True)

        # Atomic write via temporary file in same directory
        temp_file = NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self.file_path.parent,
            delete=False,
        )
        try:
            temp_file.write(json_text)
            temp_file.flush()
            os.fsync(temp_file.fileno())
            temp_file.close()
            os.replace(temp_file.name, self.file_path)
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

    def _save_with_rollback(self, previous_records: dict[str, DocumentIndexRecord]) -> None:
        """Persist state to disk and restore in-memory snapshot if disk write fails."""
        try:
            self._save_to_disk()
        except Exception:
            self._records = previous_records
            raise

    async def count(self) -> int:
        """Return the count of tracked indexed document records."""
        self._ensure_loaded()
        return len(self._records)

    async def get(self, file_path: str) -> DocumentIndexRecord | None:
        """Retrieve the indexing record for a file path, or None if not indexed."""
        self._ensure_loaded()
        return self._records.get(file_path)

    async def set(self, record: DocumentIndexRecord) -> None:
        """Store or update the indexing record for a file path and persist."""
        self._ensure_loaded()
        previous_records = dict(self._records)
        self._records[record.file_path] = record
        self._save_with_rollback(previous_records)

    async def delete(self, file_path: str) -> bool:
        """Remove the indexing record for a file path and persist. Returns True if removed."""
        self._ensure_loaded()
        if file_path in self._records:
            previous_records = dict(self._records)
            del self._records[file_path]
            self._save_with_rollback(previous_records)
            return True
        return False

    async def get_all(self) -> dict[str, DocumentIndexRecord]:
        """Return a mapping of all tracked file paths to their indexing records."""
        self._ensure_loaded()
        return dict(self._records)

    async def clear(self) -> None:
        """Clear all indexing state records and persist empty state."""
        self._ensure_loaded()
        previous_records = dict(self._records)
        self._records.clear()
        self._save_with_rollback(previous_records)

    async def close(self) -> None:
        """Release resources held by the JSON state store (idempotent no-op)."""
        return None
