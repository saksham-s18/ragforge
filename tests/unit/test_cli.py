import asyncio
from pathlib import Path

import pytest

from ragforge.cli import build_parser, main


def test_cli_parser_defaults() -> None:
    parser = build_parser()
    args = parser.parse_args(["index", "./docs"])
    assert args.command == "index"
    assert args.path == "./docs"
    assert args.provider is None
    assert args.batch_size is None
    assert args.collection is None
    assert args.lexical_index_file is None
    assert args.in_memory is False
    assert args.force is False


def test_cli_parser_custom_options() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "index",
            "./custom_docs",
            "--provider",
            "fastembed",
            "--batch-size",
            "16",
            "--collection",
            "my_col",
            "--qdrant-url",
            "http://localhost:6334",
            "--state-file",
            "./state.json",
            "--lexical-index-file",
            "./lexical.json",
            "--in-memory",
            "--force",
            "--log-level",
            "DEBUG",
        ]
    )
    assert args.command == "index"
    assert args.path == "./custom_docs"
    assert args.provider == "fastembed"
    assert args.batch_size == 16
    assert args.collection == "my_col"
    assert args.qdrant_url == "http://localhost:6334"
    assert args.state_file == "./state.json"
    assert args.lexical_index_file == "./lexical.json"
    assert args.in_memory is True
    assert args.force is True
    assert args.log_level == "DEBUG"


def test_cli_missing_path_returns_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = tmp_path / "nonexistent_directory"
    exit_code = main(["index", str(missing), "--in-memory"])
    assert exit_code == 1
    _, err = capsys.readouterr()
    assert "Document path not found" in err


def test_cli_index_directory_in_memory_and_incremental_skip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc_dir = tmp_path / "docs"
    doc_dir.mkdir()
    doc1 = doc_dir / "sample.txt"
    doc1.write_text("CLI test document 1 content.", encoding="utf-8")
    doc2 = doc_dir / "sample2.md"
    doc2.write_text("# Markdown\nCLI test document 2 content.", encoding="utf-8")

    state_file = tmp_path / "cli_state.json"

    # First run: should index 2 documents
    exit_code1 = main(
        [
            "index",
            str(doc_dir),
            "--in-memory",
            "--state-file",
            str(state_file),
        ]
    )
    assert exit_code1 == 0
    out1, _ = capsys.readouterr()
    assert "RAGFORGE INDEXING REPORT" in out1
    assert "Indexed (new):         2" in out1

    # Second run: should skip both unchanged documents
    exit_code2 = main(
        [
            "index",
            str(doc_dir),
            "--in-memory",
            "--state-file",
            str(state_file),
        ]
    )
    assert exit_code2 == 0
    out2, _ = capsys.readouterr()
    assert "Skipped (unchanged):   2" in out2
    assert "Indexed (new):         0" in out2

    # Third run: with --force should reindex even though content is unchanged
    exit_code3 = main(
        [
            "index",
            str(doc_dir),
            "--in-memory",
            "--state-file",
            str(state_file),
            "--force",
        ]
    )
    assert exit_code3 == 0
    out3, _ = capsys.readouterr()
    assert "Skipped (unchanged):   0" in out3
    assert "Updated (changed):     2" in out3


def test_cli_index_with_hybrid_enabled_persists_lexical_index(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that running CLI indexing with hybrid_enabled=True persists lexical index to disk."""
    from ragforge.adapters.lexical import BM25LexicalIndex
    from ragforge.core.config import get_settings

    doc_dir = tmp_path / "hybrid_docs"
    doc_dir.mkdir()
    doc1 = doc_dir / "hybrid_sample.txt"
    doc1.write_text(
        "Kubernetes container orchestration with lexical retrieval terms.",
        encoding="utf-8",
    )

    state_file = tmp_path / "cli_hybrid_state.json"
    lexical_file = tmp_path / "cli_lexical_index.json"

    monkeypatch.setenv("RAGFORGE_HYBRID_ENABLED", "true")
    get_settings.cache_clear()

    try:
        exit_code = main(
            [
                "index",
                str(doc_dir),
                "--in-memory",
                "--state-file",
                str(state_file),
                "--lexical-index-file",
                str(lexical_file),
            ]
        )
        assert exit_code == 0
        out, _ = capsys.readouterr()
        assert "Indexed (new):         1" in out
        assert lexical_file.exists()

        # Independent API process loading from persisted file has the indexed chunks
        api_lexical = BM25LexicalIndex(index_file=lexical_file)
        assert asyncio.run(api_lexical.count()) >= 1
        results = asyncio.run(api_lexical.search("orchestration", top_k=5))
        assert len(results) >= 1
        assert "Kubernetes" in results[0].chunk.content
    finally:
        get_settings.cache_clear()


def test_cli_api_lifecycle_live_reload(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify running API instance detects when separate CLI process updates lexical index."""
    from ragforge.adapters.lexical import BM25LexicalIndex
    from ragforge.core.config import get_settings

    doc_dir = tmp_path / "live_docs"
    doc_dir.mkdir()
    doc1 = doc_dir / "service_mesh.txt"
    doc1.write_text("Istio service mesh sidecar proxy routing.", encoding="utf-8")

    state_file = tmp_path / "live_state.json"
    lexical_file = tmp_path / "live_lexical.json"

    # API process starts first with empty lexical index file
    api_lexical = BM25LexicalIndex(index_file=lexical_file)
    assert asyncio.run(api_lexical.count()) == 0

    monkeypatch.setenv("RAGFORGE_HYBRID_ENABLED", "true")
    get_settings.cache_clear()

    try:
        # Separate CLI process performs indexing
        exit_code = main(
            [
                "index",
                str(doc_dir),
                "--in-memory",
                "--state-file",
                str(state_file),
                "--lexical-index-file",
                str(lexical_file),
            ]
        )
        assert exit_code == 0

        # Running API process queries again without restart; it detects updated mtime
        results = asyncio.run(api_lexical.search("sidecar", top_k=5))
        assert len(results) == 1
        assert "Istio" in results[0].chunk.content
        assert asyncio.run(api_lexical.count()) == 1
    finally:
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_cli_index_in_memory_uses_non_persistent_lexical_when_unspecified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify execute_indexing with --in-memory uses index_file=None
    when lexical file is not specified.
    """
    from unittest.mock import AsyncMock, patch

    from ragforge.cli import execute_indexing

    doc_dir = tmp_path / "docs"
    doc_dir.mkdir()
    (doc_dir / "sample.txt").write_text("sample content", encoding="utf-8")

    monkeypatch.setenv("RAGFORGE_HYBRID_ENABLED", "true")
    from ragforge.core.config import get_settings

    get_settings.cache_clear()

    try:
        parser = build_parser()
        args = parser.parse_args(["index", str(doc_dir), "--in-memory"])
        settings = get_settings()

        with (
            patch("ragforge.cli.IndexingService") as mock_idx_cls,
            patch("ragforge.cli.FastEmbedProvider"),
            patch("ragforge.cli.DeterministicEmbeddingProvider"),
        ):
            mock_service = mock_idx_cls.return_value
            mock_service.index_path = AsyncMock()
            await execute_indexing(args, settings)

            _, kwargs = mock_idx_cls.call_args
            lexical = kwargs["lexical_index"]
            assert lexical is not None
            assert lexical.index_file is None
    finally:
        get_settings.cache_clear()


def test_cli_no_args_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main([])
    assert exit_code == 0
    out, _ = capsys.readouterr()
    assert "usage:" in out.lower() or "ragforge" in out


@pytest.mark.asyncio
async def test_cli_execute_indexing_unwraps_qdrant_secret_and_validates_dimension(
    tmp_path: Path,
) -> None:
    """Verify CLI uses shared dimension resolver and unwraps qdrant_api_key SecretStr."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from ragforge.cli import execute_indexing
    from ragforge.core.config import Settings
    from ragforge.domain.exceptions import VectorDimensionMismatchError

    doc_dir = tmp_path / "docs"
    doc_dir.mkdir()
    (doc_dir / "sample.txt").write_text("CLI secret and dimension test.", encoding="utf-8")

    parser = build_parser()
    args = parser.parse_args(["index", str(doc_dir)])

    # 1. SecretStr unwrapped for AsyncQdrantClient
    settings_ok = Settings(
        embedding_provider="deterministic",
        qdrant_vector_dimension=32,
        qdrant_api_key="qdrant-cli-secret",
        _env_file=None,
    )
    mock_client = AsyncMock()
    mock_client.collection_exists.return_value = True
    mock_info = MagicMock()
    mock_info.config.params.vectors.size = 32
    mock_client.get_collection.return_value = mock_info

    with (
        patch("ragforge.cli.AsyncQdrantClient", return_value=mock_client) as mock_qdrant_cls,
        patch("ragforge.cli.IndexingService") as mock_idx_cls,
    ):
        mock_idx_cls.return_value.index_path = AsyncMock()
        await execute_indexing(args, settings_ok)

    _, q_kwargs = mock_qdrant_cls.call_args
    assert q_kwargs["api_key"] == "qdrant-cli-secret"

    # 2. Explicit fastembed dimension mismatch fails fast in CLI
    settings_bad = Settings(
        embedding_provider="fastembed",
        qdrant_vector_dimension=64,
        _env_file=None,
    )
    mock_fe = MagicMock()
    mock_fe.dimension = 384
    with patch("ragforge.cli.FastEmbedProvider", return_value=mock_fe):
        with pytest.raises(VectorDimensionMismatchError, match="does not match FastEmbed model"):
            await execute_indexing(args, settings_bad)

    # 3. CLI --provider fastembed must not bypass explicit incompatible dimension
    args_override = parser.parse_args(["index", str(doc_dir), "--provider", "fastembed"])
    settings_det_explicit = Settings(
        embedding_provider="deterministic",
        qdrant_vector_dimension=64,
        _env_file=None,
    )
    with patch("ragforge.cli.FastEmbedProvider", return_value=mock_fe):
        with pytest.raises(VectorDimensionMismatchError, match="does not match FastEmbed model"):
            await execute_indexing(args_override, settings_det_explicit)


def test_cli_index_returns_nonzero_on_partial_and_total_failure(tmp_path: Path) -> None:
    """Verify CLI index returns exit code 1 when any or all documents fail."""
    state_file = tmp_path / "state.json"

    # 1. Partial failure (1 good + 1 empty)
    partial_dir = tmp_path / "partial"
    partial_dir.mkdir()
    (partial_dir / "good.txt").write_text("Valid content.", encoding="utf-8")
    (partial_dir / "empty.txt").write_text("   \n  ", encoding="utf-8")

    exit_partial = main(["index", str(partial_dir), "--in-memory", "--state-file", str(state_file)])
    assert exit_partial == 1

    # 2. Total document failure (only empty file)
    fail_dir = tmp_path / "all_fail"
    fail_dir.mkdir()
    (fail_dir / "bad.txt").write_text("", encoding="utf-8")

    exit_total = main(["index", str(fail_dir), "--in-memory", "--state-file", str(state_file)])
    assert exit_total == 1


def test_cli_log_level_does_not_mutate_cached_settings(tmp_path: Path) -> None:
    """Verify --log-level overrides do not mutate the global cached Settings instance."""
    from ragforge.core.config import get_settings

    get_settings.cache_clear()
    try:
        cached = get_settings()
        original_level = cached.log_level

        doc_dir = tmp_path / "docs"
        doc_dir.mkdir()
        (doc_dir / "doc.txt").write_text("Settings immutability check.", encoding="utf-8")
        state_file = tmp_path / "state.json"

        target_level = "ERROR" if original_level != "ERROR" else "DEBUG"
        exit_code = main(
            [
                "index",
                str(doc_dir),
                "--in-memory",
                "--state-file",
                str(state_file),
                "--log-level",
                target_level,
            ]
        )
        assert exit_code == 0
        assert get_settings().log_level == original_level
    finally:
        get_settings.cache_clear()


def test_cli_index_prune_flag_is_opt_in_and_scoped(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify --prune is opt-in, scoped to target directory, and rejects single-file targets."""
    import json

    monkeypatch.setenv("RAGFORGE_HYBRID_ENABLED", "true")
    from ragforge.core.config import get_settings

    get_settings.cache_clear()
    try:
        target_dir = tmp_path / "target_docs"
        sibling_dir = tmp_path / "sibling_docs"
        target_dir.mkdir()
        sibling_dir.mkdir()

        keep_file = target_dir / "keep.txt"
        gone_file = target_dir / "gone.txt"
        sibling_gone = sibling_dir / "sibling_gone.txt"
        keep_file.write_text("Alpha retained knowledge.", encoding="utf-8")
        gone_file.write_text("Beta deleted knowledge.", encoding="utf-8")
        sibling_gone.write_text("Gamma sibling knowledge.", encoding="utf-8")

        state_file = tmp_path / "state.json"
        lexical_file = tmp_path / "bm25.json"

        # Initial index of both directories sharing the same state/lexical files
        assert (
            main(
                [
                    "index",
                    str(target_dir),
                    "--in-memory",
                    "--state-file",
                    str(state_file),
                    "--lexical-index-file",
                    str(lexical_file),
                ]
            )
            == 0
        )
        assert (
            main(
                [
                    "index",
                    str(sibling_dir),
                    "--in-memory",
                    "--state-file",
                    str(state_file),
                    "--lexical-index-file",
                    str(lexical_file),
                ]
            )
            == 0
        )

        # Remove one file in target_dir and one in sibling_dir from disk
        gone_file.unlink()
        sibling_gone.unlink()

        # Re-index WITHOUT --prune -> must NOT delete state records
        capsys.readouterr()
        assert (
            main(
                [
                    "index",
                    str(target_dir),
                    "--in-memory",
                    "--state-file",
                    str(state_file),
                    "--lexical-index-file",
                    str(lexical_file),
                ]
            )
            == 0
        )
        state_payload_before = json.loads(state_file.read_text(encoding="utf-8"))
        assert len(state_payload_before) == 3

        # Re-index WITH --prune -> removes gone.txt only, leaves sibling_gone untouched
        capsys.readouterr()
        assert (
            main(
                [
                    "index",
                    str(target_dir),
                    "--in-memory",
                    "--state-file",
                    str(state_file),
                    "--lexical-index-file",
                    str(lexical_file),
                    "--prune",
                ]
            )
            == 0
        )
        out, _ = capsys.readouterr()
        assert "Pruned (deleted):      1" in out
        state_payload_after = json.loads(state_file.read_text(encoding="utf-8"))
        assert str(gone_file.resolve()) not in state_payload_after
        assert str(keep_file.resolve()) in state_payload_after
        assert str(sibling_gone.resolve()) in state_payload_after

        # Single-file target with --prune must fail safely (exit code 1)
        assert (
            main(
                [
                    "index",
                    str(keep_file),
                    "--in-memory",
                    "--state-file",
                    str(state_file),
                    "--prune",
                ]
            )
            == 1
        )
    finally:
        get_settings.cache_clear()


def test_cli_index_rejects_zero_and_negative_batch_size(tmp_path: Path) -> None:
    """Verify --batch-size 0 does not silently fall back to settings.indexing_batch_size."""
    doc_dir = tmp_path / "docs"
    doc_dir.mkdir()
    (doc_dir / "doc.txt").write_text("Batch validation check.", encoding="utf-8")
    state_file = tmp_path / "state.json"

    for bad_val in ("0", "-4"):
        exit_code = main(
            [
                "index",
                str(doc_dir),
                "--in-memory",
                "--state-file",
                str(state_file),
                "--batch-size",
                bad_val,
            ]
        )
        assert exit_code == 1
        assert not state_file.exists()
