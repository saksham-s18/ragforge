"""M1.8 offline tests: online-backfill CLI surface."""

from uuid import UUID

from ragforge.cli import build_parser
from ragforge.services.embedding_migration import BACKFILL_BATCH_SIZE


def test_start_defaults_to_an_online_backfill_and_accepts_batch_size() -> None:
    base = ["embeddings", "start", "--tenant-slug", "t", "--collection", "c", "--target", "s"]
    args = build_parser().parse_args(base)
    assert args.no_backfill is False and args.batch_size == BACKFILL_BATCH_SIZE
    args = build_parser().parse_args([*base, "--batch-size", "25", "--no-backfill"])
    assert args.no_backfill is True and args.batch_size == 25


def test_resume_takes_a_migration_id_and_bounds() -> None:
    mig = UUID(int=5)
    args = build_parser().parse_args(
        ["embeddings", "resume", str(mig), "--batch-size", "10", "--max-batches", "3"]
    )
    assert args.embeddings_command == "resume"
    assert (args.batch_size, args.max_batches) == (10, 3)
    assert str(args.migration_id) == str(mig)
