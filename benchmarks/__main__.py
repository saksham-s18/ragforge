"""``python -m benchmarks <scenario> [options]`` — see benchmarks/README section in README.md."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path

from benchmarks.config import TargetConfig, load_config
from benchmarks.context import BenchContext
from benchmarks.dataset import SyntheticCorpus
from benchmarks.environment import REPO_ROOT, capture_environment
from benchmarks.infra import BenchInfra, new_run_id
from benchmarks.report import RESULTS_ROOT, RunReport
from benchmarks.scenarios import SCENARIOS
from benchmarks.system import CONTAINERS

if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m benchmarks", description=__doc__)
    parser.add_argument("scenario", choices=sorted(SCENARIOS))
    parser.add_argument("--profile", help="profile name in benchmarks/profiles or a JSON path")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="override, e.g. --set workload.concurrency=16 --set params.sizes=[100,1000]",
    )
    parser.add_argument(
        "--postgres",
        default=os.environ.get("RAGFORGE_BENCH_POSTGRES_URL", ""),
        help="admin URL of the RAGForge *test* PostgreSQL server (a scratch DB is created)",
    )
    parser.add_argument("--qdrant", default=os.environ.get("RAGFORGE_BENCH_QDRANT_URL", ""))
    parser.add_argument("--kafka", default=os.environ.get("RAGFORGE_BENCH_KAFKA_BOOTSTRAP", ""))
    parser.add_argument("--keep", action="store_true", help="keep scratch resources")
    parser.add_argument("--allow-remote", action="store_true")
    parser.add_argument("--results-dir", default=str(RESULTS_ROOT))
    parser.add_argument("--label", default="", help="free-text label stored in the report")
    return parser


def _scrub_environment() -> None:
    """Drop RAGFORGE_* from this process: in-process Settings must see only the run's
    explicit values (targets were already read into ``args``)."""
    for key in [k for k in os.environ if k.upper().startswith("RAGFORGE_")]:
        del os.environ[key]


async def _run(args: argparse.Namespace) -> int:
    _scrub_environment()
    target = TargetConfig(
        postgres_admin_url=args.postgres,
        qdrant_url=args.qdrant,
        kafka_bootstrap_servers=args.kafka,
        allow_remote=args.allow_remote,
        keep_resources=args.keep,
    )
    cfg = load_config(args.scenario, args.profile, args.set, target)
    run_id = new_run_id()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(args.results_dir) / f"{stamp}_{args.scenario}_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    report = RunReport(args.scenario, run_id, run_dir, cfg.to_dict())
    if args.label:
        report.notes.append(f"label: {args.label}")
    report.environment = capture_environment(CONTAINERS)
    corpus = SyntheticCorpus(cfg.dataset)
    report.dataset = corpus.describe()
    infra = BenchInfra(target, run_id=run_id, kafka_partitions=cfg.pipeline.kafka_partitions)
    scenario = SCENARIOS[args.scenario]
    exit_code = 0
    try:
        await infra.setup(kafka=scenario.needs_kafka)
        report.infra = {
            "database": infra.database,
            "qdrant_collection": infra.qdrant_collection,
            "topics": [infra.indexing_topic, infra.dlq_topic] if scenario.needs_kafka else [],
            "owners": infra.owners,
        }
        ctx = BenchContext(cfg, infra, report, run_dir, corpus)
        await scenario.run(ctx)
        if not report.all_checks_passed:
            exit_code = 2
    except Exception as exc:  # noqa: BLE001 - recorded, then cleanup still runs
        report.notes.append(f"RUN FAILED: {type(exc).__name__}: {exc}")
        (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        exit_code = 1
    finally:
        try:
            report.infra["teardown"] = await infra.teardown()
        except Exception as exc:  # noqa: BLE001
            report.infra["teardown_error"] = f"{type(exc).__name__}: {exc}"
            exit_code = exit_code or 1
        report.write()
    print(f"{args.scenario}: results in {run_dir} (exit {exit_code})")
    return exit_code


def main() -> int:
    return asyncio.run(_run(_parser().parse_args()))


if __name__ == "__main__":
    sys.exit(main())
