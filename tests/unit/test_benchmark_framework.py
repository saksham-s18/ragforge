"""Offline tests for the M1.7 benchmark framework (no services required)."""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from pathlib import Path

import pytest
from benchmarks import infra as infra_mod
from benchmarks.config import DatasetConfig, TargetConfig, load_config, redact_url
from benchmarks.dataset import SyntheticCorpus, documents_per_tenant
from benchmarks.faults import FaultProxy
from benchmarks.infra import BenchInfra, SafetyError, verify_target
from benchmarks.processes import sanitized_env
from benchmarks.report import RunReport, render_markdown
from benchmarks.resources import sample_process
from benchmarks.runner import OperationError, closed_loop, fixed_workload, open_loop
from benchmarks.stats import OperationStats, merge, percentile, summarize
from benchmarks.system import BenchSystem

LOCAL = TargetConfig(
    postgres_admin_url="postgresql://u:secret@localhost:5433/postgres",
    qdrant_url="http://localhost:6333",
    kafka_bootstrap_servers="localhost:19092",
)


# ----- statistics -----------------------------------------------------------------------
def test_percentile_matches_linear_interpolation() -> None:
    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 50) == pytest.approx(50.5)
    assert percentile(values, 99) == pytest.approx(99.01)
    assert percentile([3.0], 95) == 3.0
    assert math.isnan(percentile([], 50))


def test_summarize_reports_milliseconds_and_all_percentiles() -> None:
    summary = summarize([0.001, 0.002, 0.003, 0.004])
    assert summary["count"] == 4
    assert summary["max_ms"] == 4.0
    assert {"p50_ms", "p90_ms", "p95_ms", "p99_ms", "mean_ms"} <= set(summary)
    assert summarize([]) == {"count": 0}


def test_operation_stats_rates_and_merge() -> None:
    a = OperationStats("q", latencies=[0.1, 0.2], wall_seconds=1.0)
    a.error("http_503")
    a.timeouts = 1
    b = OperationStats("q", latencies=[0.3], wall_seconds=1.0)
    data = a.to_dict()
    assert data["attempts"] == 4
    assert data["error_rate"] == 0.25 and data["timeout_rate"] == 0.25
    merged = merge("q", [a, b]).to_dict()
    assert merged["succeeded"] == 3
    assert merged["throughput_per_second"] == 1.5  # wall time adds up across repetitions


# ----- deterministic dataset -------------------------------------------------------------
def test_corpus_is_byte_identical_for_the_same_seed() -> None:
    cfg = DatasetConfig(seed=7, documents_per_collection=20)
    first = [d.content for d in SyntheticCorpus(cfg).documents(0, 0)]
    second = [d.content for d in SyntheticCorpus(cfg).documents(0, 0)]
    assert first == second
    other = [d.content for d in SyntheticCorpus(DatasetConfig(seed=8)).documents(0, 0)[:20]]
    assert other != first


def test_document_generation_is_order_independent() -> None:
    corpus = SyntheticCorpus(DatasetConfig(seed=3))
    late = corpus.document(0, 0, 17).content
    _ = [corpus.document(0, 0, i) for i in range(17)]
    assert corpus.document(0, 0, 17).content == late


def test_anchors_are_unique_and_queries_have_an_exact_oracle() -> None:
    cfg = DatasetConfig(seed=11, tenants=2, documents_per_collection=50, queries_per_collection=30)
    corpus = SyntheticCorpus(cfg)
    docs = {d.source_path: d for t in range(2) for d in corpus.documents(t, 0)}
    anchors = [d.anchor for d in docs.values()]
    assert len(set(anchors)) == len(anchors)
    for tenant in range(2):
        for query in corpus.queries(tenant, 0):
            expected = docs[query.expected_source_path]
            assert expected.anchor in query.text.split()
            assert expected.source_path.startswith(f"bench/t{tenant:03d}/")
            # The anchor is in exactly one document of the whole corpus.
            assert [d for d in docs.values() if expected.anchor in d.content] == [expected]


def test_document_lengths_respect_bounds_and_skew() -> None:
    cfg = DatasetConfig(words_min=60, words_max=200, documents_per_collection=40)
    words = [d.words for d in SyntheticCorpus(cfg).documents(0, 0)]
    assert min(words) >= 60 and max(words) <= 200 + 3  # + two anchors (+ revision marker)
    skewed = documents_per_tenant(
        DatasetConfig(tenants=4, documents_per_collection=100, tenant_skew=1.0)
    )
    assert skewed[0] == 100 and skewed == sorted(skewed, reverse=True) and skewed[-1] < 100


# ----- configuration ---------------------------------------------------------------------
def test_overrides_are_typed_and_validated() -> None:
    cfg = load_config(
        "retrieval",
        None,
        [
            "workload.concurrency=16",
            "workload.strategies=dense,hybrid",
            "dataset.words_sigma=0.5",
            "target.keep_resources=true",
            "params.sizes=[100, 200]",
        ],
        LOCAL,
    )
    assert cfg.workload.concurrency == 16
    assert cfg.workload.strategies == ("dense", "hybrid")
    assert cfg.dataset.words_sigma == 0.5
    assert cfg.target.keep_resources is True
    assert cfg.params["sizes"] == [100, 200]
    with pytest.raises(ValueError):
        load_config("retrieval", None, ["workload.nope=1"], LOCAL)
    with pytest.raises(ValueError):
        load_config("retrieval", None, ["concurrency=1"], LOCAL)


def test_profiles_load() -> None:
    for profile in Path("benchmarks/profiles").glob("*.json"):
        load_config("ingestion", profile.stem, [], LOCAL)


def test_credentials_are_redacted_in_recorded_config() -> None:
    cfg = load_config("ingestion", None, [], LOCAL)
    assert "secret" not in json.dumps(cfg.to_dict())
    assert redact_url("postgresql://u:pw@h:1/db") == "postgresql://***@h:1/db"
    assert redact_url("http://localhost:6333") == "http://localhost:6333"


# ----- safety guards ---------------------------------------------------------------------
def test_non_loopback_targets_are_refused() -> None:
    with pytest.raises(SafetyError):
        verify_target("postgres", "tcp://db.example.com:5432", 5432, LOCAL)


@pytest.mark.parametrize("owner", [None, "fleetpulse-postgres", "ragforge-a,ragforge-b"])
def test_ports_not_owned_by_a_single_ragforge_container_are_refused(
    monkeypatch: pytest.MonkeyPatch, owner: str | None
) -> None:
    monkeypatch.setattr(infra_mod, "_container_for_port", lambda port: owner)
    with pytest.raises(SafetyError):
        verify_target("kafka", "localhost:9092", 9092, LOCAL)


def test_ragforge_owned_loopback_port_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(infra_mod, "_container_for_port", lambda port: "ragforge-postgres")
    assert "ragforge-postgres" in verify_target("postgres", "tcp://127.0.0.1:5433", 5432, LOCAL)


def test_resource_names_are_run_scoped_and_protected() -> None:
    bench = BenchInfra(LOCAL, run_id="abc123def")
    assert bench.database == "ragforge_bench_abc123def"
    assert bench.qdrant_collection.startswith("bench_abc123def")
    assert bench.indexing_topic.startswith("ragforge.bench.abc123def.")
    assert bench.database_url.endswith("/ragforge_bench_abc123def")
    with pytest.raises(SafetyError):
        bench.track_qdrant_collection("ragforge_chunks")
    with pytest.raises(SafetyError):
        bench.track_qdrant_collection("bench_otherrun")
    with pytest.raises(SafetyError):
        BenchInfra(LOCAL, run_id="../../x")
    with pytest.raises(SafetyError):
        bench.qdrant_name("Bad-Name")
    env = bench.app_env()
    assert all(k.startswith("RAGFORGE_") for k in env)
    assert env["RAGFORGE_QDRANT_COLLECTION"] == bench.qdrant_collection


def test_subprocess_environment_drops_ambient_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGFORGE_DATABASE_URL", "postgresql://prod")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_x")
    monkeypatch.setenv("OPENAI_API_KEY", "sk_x")
    env = sanitized_env({"RAGFORGE_QDRANT_URL": "http://localhost:6333"})
    assert "RAGFORGE_DATABASE_URL" not in env and "GROQ_API_KEY" not in env
    assert "OPENAI_API_KEY" not in env
    assert env["RAGFORGE_QDRANT_URL"] == "http://localhost:6333"


# ----- runner phases ---------------------------------------------------------------------
async def test_closed_loop_discards_warmup_operations() -> None:
    started: list[float] = []

    async def op(seq: int) -> None:
        started.append(time.perf_counter())
        await asyncio.sleep(0.01)

    t0 = time.perf_counter()
    stats = await closed_loop(
        "x", op, concurrency=2, warmup_seconds=0.2, measure_seconds=0.3, timeout=1.0
    )
    in_window = [t for t in started if t0 + 0.2 <= t < t0 + 0.5]
    assert len(started) > stats.attempts  # warm-up operations ran but were not recorded
    assert abs(stats.attempts - len(in_window)) <= 2
    assert stats.wall_seconds == 0.3


async def test_errors_and_timeouts_are_classified_not_raised() -> None:
    async def op(item: int) -> None:
        if item == 0:
            raise OperationError("http_503")
        if item == 1:
            await asyncio.sleep(1.0)
        if item == 2:
            raise RuntimeError("boom")

    stats = await fixed_workload("x", [0, 1, 2, 3], op, concurrency=4, timeout=0.05)
    assert stats.errors == {"http_503": 1, "RuntimeError": 1}
    assert stats.timeouts == 1 and len(stats.latencies) == 1


async def test_open_loop_measures_from_scheduled_arrival() -> None:
    async def op(seq: int) -> None:
        await asyncio.sleep(0.05)

    stats = await open_loop(
        "x", op, rate_per_second=40, warmup_seconds=0.1, measure_seconds=0.3, timeout=1.0
    )
    assert 8 <= stats.attempts <= 14
    assert min(stats.latencies) >= 0.045


# ----- fault proxy -----------------------------------------------------------------------
async def test_fault_proxy_forwards_cuts_and_restores() -> None:
    async def echo(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        while data := await reader.read(1024):
            writer.write(data)
            await writer.drain()
        writer.close()

    server = await asyncio.start_server(echo, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    proxy = FaultProxy("127.0.0.1", port)
    listen = await asyncio.to_thread(proxy.start)
    try:

        async def roundtrip() -> bytes:
            reader, writer = await asyncio.open_connection("127.0.0.1", listen)
            writer.write(b"ping")
            await writer.drain()
            data = await asyncio.wait_for(reader.read(4), 2)
            writer.close()
            return data

        assert await roundtrip() == b"ping"
        await asyncio.to_thread(proxy.down)
        with pytest.raises((ConnectionError, OSError, asyncio.IncompleteReadError, AssertionError)):
            assert await roundtrip() == b"ping"
        assert proxy.refused_total >= 1
        await asyncio.to_thread(proxy.up)
        assert await roundtrip() == b"ping"
    finally:
        await asyncio.to_thread(proxy.stop)
        server.close()


# ----- reporting and metrics parsing ------------------------------------------------------
def test_report_writes_json_and_markdown(tmp_path: Path) -> None:
    report = RunReport("retrieval", "abc123def", tmp_path, {"k": 1})
    report.add(
        "load",
        operations=[OperationStats("dense", [0.01], wall_seconds=1).to_dict()],
        odd=float("nan"),
    )
    report.check("isolation", True, leaks=0)
    report.check("broken", False)
    out = report.write()
    data = json.loads((out / "result.json").read_text())
    assert data["sections"][0]["odd"] is None  # NaN never reaches JSON
    assert data["all_checks_passed"] is False
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "**FAIL**" in md and "| dense |" in md
    assert render_markdown(data) == md


def test_worker_metrics_are_parsed_from_structured_logs(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()

    def line(count: int, total: float) -> str:
        snap = {
            "processing_latency": {"count": count, "total_seconds": total},
            "embedding_latency": {"count": count, "total_seconds": total / 4},
            "qdrant_upsert_latency": {"count": count, "total_seconds": total / 4},
        }
        message = f"pipeline_metrics role=indexing_worker snapshot={json.dumps(snap)}"
        return json.dumps({"level": "INFO", "message": message})

    (logs / "indexer0.log").write_text("\n".join([line(10, 1.0), "noise", line(30, 3.0)]))
    system = BenchSystem.__new__(BenchSystem)
    system.run_dir = tmp_path
    snaps = system.worker_metrics()
    assert snaps["indexer0"]["processing_latency"]["count"] == 30
    breakdown = BenchSystem.stage_breakdown(
        snaps,
        {"indexer0": json.loads(json.loads(line(10, 1.0))["message"].split(" snapshot=", 1)[1])},
    )
    assert breakdown["events"] == 20
    assert breakdown["avg_event_ms"] == pytest.approx(100.0)
    assert breakdown["share"]["postgres_and_other"] == pytest.approx(0.5)


def test_process_sampling_reads_own_process() -> None:
    sample = sample_process(os.getpid())
    assert sample is not None and sample.rss_bytes > 1_000_000 and sample.cpu_seconds >= 0


def test_profile_params_are_selected_per_scenario() -> None:
    cfg = load_config("workers", "smoke", [], LOCAL)
    assert cfg.params == {
        "indexer_counts": [1, 2],
        "publisher_counts": [1],
        "backlog_documents": 60,
    }
    assert load_config("retrieval", "smoke", [], LOCAL).params == {}


def test_scenario_registry_matches_configurable_names() -> None:
    from benchmarks.config import SCENARIO_NAMES
    from benchmarks.scenarios import SCENARIOS

    assert set(SCENARIOS) == set(SCENARIO_NAMES)
    assert all(s.description.strip() for s in SCENARIOS.values())


def test_tuple_overrides_accept_json_and_comma_lists() -> None:
    from benchmarks.config import TargetConfig, load_config

    for raw in ('["dense"]', "dense", '["dense","hybrid"]', "dense, hybrid"):
        cfg = load_config("retrieval", None, [f"workload.strategies={raw}"], TargetConfig())
        assert cfg.workload.strategies[0] == "dense"
        assert all(s in ("dense", "sparse", "hybrid") for s in cfg.workload.strategies)


async def test_teardown_deletes_only_this_runs_consumer_groups_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from benchmarks import infra as infra_mod
    from benchmarks.config import TargetConfig
    from benchmarks.infra import BenchInfra

    async def no_sleep(_s: float) -> None:
        return None

    monkeypatch.setattr(infra_mod.asyncio, "sleep", no_sleep)
    bench = BenchInfra(TargetConfig(), run_id="r0000000000001")
    other = "ragforge-bench-r0000000000002"
    groups = {bench.consumer_group, f"{bench.consumer_group}-replay", other, "fleetpulse"}
    busy = {f"{bench.consumer_group}-replay": 2}  # refuses deletion twice (members linger)

    class Admin:
        async def list_consumer_groups(self) -> list[tuple[str, str]]:
            return [(g, "consumer") for g in sorted(groups)]

        async def delete_consumer_groups(self, names: list[str]) -> None:
            (name,) = names
            if busy.get(name, 0) > 0:
                busy[name] -= 1
                raise RuntimeError("NON_EMPTY_GROUP")
            groups.discard(name)

    deleted, left = await bench._drop_groups(Admin())
    assert left == []
    assert sorted(deleted) == sorted([bench.consumer_group, f"{bench.consumer_group}-replay"])
    assert groups == {other, "fleetpulse"}
