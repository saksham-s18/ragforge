"""Benchmark configuration: profiles (JSON) plus ``--set section.key=value`` overrides."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

PROFILES_DIR = Path(__file__).resolve().parent / "profiles"


@dataclass(frozen=True)
class DatasetConfig:
    """Deterministic synthetic corpus shape (same seed => byte-identical corpus)."""

    seed: int = 1337
    tenants: int = 1
    collections_per_tenant: int = 1
    documents_per_collection: int = 200
    # Document length in words: log-normal around ``words_median``, clipped.
    words_median: int = 350
    words_sigma: float = 0.6
    words_min: int = 40
    words_max: int = 3000
    vocabulary_size: int = 6000
    queries_per_collection: int = 60
    # 0 = every tenant gets the same number of documents; > 0 = Zipf exponent for uneven
    # tenants (tenant 0 largest), used by noisy-neighbour experiments.
    tenant_skew: float = 0.0


@dataclass(frozen=True)
class WorkloadConfig:
    """Load generation. Closed loop by default; open loop when ``rate_per_second`` is set."""

    concurrency: int = 8
    warmup_seconds: float = 5.0
    measure_seconds: float = 20.0
    repetitions: int = 1
    timeout_seconds: float = 30.0
    rate_per_second: float | None = None
    strategies: tuple[str, ...] = ("dense", "sparse", "hybrid")
    top_k: int = 10


@dataclass(frozen=True)
class PipelineConfig:
    """Ingestion/indexing topology under test."""

    embedding_provider: str = "deterministic"  # or "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"  # used when provider is fastembed
    embedding_dimension: int = 64  # deterministic provider only
    embedding_threads: int = 0  # CPU threads per process for fastembed; 0 = application default
    indexing_workers: int = 1
    outbox_publishers: int = 1
    kafka_partitions: int = 6
    worker_batch_size: int = 32
    outbox_batch_size: int = 32
    db_pool_size: int = 10
    api_processes: int = 1


@dataclass(frozen=True)
class TargetConfig:
    """Where to run. Only explicitly configured, local RAGForge test services are allowed."""

    postgres_admin_url: str = ""  # e.g. postgresql://user:pw@localhost:5433/postgres
    qdrant_url: str = ""
    kafka_bootstrap_servers: str = ""
    allow_remote: bool = False
    keep_resources: bool = False  # keep scratch DB/indexes/topics for inspection


@dataclass(frozen=True)
class BenchConfig:
    scenario: str = "components"
    profile: str = "default"
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    # Scenario-specific knobs (documented per scenario), e.g. {"sizes": [100, 1000]}.
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, redact: bool = True) -> dict[str, Any]:
        data = asdict(self)
        if redact:
            data["target"]["postgres_admin_url"] = redact_url(self.target.postgres_admin_url)
        return data


_SECTIONS = {
    "dataset": DatasetConfig,
    "workload": WorkloadConfig,
    "pipeline": PipelineConfig,
    "target": TargetConfig,
}


def redact_url(url: str) -> str:
    """Drop credentials from a URL before it is written anywhere."""
    if "@" not in url or "://" not in url:
        return url
    scheme, rest = url.split("://", 1)
    return f"{scheme}://***@{rest.split('@', 1)[1]}"


def _coerce(current: Any, raw: str) -> Any:
    if isinstance(current, bool):
        return raw.lower() in ("1", "true", "yes", "on")
    if isinstance(current, int) and not isinstance(current, bool):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, tuple):
        # Accept both a JSON list (`["dense","hybrid"]`) and a comma list (`dense,hybrid`).
        if raw.strip().startswith("["):
            return tuple(json.loads(raw))
        return tuple(p.strip() for p in raw.split(",") if p.strip())
    if current is None:
        try:
            return float(raw)
        except ValueError:
            return None if raw.lower() in ("", "none", "null") else raw
    return raw


def _section(kind: type, values: dict[str, Any]) -> Any:
    known = {f.name for f in fields(kind)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown {kind.__name__} keys: {sorted(unknown)}")
    clean = {k: tuple(v) if isinstance(v, list) else v for k, v in values.items()}
    return kind(**clean)


SCENARIO_NAMES = (
    "ingestion",
    "retrieval",
    "components",
    "workers",
    "multitenant",
    "migration",
    "reliability",
    "provisioning",
    "lexical",
    "scale",
    "quality",
)


def _scenario_params(params: dict[str, Any], scenario: str) -> dict[str, Any]:
    """Profiles key params by scenario name; a flat dict applies to any scenario."""
    if any(name in params for name in SCENARIO_NAMES):
        return dict(params.get(scenario, {}))
    return params


def load_config(
    scenario: str, profile: str | None, overrides: list[str], target: TargetConfig
) -> BenchConfig:
    """Profile JSON (``benchmarks/profiles/<name>.json``) + ``section.key=value`` overrides."""
    raw: dict[str, Any] = {}
    profile_name = profile or "default"
    if profile:
        path = Path(profile)
        if not path.exists():
            path = PROFILES_DIR / f"{profile}.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        profile_name = path.stem
    cfg = BenchConfig(
        scenario=scenario,
        profile=profile_name,
        dataset=_section(DatasetConfig, raw.get("dataset", {})),
        workload=_section(WorkloadConfig, raw.get("workload", {})),
        pipeline=_section(PipelineConfig, raw.get("pipeline", {})),
        target=target,
        params=_scenario_params(dict(raw.get("params", {})), scenario),
    )
    for item in overrides:
        key, _, value = item.partition("=")
        section, _, name = key.strip().partition(".")
        if section == "params":
            params = dict(cfg.params)
            try:
                params[name] = json.loads(value)
            except json.JSONDecodeError:
                params[name] = value
            cfg = replace(cfg, params=params)
            continue
        if section not in _SECTIONS or not name:
            raise ValueError(f"Override must look like section.key=value, got {item!r}")
        current = getattr(cfg, section)
        if not hasattr(current, name):
            raise ValueError(f"Unknown setting {key!r}")
        cfg = replace(
            cfg, **{section: replace(current, **{name: _coerce(getattr(current, name), value)})}
        )
    return cfg
