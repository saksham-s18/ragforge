"""Result persistence: ``result.json`` (complete, machine-readable) + ``report.md``."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmarks import FRAMEWORK_VERSION
from benchmarks.environment import REPO_ROOT

RESULTS_ROOT = REPO_ROOT / "benchmarks" / "results"


def _clean(value: Any) -> Any:
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


@dataclass
class RunReport:
    scenario: str
    run_id: str
    run_dir: Path
    config: dict[str, Any]
    environment: dict[str, Any] = field(default_factory=dict)
    dataset: dict[str, Any] = field(default_factory=dict)
    sections: list[dict[str, Any]] = field(default_factory=list)
    checks: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    infra: dict[str, Any] = field(default_factory=dict)
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def add(self, title: str, kind: str = "measured", **data: Any) -> dict[str, Any]:
        """``kind`` is ``measured`` (observed numbers) or ``derived``/``estimate``."""
        section = {"title": title, "kind": kind, **data}
        self.sections.append(section)
        return section

    def check(self, name: str, passed: bool, **detail: Any) -> bool:
        self.checks.append({"check": name, "passed": bool(passed), **detail})
        return passed

    @property
    def all_checks_passed(self) -> bool:
        return all(c["passed"] for c in self.checks)

    def to_dict(self) -> dict[str, Any]:
        cleaned: dict[str, Any] = _clean(
            {
                "framework_version": FRAMEWORK_VERSION,
                "scenario": self.scenario,
                "run_id": self.run_id,
                "started_at": self.started_at,
                "finished_at": datetime.now(UTC).isoformat(),
                "config": self.config,
                "environment": self.environment,
                "dataset": self.dataset,
                "infra": self.infra,
                "sections": self.sections,
                "checks": self.checks,
                "all_checks_passed": self.all_checks_passed,
                "notes": self.notes,
            }
        )
        return cleaned

    def write(self) -> Path:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        (self.run_dir / "result.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        (self.run_dir / "report.md").write_text(render_markdown(data), encoding="utf-8")
        return self.run_dir


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:,.2f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def _op_table(ops: list[dict[str, Any]]) -> list[str]:
    head = "| operation | ok | err | t/o | thr/s | p50 ms | p90 ms | p95 ms | p99 ms | max ms |"
    lines = [head, "|" + "---|" * 10]
    for op in ops:
        lat = op.get("latency", {})
        lines.append(
            "| "
            + " | ".join(
                _fmt(v)
                for v in (
                    op.get("label", op.get("operation")),
                    op.get("succeeded"),
                    sum((op.get("errors") or {}).values()),
                    op.get("timeouts"),
                    op.get("throughput_per_second"),
                    lat.get("p50_ms"),
                    lat.get("p90_ms"),
                    lat.get("p95_ms"),
                    lat.get("p99_ms"),
                    lat.get("max_ms"),
                )
            )
            + " |"
        )
    return lines


def render_markdown(data: dict[str, Any]) -> str:
    env = data.get("environment", {})
    hw = env.get("hardware", {})
    git = env.get("git", {})
    docker = env.get("docker", {})
    os_ = env.get("os", {})
    lines = [
        f"# RAGForge benchmark — {data['scenario']} ({data['run_id']})",
        "",
        f"- Started: {data['started_at']}  Finished: {data['finished_at']}",
        f"- Git: {git.get('branch')} @ {str(git.get('head'))[:12]}"
        f" (dirty entries: {git.get('dirty_entries')})",
        f"- Host: {hw.get('cpu')} · {hw.get('logical_cpus')} logical CPUs"
        f" · {hw.get('memory_gib')} GiB · {os_.get('system')} {os_.get('release')}"
        f" · Python {env.get('python', {}).get('version')}",
        f"- Docker VM: {docker.get('vm_cpus')} CPUs · {docker.get('vm_memory_gib')} GiB",
        f"- All correctness checks passed: **{data['all_checks_passed']}**",
        "",
        "## Configuration",
        "```json",
        json.dumps(data["config"], indent=2),
        "```",
        "## Dataset",
        "```json",
        json.dumps(data.get("dataset", {}), indent=2),
        "```",
    ]
    for section in data["sections"]:
        lines += ["", f"## {section['title']}  _({section['kind']})_", ""]
        ops = section.get("operations")
        if ops:
            lines += _op_table(ops)
        rest = {k: v for k, v in section.items() if k not in ("title", "kind", "operations")}
        if rest:
            lines += ["", "```json", json.dumps(rest, indent=2), "```"]
    if data["checks"]:
        lines += ["", "## Correctness checks", "", "| check | passed | detail |", "|---|---|---|"]
        for c in data["checks"]:
            detail = {k: v for k, v in c.items() if k not in ("check", "passed")}
            verdict = "PASS" if c["passed"] else "**FAIL**"
            lines.append(f"| {c['check']} | {verdict} | `{json.dumps(detail)}` |")
    if data["notes"]:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in data["notes"]]
    lines += [
        "",
        "## Infrastructure",
        "```json",
        json.dumps(data.get("infra", {}), indent=2),
        "```",
        "",
    ]
    return "\n".join(lines)
