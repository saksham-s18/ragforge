"""The settings reference matches the code, and the deployment files name real settings."""

import re
from pathlib import Path

from ragforge.adapters.postgres.operations import PipelineBacklog
from ragforge.api.observability import render_prometheus
from ragforge.cli_ops import settings_reference
from ragforge.core.metrics import PipelineMetrics
from ragforge.core.resources import backup_status

ROOT = Path(__file__).parents[2]
_READ_BY_LIBRARIES = {"GROQ_BASE_URL", "OPENAI_BASE_URL", "SSL_CERT_FILE"}


def _documented() -> set[str]:
    return set(re.findall(r"^\| `(\w+)` \|", settings_reference(), re.MULTILINE))


def test_the_settings_reference_is_current() -> None:
    # After changing a setting: replace the table with the output of 'ragforge config reference'.
    text = (ROOT / "docs/configuration.md").read_text(encoding="utf-8")
    assert settings_reference() in text


def test_every_setting_is_described() -> None:
    assert [row for row in settings_reference().splitlines() if row.endswith("|  |")] == []


def test_deployment_files_name_only_existing_settings() -> None:
    # Unknown variables are ignored at startup, so a typing error would silently leave a
    # default (for example a limit) in place.
    settings = _documented() | _READ_BY_LIBRARIES
    for name in ("deploy/production.env.example", "deploy/rehearsal/rehearsal.env", ".env.example"):
        lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
        used = {m[1] for line in lines if (m := re.match(r"#?\s?([A-Z][A-Z0-9_]+)=\S*$", line))}
        assert used and used <= settings, (name, used - settings)


def test_alerts_use_only_exported_metrics() -> None:
    metrics = PipelineMetrics()
    metrics.observe_http_request("/api/v1/query", "POST", 200, 0.1)
    metrics.inc_auth_failure("invalid")
    metrics.inc_upload_rejected("busy")
    metrics.observe_extraction(1.0, "crashed")
    metrics.set_extraction_plan(2, 1)
    metrics.set_llm_fallback_available(True)
    metrics.set_llm_primary_paused(False)
    metrics.set_llm_budget_used(0.5)
    metrics.observe_operation("generation", 1.0, provider="p", model="m")
    resources = dict.fromkeys(
        ("container_memory_bytes", "container_memory_limit_bytes", "container_oom_kills_total"), 0.0
    )
    resources |= backup_status("missing")
    backlog = PipelineBacklog(0, 0, 0, 0.0, 0, 0, 0.0, 0, 0).to_dict()
    exported = render_prometheus(metrics, backlog, resources)
    alerts = (ROOT / "deploy/prometheus/alerts.yml").read_text(encoding="utf-8")
    used = set(re.findall(r"ragforge_[a-z_]+", alerts))
    assert len(used) > 5
    for name in used:
        assert re.search(rf"^{name}[ {{]", exported, re.MULTILINE), name


def test_alerts_link_to_existing_runbooks() -> None:
    alerts = (ROOT / "deploy/prometheus/alerts.yml").read_text(encoding="utf-8")
    guide = (ROOT / "docs/operations.md").read_text(encoding="utf-8")
    sections = {
        line.lstrip("# ").lower().replace(" ", "-")
        for line in guide.splitlines()
        if line.startswith("#")
    }
    linked = set(re.findall(r"docs/operations\.md#([\w-]+)", alerts))
    assert linked and linked <= sections
