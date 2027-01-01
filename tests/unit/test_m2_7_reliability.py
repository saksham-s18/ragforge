"""M2.7: provider failover, limits across replicas, resource gauges and deployment files."""

import re
from pathlib import Path
from uuid import uuid4

import pytest
import yaml
from fastapi import HTTPException
from fastapi.testclient import TestClient

from ragforge.api.app import create_app
from ragforge.api.dependencies import (
    get_fallback_llm_provider,
    get_primary_llm_provider,
    get_rag_service,
)
from ragforge.api.limits import RequestLimiter, per_process
from ragforge.api.observability import render_prometheus
from ragforge.core.config import Settings
from ragforge.core.metrics import PipelineMetrics
from ragforge.core.production import production_config_issues
from ragforge.core.resources import backup_status, container_usage
from ragforge.domain.enums import ApiScope
from ragforge.domain.exceptions import (
    AllLLMProvidersFailedError,
    LLMAuthenticationError,
    LLMProviderUnavailableError,
    LLMTimeoutError,
)
from ragforge.domain.models import GenerationRequest, GenerationResponse
from ragforge.ports.llm import BaseLLMProvider
from ragforge.services import llm_router
from ragforge.services.llm_router import LLMRouter

ROOT = Path(__file__).parents[2]
REQUEST = GenerationRequest(prompt="Question")


class Provider(BaseLLMProvider):
    def __init__(self, name: str) -> None:
        self.name = name
        self.error: Exception | None = None
        self.calls = 0

    @property
    def provider_name(self) -> str:
        return self.name

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return GenerationResponse(text="A", provider=self.name, model="m")


class Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def monotonic(self) -> float:
        return self.now

    perf_counter = monotonic


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(llm_router, "time", clock)
    return clock


def _router() -> tuple[LLMRouter, Provider, Provider, PipelineMetrics]:
    primary, fallback, metrics = Provider("groq"), Provider("openai"), PipelineMetrics()
    return LLMRouter(primary, fallback, metrics=metrics), primary, fallback, metrics


async def _ask(router: LLMRouter, times: int = 1) -> set[str]:
    return {(await router.generate(REQUEST)).provider for _ in range(times)}


# --- Failover -------------------------------------------------------------------------------


async def test_a_primary_that_keeps_failing_is_left_alone_and_tried_again(clock: Clock) -> None:
    router, primary, _, metrics = _router()
    primary.error = LLMTimeoutError("slow", provider="groq")
    assert await _ask(router, 3) == {"openai"}
    assert metrics.llm_primary_paused is True
    assert await _ask(router, 20) == {"openai"}
    assert primary.calls == 3

    clock.now += 31  # one question tries it, and the next ones do not wait for it again
    assert await _ask(router, 5) == {"openai"}
    assert primary.calls == 4

    clock.now += 31
    primary.error = None
    assert await _ask(router, 2) == {"groq"}
    assert metrics.llm_primary_paused is False


async def test_single_failures_do_not_pause_the_primary(clock: Clock) -> None:
    router, primary, _, metrics = _router()
    for _ in range(5):
        primary.error = LLMProviderUnavailableError("503", provider="groq")
        assert await _ask(router, 2) == {"openai"}
        primary.error = None
        assert await _ask(router) == {"groq"}
    assert metrics.llm_primary_paused is False


async def test_a_paused_primary_is_asked_when_the_fallback_fails(clock: Clock) -> None:
    router, primary, fallback, _ = _router()
    primary.error = LLMTimeoutError("slow", provider="groq")
    await _ask(router, 3)
    primary.error, fallback.error = None, LLMTimeoutError("slow", provider="openai")
    assert await _ask(router) == {"groq"}
    # That it answered ends the pause.
    assert await _ask(router, 3) == {"groq"}

    primary.error = LLMProviderUnavailableError("503", provider="groq")
    with pytest.raises(AllLLMProvidersFailedError) as both:
        await _ask(router)
    assert both.value.primary_error is primary.error
    assert both.value.fallback_error is fallback.error


async def test_without_a_usable_fallback_the_primary_is_never_paused(clock: Clock) -> None:
    primary = Provider("groq")
    primary.error = LLMTimeoutError("slow", provider="groq")
    router = LLMRouter(primary)
    for _ in range(6):
        with pytest.raises(LLMTimeoutError):
            await router.generate(REQUEST)
    assert primary.calls == 6

    router, primary, fallback, _ = _router()
    primary.error = LLMTimeoutError("slow", provider="groq")
    fallback.error = LLMAuthenticationError("no", provider="openai")
    for _ in range(6):
        with pytest.raises((LLMTimeoutError, AllLLMProvidersFailedError)):
            await router.generate(REQUEST)
    assert (primary.calls, fallback.calls) == (6, 1)


@pytest.mark.parametrize(("fallback_key", "retries"), [("k" * 20, 0), (None, 1)])
def test_a_hanging_primary_leaves_time_for_the_fallback(
    fallback_key: str | None, retries: int
) -> None:
    settings = Settings(
        _env_file=None,
        groq_api_key="g" * 20,  # type: ignore[arg-type]
        openai_api_key=fallback_key,  # type: ignore[arg-type]
        llm_provider="groq",
        llm_fallback_provider="openai",
    )
    primary = get_primary_llm_provider(settings)
    # The router repeats: the provider's client would hide a second call from the budget.
    assert primary._client.max_retries == 0  # type: ignore[attr-defined]
    assert get_rag_service(settings)._llm_router._retries == retries
    longest = settings.llm_timeout * (1 + retries)
    if fallback_key:
        assert longest < settings.query_timeout_seconds
        fallback = get_fallback_llm_provider(settings)
        assert fallback is not None and fallback._client.max_retries == 0  # type: ignore[attr-defined]


def test_a_timeout_that_disables_the_fallback_is_reported() -> None:
    def warned(**values: object) -> bool:
        settings = Settings(_env_file=None, **values)  # type: ignore[arg-type]
        issues = production_config_issues(settings, "api")
        return any(issue.setting == "RAGFORGE_LLM_TIMEOUT" for issue in issues)

    assert warned(llm_timeout=60, llm_fallback_provider="openai")
    assert not warned(llm_timeout=30, llm_fallback_provider="openai")
    assert not warned(llm_timeout=60, llm_fallback_provider="")


# --- Limits of several API processes --------------------------------------------------------


def test_replicas_together_admit_no_more_than_the_limit() -> None:
    def admitted(replicas: int) -> int:
        settings = Settings(_env_file=None, api_replicas=replicas, rate_limit_query_per_minute=100)
        tenant, total = uuid4(), 0
        for _ in range(replicas):
            limiter = RequestLimiter(settings, clock=lambda: 0.0)
            for _ in range(200):
                try:
                    limiter.check_tenant(tenant, ApiScope.QUERY)
                    total += 1
                except HTTPException as exc:
                    assert exc.status_code == 429
        return total

    assert [admitted(n) for n in (1, 2, 4)] == [100, 100, 100]
    assert admitted(3) == 99


def test_share_of_a_limit() -> None:
    assert per_process(0, 4) == 0  # "no limit" stays that
    assert per_process(2, 4) == 1  # never locked out completely
    assert per_process(16, 2) == 8


async def test_concurrent_queries_are_shared_too() -> None:
    settings = Settings(_env_file=None, api_replicas=2, max_concurrent_queries_per_tenant=2)
    limiter, tenant = RequestLimiter(settings), uuid4()
    async with limiter.query_slot(tenant):
        with pytest.raises(HTTPException):
            async with limiter.query_slot(tenant):
                pass


# --- Resources ------------------------------------------------------------------------------


def test_container_usage(tmp_path: Path) -> None:
    assert container_usage(tmp_path) == {}
    for name, content in {
        "memory.current": "900\n",
        "memory.max": "1000\n",
        "memory.stat": "anon 500\ninactive_file 300\n",
        "memory.events": "low 0\noom_kill 2\n",
        "cpu.stat": "usage_usec 2500000\nthrottled_usec 500000\n",
    }.items():
        (tmp_path / name).write_text(content, encoding="ascii")
    assert container_usage(tmp_path) == {
        "container_memory_bytes": 600,
        "container_memory_limit_bytes": 1000,
        "container_oom_kills_total": 2,
        "container_cpu_seconds_total": 2.5,
        "container_cpu_throttled_seconds_total": 0.5,
    }
    (tmp_path / "memory.max").write_text("max\n", encoding="ascii")
    assert "container_memory_limit_bytes" not in container_usage(tmp_path)


def test_backup_status(tmp_path: Path) -> None:
    file = tmp_path / "last"
    never = {"backup_last_success_timestamp_seconds": 0.0, "backup_last_size_bytes": 0.0}
    assert backup_status(None) == {}
    assert backup_status(str(file)) == never
    file.write_text("damaged", encoding="ascii")
    assert backup_status(str(file)) == never
    file.write_text("1798300000 4096 ragforge-20261229T000000Z.dump.age\n", encoding="ascii")
    assert backup_status(str(file)) == {
        "backup_last_success_timestamp_seconds": 1798300000.0,
        "backup_last_size_bytes": 4096.0,
    }


def test_metrics_endpoint_reports_the_backup(tmp_path: Path) -> None:
    (tmp_path / "last").write_text("5 7 name", encoding="ascii")
    settings = Settings(_env_file=None, env="test", backup_status_file=str(tmp_path / "last"))
    with TestClient(create_app(settings)) as client:
        text = client.get("/metrics", headers={"Accept": "text/plain"}).text
        assert "ragforge_backup_last_success_timestamp_seconds 5.0" in text
        assert client.get("/metrics").json()["resources"]["backup_last_size_bytes"] == 7


def test_resources_have_the_right_metric_type() -> None:
    text = render_prometheus(PipelineMetrics(), None, {"a_total": 1.0, "b_bytes": 2.0})
    assert "# TYPE ragforge_a_total counter" in text
    assert "# TYPE ragforge_b_bytes gauge" in text


# --- Deployment files -----------------------------------------------------------------------


def _alerts() -> list[dict[str, dict[str, str]]]:
    text = (ROOT / "deploy/prometheus/alerts.yml").read_text(encoding="utf-8")
    return [rule for group in yaml.safe_load(text)["groups"] for rule in group["rules"]]


def test_every_alert_says_what_to_do_and_reaches_somebody() -> None:
    config = yaml.safe_load(
        (ROOT / "deploy/prometheus/alertmanager.yml").read_text(encoding="utf-8")
    )
    names = {str(rule["alert"]) for rule in _alerts()}
    assert len(names) == len(_alerts()) > 20
    for rule in _alerts():
        assert {"summary", "action", "runbook"} <= rule["annotations"].keys(), rule["alert"]
        assert rule["labels"]["severity"] in {"page", "ticket", "none"}
    # The severities without a route of their own go to the ticket channel.
    receivers = {receiver["name"] for receiver in config["receivers"]}
    assert receivers == {"page", "ticket", "heartbeat"} and config["route"]["receiver"] == "ticket"
    # An alert named in a route or inhibition exists.
    for rule in config["inhibit_rules"]:
        for matcher in rule["source_matchers"] + rule["target_matchers"]:
            pattern = matcher.split('"')[1]
            assert any(re.fullmatch(pattern, name) for name in names), matcher


def test_alert_channels_are_secret_files() -> None:
    text = (ROOT / "deploy/prometheus/alertmanager.yml").read_text(encoding="utf-8")
    for receiver in yaml.safe_load(text)["receivers"]:
        for kind, entries in receiver.items():
            if kind != "name":
                assert all(not {"api_url", "url"} & entry.keys() for entry in entries)


@pytest.mark.parametrize("name", ["production", "backup", "monitoring"])
def test_containers_have_no_more_rights_than_they_need(name: str) -> None:
    compose = yaml.safe_load((ROOT / f"deploy/compose.{name}.yml").read_text(encoding="utf-8"))
    checked = 0
    for service, options in compose["services"].items():
        if "image" not in options:
            continue  # an addition to a service of another file
        checked += 1
        assert options["read_only"] is True, service
        assert options["cap_drop"] == ["ALL"], service
        assert options["security_opt"] == ["no-new-privileges:true"], service
        assert options["mem_limit"] and options["pids_limit"], service
        assert all(port.startswith("127.0.0.1:") for port in options.get("ports", ())), service
    assert checked


def test_images_of_others_are_pinned() -> None:
    for file in ("deploy/compose.monitoring.yml", "deploy/rehearsal/compose.yml"):
        services = yaml.safe_load((ROOT / file).read_text(encoding="utf-8"))["services"]
        for name, options in services.items():
            image = options.get("image", "${}")
            assert "${" in image or "@sha256:" in image, (file, name)
    for file in ("Dockerfile", "deploy/backup/Dockerfile"):
        text = (ROOT / file).read_text(encoding="utf-8")
        images = re.findall(r"^FROM (\S+)", text, re.MULTILINE)
        assert images and all("@sha256:" in image for image in images), file
