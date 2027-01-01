"""Operator commands of M2.8: certificates and the failover of real LLM providers."""

import json
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from ragforge.adapters import tls_check
from ragforge.cli import build_parser
from ragforge.cli_ops import execute_ops_command
from ragforge.core.config import Settings

GROQ, OPENAI = "g" * 20, "o" * 20


class Providers:
    """Both LLM providers behind one address."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.status = {"groq": 200, "openai": 200}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                name = self.path.split("/")[1]
                outer.calls.append((name, self.headers["Authorization"]))
                message = {"role": "assistant", "content": "OK"}
                body: dict[str, Any] = {
                    "id": "x", "object": "chat.completion", "created": 0, "model": "m",
                    "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }  # fmt: skip
                if outer.status[name] != 200:
                    body = {"error": {"message": "no", "type": "x"}}
                raw = json.dumps(body).encode()
                self.send_response(outer.status[name])
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def providers(monkeypatch: pytest.MonkeyPatch) -> Iterator[Providers]:
    found = Providers()
    address = f"http://127.0.0.1:{found.server.server_port}"
    monkeypatch.setenv("GROQ_BASE_URL", f"{address}/groq")
    monkeypatch.setenv("OPENAI_BASE_URL", f"{address}/openai/v1")
    yield found
    found.server.shutdown()
    found.server.server_close()


def _settings(**options: Any) -> Settings:
    given = {"groq_api_key": GROQ, "openai_api_key": OPENAI}
    return Settings(_env_file=None, **{**given, **options})


async def _ops(settings: Settings, *arguments: str) -> int:
    return await execute_ops_command(build_parser().parse_args(["ops", *arguments]), settings)


async def test_the_llm_check_spends_nothing_without_a_limit(
    providers: Providers, capsys: pytest.CaptureFixture[str]
) -> None:
    assert await _ops(_settings(), "llm", "--json") == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["mode"] == "dry-run" and plan["calls"] == 2
    assert 0 < plan["most_it_can_cost_usd"] < 0.01
    for limit in ([], ["--max-cost-usd", "0"], ["--max-cost-usd", "-1"]):
        with pytest.raises(ValueError, match="max-cost-usd"):
            await _ops(_settings(), "llm", "--execute", *limit)
    with pytest.raises(ValueError, match="no price"):
        await _ops(_settings(llm_model="unheard-of"), "llm")
    assert providers.calls == []


async def test_the_llm_check_proves_the_failover(
    providers: Providers, capsys: pytest.CaptureFixture[str]
) -> None:
    assert await _ops(_settings(), "llm", "--execute", "--max-cost-usd", "0.05", "--json") == 0
    report = json.loads(capsys.readouterr().out)
    assert [c["check"] for c in report["checks"]] == ["primary", "failover"]
    assert report["spending"]["calls"] == 2
    # One question each: the second never reached the primary, and no key went astray.
    assert providers.calls == [
        ("groq", f"Bearer {GROQ}"),
        ("openai", f"Bearer {OPENAI}"),
    ]


async def test_the_llm_check_stays_below_its_limit(
    providers: Providers, capsys: pytest.CaptureFixture[str]
) -> None:
    assert await _ops(_settings(), "llm", "--execute", "--max-cost-usd", "0.0001") == 2
    assert providers.calls == []
    assert "budget" in capsys.readouterr().out


async def test_the_llm_check_reports_a_refused_fallback_key(
    providers: Providers, capsys: pytest.CaptureFixture[str]
) -> None:
    providers.status["openai"] = 401
    assert await _ops(_settings(), "llm", "--execute", "--max-cost-usd", "0.05") == 2
    shown = capsys.readouterr().out
    assert "LLMAuthenticationError" in shown
    assert OPENAI not in shown
    assert (
        await _ops(
            _settings(llm_fallback_provider=""), "llm", "--execute", "--max-cost-usd", "0.05"
        )
        == 2
    )  # a warning: there is nothing to fail over to


def test_services_without_verified_tls_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GROQ_BASE_URL", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    settings = _settings(
        database_url="postgresql://u:secret@127.0.0.1:1/x",
        database_ssl_mode="require",
        qdrant_url="http://127.0.0.1:1",
        kafka_bootstrap_servers="127.0.0.1:1,127.0.0.2:1",
        llm_fallback_provider="",
    )
    found = tls_check.endpoints(settings)
    assert [e.name for e in found] == ["postgres", "qdrant", "kafka", "kafka", "llm groq"]
    assert (found[-1].host, found[-1].port) == ("api.groq.com", 443)
    results = [tls_check.check(endpoint) for endpoint in found[:4]]
    assert {(r.status, r.message) for r in results} == {
        ("error", "is used without a verified certificate")
    }
    assert "secret" not in str(results)


def test_a_postgresql_server_without_tls_is_reported() -> None:
    with socket.create_server(("127.0.0.1", 0)) as server:

        def answer() -> None:
            connection, _ = server.accept()
            with connection:
                assert connection.recv(8) == b"\x00\x00\x00\x08\x04\xd2\x16\x2f"
                connection.sendall(b"N")

        threading.Thread(target=answer, daemon=True).start()
        port = server.getsockname()[1]
        settings = _settings(
            database_url=f"postgresql://u:p@127.0.0.1:{port}/x", database_ssl_mode="verify-full"
        )
        result = tls_check.check(tls_check.endpoints(settings)[0])
    assert (result.status, result.message) == ("error", "the server does not offer TLS")
