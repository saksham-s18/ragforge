"""M1.4 managed API credentials: offline unit tests.

Live PostgreSQL behaviour (lifecycle, concurrency, migration) is covered by
``tests/integration/test_m1_4_api_credentials_integration.py``.
"""

import logging
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from ragforge.api.app import create_app
from ragforge.api.dependencies import (
    get_api_credential_service,
    get_distributed_ingestion_service,
    get_rag_service,
    get_tenant_quota_guard,
    reset_dependencies,
)
from ragforge.api.security import validate_api_auth_configuration
from ragforge.core.api_keys import (
    API_KEY_LENGTH,
    generate_api_key,
    hash_api_key,
    parse_api_key,
    redact_api_key,
    verify_api_key,
)
from ragforge.core.config import Settings, api_auth_required, static_api_keys_enabled
from ragforge.core.metrics import PipelineMetrics
from ragforge.domain.enums import ApiCredentialStatus, ApiScope
from ragforge.domain.exceptions import (
    ApiKeyAuthenticationError,
    ApiKeyAuthorizationError,
    ConfigurationError,
    PersistenceError,
)
from ragforge.domain.models import (
    ApiCredentialRecord,
    AuthenticatedPrincipal,
    IssuedApiKey,
    RAGResponse,
)
from ragforge.services.api_credentials import ApiCredentialService, _FailureAuditThrottle
from ragforge.services.rag import RAGGenerationService
from tests.unit.test_m1_2_hardening import _Service

TENANT_A, TENANT_B = uuid4(), uuid4()


# --------------------------------------------------------------------------------------
# Key material
# --------------------------------------------------------------------------------------


class TestKeyMaterial:
    def test_generated_keys_are_well_formed_unique_and_high_entropy(self) -> None:
        keys = [generate_api_key() for _ in range(2000)]
        assert len({k for k, _ in keys}) == 2000
        assert len({t for _, t in keys}) == 2000
        for key_id, token in keys[:50]:
            assert len(token) == API_KEY_LENGTH == 64
            assert token.startswith(f"rfk_{key_id}_")
            assert parse_api_key(token) == key_id
            assert len(token[21:]) == 43  # 32 random bytes, url-safe base64

    @pytest.mark.parametrize(
        "bad",
        [
            "",
            "rfk_",
            "x" * 64,
            "rfk_0123456789ABCDEF_" + "a" * 43,  # uppercase key id
            "rfk_0123456789abcde_" + "a" * 44,  # short key id
            "rfk_0123456789abcdef_" + "a" * 42,  # short secret
            "rfk_0123456789abcdef_" + "a" * 42 + "=",  # padding char
            "rfk_0123456789abcdef_" + "a" * 42 + " ",
            "rfk_0123456789abcdef_" + "a" * 4000,
            "RFK_0123456789abcdef_" + "a" * 43,
        ],
    )
    def test_malformed_keys_do_not_parse(self, bad: str) -> None:
        assert parse_api_key(bad) is None

    def test_hash_verification_is_exact(self) -> None:
        _, token = generate_api_key()
        digest = hash_api_key(token)
        assert len(digest) == 64 and token[21:] not in digest
        assert verify_api_key(token, digest)
        assert not verify_api_key(token, hash_api_key(generate_api_key()[1]))
        assert not verify_api_key(token, None)  # unknown key id
        assert not verify_api_key(token[:-1] + ("A" if token[-1] != "A" else "B"), digest)

    def test_redaction_never_contains_the_secret(self) -> None:
        key_id, token = generate_api_key()
        assert redact_api_key(token) == f"rfk_{key_id}_***"
        assert redact_api_key("garbage-secret") == "<unparseable-key>"

    def test_models_do_not_expose_hash_or_plaintext(self) -> None:
        _, token = generate_api_key()
        record = ApiCredentialRecord(
            id=uuid4(),
            tenant_id=TENANT_A,
            key_id="0123456789abcdef",
            name="n",
            scopes=frozenset({ApiScope.QUERY}),
            status=ApiCredentialStatus.ACTIVE,
            created_at=datetime.now(UTC),
            created_by="t",
            secret_hash=hash_api_key(token),
        )
        assert hash_api_key(token) not in repr(record)
        assert "secret_hash" not in record.model_dump()
        assert hash_api_key(token) not in record.model_dump_json()
        issued = IssuedApiKey(credential=record, api_key=token)  # type: ignore[arg-type]
        assert token not in repr(issued) and token not in str(issued)
        assert token not in issued.model_dump_json()

    def test_effective_status(self) -> None:
        now = datetime.now(UTC)
        base: dict[str, Any] = {
            "id": uuid4(),
            "tenant_id": TENANT_A,
            "key_id": "0123456789abcdef",
            "name": "n",
            "scopes": frozenset({ApiScope.QUERY}),
            "created_at": now - timedelta(days=1),
            "created_by": "t",
        }
        active = ApiCredentialRecord(status=ApiCredentialStatus.ACTIVE, **base)  # type: ignore[arg-type]
        assert active.effective_status(now) == "active"
        expired = active.model_copy(update={"expires_at": now})
        assert expired.effective_status(now) == "expired"
        revoked = active.model_copy(update={"status": ApiCredentialStatus.REVOKED})
        assert revoked.effective_status(now) == "revoked"

    def test_failure_audit_throttle_bounds_writes(self) -> None:
        from ragforge.domain.enums import ApiCredentialEventType as E

        throttle = _FailureAuditThrottle(window_seconds=3600, max_entries=3)
        assert throttle.should_record("k1", E.AUTH_REJECTED_INVALID_SECRET)
        assert not throttle.should_record("k1", E.AUTH_REJECTED_INVALID_SECRET)
        assert throttle.should_record("k1", E.AUTH_REJECTED_SCOPE)
        for i in range(10):  # bounded memory under key-id spraying
            throttle.should_record(f"spray{i}", E.AUTH_REJECTED_INVALID_SECRET)
        assert len(throttle._seen) <= 3


# --------------------------------------------------------------------------------------
# Configuration and migration-safety rules
# --------------------------------------------------------------------------------------


class TestAuthConfiguration:
    @pytest.mark.parametrize("env", ["production", "staging"])
    def test_production_like_never_weakens_auth(self, env: str) -> None:
        with pytest.raises(ValidationError):
            Settings(env=env, api_auth_required=False, _env_file=None)
        with pytest.raises(ValidationError):  # static keys need explicit transition flag
            Settings(env=env, tenant_api_keys={str(TENANT_A): "k" * 32}, _env_file=None)
        s = Settings(
            env=env,
            tenant_api_keys={str(TENANT_A): "k" * 32},
            allow_static_api_keys=True,
            _env_file=None,
        )
        assert api_auth_required(s) and static_api_keys_enabled(s)
        assert api_auth_required(Settings(env=env, _env_file=None))

    def test_development_defaults(self) -> None:
        assert not api_auth_required(Settings(env="test", _env_file=None))
        assert api_auth_required(Settings(env="test", api_auth_required=True, _env_file=None))
        keyed = Settings(env="test", tenant_api_keys={str(TENANT_A): "a"}, _env_file=None)
        assert api_auth_required(keyed) and static_api_keys_enabled(keyed)

    def test_static_keys_cannot_impersonate_managed_format(self) -> None:
        _, token = generate_api_key()
        with pytest.raises(ValidationError):
            Settings(tenant_api_keys={str(TENANT_A): token}, _env_file=None)

    def test_production_startup_requires_a_credential_source(self) -> None:
        with pytest.raises(ConfigurationError):
            validate_api_auth_configuration(Settings(env="production", _env_file=None))
        with pytest.raises(ConfigurationError):
            validate_api_auth_configuration(Settings(env="staging", _env_file=None))
        validate_api_auth_configuration(
            Settings(env="production", database_url="postgresql://u:p@h/db", _env_file=None)
        )
        validate_api_auth_configuration(Settings(env="development", _env_file=None))

    def test_production_app_refuses_to_start_without_credentials(self) -> None:
        reset_dependencies()
        app = create_app(Settings(env="production", embedding_provider="deterministic"))
        with pytest.raises(ConfigurationError), TestClient(app):
            pass


# --------------------------------------------------------------------------------------
# HTTP auth layer with a fake credential service
# --------------------------------------------------------------------------------------


class _FakeCredentials(ApiCredentialService):
    """Behaves like the real service for a fixed set of tokens; records calls."""

    def __init__(self, tokens: dict[str, AuthenticatedPrincipal], fail: Exception | None = None):
        self.tokens = tokens
        self.fail = fail
        self.calls: list[ApiScope] = []
        self.mismatches: list[AuthenticatedPrincipal] = []

    async def authenticate(self, token: str, required_scope: ApiScope) -> AuthenticatedPrincipal:
        self.calls.append(required_scope)
        if self.fail is not None:
            raise self.fail
        principal = self.tokens.get(token)
        if principal is None:
            raise ApiKeyAuthenticationError("unknown_key")
        if required_scope not in principal.scopes:
            raise ApiKeyAuthorizationError("scope")
        return principal

    async def record_tenant_mismatch(self, principal: AuthenticatedPrincipal) -> None:
        self.mismatches.append(principal)


def _principal(tenant: UUID, *scopes: ApiScope) -> AuthenticatedPrincipal:
    return AuthenticatedPrincipal(
        tenant_id=tenant,
        scopes=frozenset(scopes),
        source="managed",
        credential_id=uuid4(),
        key_id="0123456789abcdef",
    )


def _client(
    settings: Settings, credentials: ApiCredentialService | None
) -> tuple[TestClient, _Service, Any]:
    reset_dependencies()
    svc = _Service()
    rag = _rag()
    app = create_app(settings)
    app.dependency_overrides[get_distributed_ingestion_service] = lambda: svc
    app.dependency_overrides[get_api_credential_service] = lambda: credentials
    app.dependency_overrides[get_rag_service] = lambda: rag
    app.dependency_overrides[get_tenant_quota_guard] = lambda: None
    return TestClient(app), svc, rag


def _rag() -> Any:
    from unittest.mock import AsyncMock

    rag = AsyncMock(spec=RAGGenerationService)
    rag.generate_answer.return_value = RAGResponse(
        question="q", answer="a", sources=[], provider="p", model="m"
    )
    return rag


PROD: dict[str, Any] = {
    "env": "production",
    "database_url": "postgresql://u:p@h/db",
    "embedding_provider": "deterministic",
}
INGEST_BODY = {"source_path": "a.md", "content": "x"}


class TestHttpAuthentication:
    def test_scopes_map_to_endpoints(self) -> None:
        _, ingest_tok = generate_api_key()
        _, query_tok = generate_api_key()
        fake = _FakeCredentials(
            {
                ingest_tok: _principal(TENANT_A, ApiScope.INGEST),
                query_tok: _principal(TENANT_A, ApiScope.QUERY),
            }
        )
        client, svc, rag = _client(Settings(**PROD), fake)  # type: ignore[arg-type]
        h_ing, h_q = {"X-API-Key": ingest_tok}, {"X-API-Key": query_tok}
        assert client.post("/api/v1/ingest", json=INGEST_BODY, headers=h_ing).status_code == 202
        denied = client.post("/api/v1/ingest", json=INGEST_BODY, headers=h_q)
        assert denied.status_code == 403 and "scope" in denied.json()["detail"]
        assert client.post("/api/v1/query", json={"question": "q"}, headers=h_q).status_code == 200
        assert (
            client.post("/api/v1/query", json={"question": "q"}, headers=h_ing).status_code == 403
        )
        assert client.get(f"/api/v1/jobs/{uuid4()}", headers=h_ing).status_code == 403
        assert client.post(f"/api/v1/outbox/{uuid4()}/replay", headers=h_ing).status_code == 403
        assert (
            client.delete(
                f"/api/v1/ingest/documents/{uuid4()}",
                params={"collection_id": str(uuid4())},
                headers=h_ing,
            ).status_code
            == 403
        )
        assert fake.calls == [
            ApiScope.INGEST,
            ApiScope.INGEST,
            ApiScope.QUERY,
            ApiScope.QUERY,
            ApiScope.JOBS_READ,
            ApiScope.JOBS_REPLAY,
            ApiScope.DELETE,
        ]
        assert svc.calls == [("ingest", TENANT_A)]
        assert rag.generate_answer.await_count == 1

    def test_missing_invalid_and_mismatched_requests(self) -> None:
        _, tok = generate_api_key()
        fake = _FakeCredentials({tok: _principal(TENANT_A, *ApiScope)})
        client, svc, _ = _client(Settings(**PROD), fake)  # type: ignore[arg-type]
        assert client.post("/api/v1/ingest", json=INGEST_BODY).status_code == 401
        _, unknown = generate_api_key()
        for bad in (unknown, "static-looking-key", "x" * 5000):
            res = client.post("/api/v1/ingest", json=INGEST_BODY, headers={"X-API-Key": bad})
            assert res.status_code == 403
        cross = client.get(
            f"/api/v1/jobs/{uuid4()}",
            params={"tenant_id": str(TENANT_B)},
            headers={"X-API-Key": tok},
        )
        assert cross.status_code == 403
        assert [p.tenant_id for p in fake.mismatches] == [TENANT_A]
        assert svc.calls == []

    def test_store_outage_and_missing_store_fail_closed(self) -> None:
        _, tok = generate_api_key()
        outage = _FakeCredentials({}, fail=PersistenceError("db down"))
        client, svc, _ = _client(Settings(**PROD), outage)  # type: ignore[arg-type]
        res = client.post("/api/v1/ingest", json=INGEST_BODY, headers={"X-API-Key": tok})
        assert res.status_code == 503 and "db down" not in res.text
        # Managed key presented but no credential store at all (dev): refused, not ignored.
        client, svc2, _ = _client(Settings(env="test", embedding_provider="deterministic"), None)
        res = client.post("/api/v1/ingest", json=INGEST_BODY, headers={"X-API-Key": tok})
        assert res.status_code == 503
        assert svc.calls == [] and svc2.calls == []

    def test_dev_open_mode_and_junk_headers(self) -> None:
        client, svc, _ = _client(Settings(env="test", embedding_provider="deterministic"), None)
        payload = {**INGEST_BODY, "tenant_id": str(TENANT_A)}
        assert client.post("/api/v1/ingest", json=payload).status_code == 202
        # A presented key is always verified, even when auth is optional.
        junk = client.post("/api/v1/ingest", json=payload, headers={"X-API-Key": "junk"})
        assert junk.status_code == 403
        assert svc.calls == [("ingest", TENANT_A)]

    def test_static_keys_remain_usable_during_transition(self) -> None:
        settings = Settings(
            env="production",
            database_url="postgresql://u:p@h/db",
            database_ssl_mode="verify-full",
            qdrant_url="https://qdrant.example",
            qdrant_api_key="q" * 32,
            groq_api_key="g" * 32,
            tenant_api_keys={str(TENANT_A): "legacy-static-key-a"},
            allow_static_api_keys=True,
            embedding_provider="fastembed",
        )
        _, managed = generate_api_key()
        fake = _FakeCredentials({managed: _principal(TENANT_B, ApiScope.INGEST)})
        client, svc, _ = _client(settings, fake)
        with client:  # startup validation passes with a database configured
            assert (
                client.post(
                    "/api/v1/ingest",
                    json=INGEST_BODY,
                    headers={"X-API-Key": "legacy-static-key-a"},
                ).status_code
                == 202
            )
            assert (
                client.post(
                    "/api/v1/ingest", json=INGEST_BODY, headers={"X-API-Key": managed}
                ).status_code
                == 202
            )
        assert svc.calls == [("ingest", TENANT_A), ("ingest", TENANT_B)]

    def test_no_secret_in_logs_responses_or_metrics(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level(logging.DEBUG)
        _, good = generate_api_key()
        _, bad = generate_api_key()
        static = "legacy-static-secret-value"
        settings = Settings(
            env="test",
            tenant_api_keys={str(TENANT_A): static},
            embedding_provider="deterministic",
        )
        fake = _FakeCredentials({good: _principal(TENANT_B, ApiScope.QUERY)})
        client, _, _ = _client(settings, fake)
        texts = []
        for token in (good, bad, static, static + "x"):
            for path, kw in (
                ("/api/v1/ingest", {"json": INGEST_BODY}),
                ("/api/v1/query", {"json": {"question": "q"}}),
            ):
                texts.append(client.post(path, headers={"X-API-Key": token}, **kw).text)
        metrics = client.get("/metrics").text
        logged = "\n".join(r.getMessage() for r in caplog.records)
        for secret in (good, bad, static, good[21:], bad[21:]):
            assert secret not in logged
            assert all(secret not in t for t in texts)
            assert secret not in metrics
        assert str(TENANT_A) not in metrics and str(TENANT_B) not in metrics
        assert "api_auth_failures_total" in metrics


def test_metrics_counters_are_tenant_free() -> None:
    metrics = PipelineMetrics()
    metrics.inc_auth_success()
    metrics.inc_auth_success(static_key=True)
    metrics.inc_auth_failure("revoked")
    metrics.inc_auth_failure("revoked")
    snap = metrics.snapshot()
    assert snap["api_auth_success_total"] == 2
    assert snap["api_auth_static_key_total"] == 1
    assert snap["api_auth_failures_total"] == {"revoked": 2}


@pytest.mark.asyncio
async def test_service_rejects_malformed_keys_without_touching_the_store() -> None:
    def no_uow() -> Any:
        raise AssertionError("store must not be queried for malformed keys")

    metrics = PipelineMetrics()
    service = ApiCredentialService(no_uow, metrics=metrics)
    for bad in ("", "rfk_x", "a" * 64):
        with pytest.raises(ApiKeyAuthenticationError) as exc_info:
            await service.authenticate(bad, ApiScope.QUERY)
        assert exc_info.value.reason == "malformed"
        assert bad not in str(exc_info.value) or bad == ""
    assert metrics.api_auth_failures_total == {"malformed": 3}
