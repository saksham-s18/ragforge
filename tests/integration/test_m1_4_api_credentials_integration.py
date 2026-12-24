"""M1.4 managed API credentials against a real PostgreSQL.

Covers storage (hash only), lifecycle (create / revoke / expire / rotate / complete),
scope enforcement, tenant isolation, concurrency, the HTTP layer, the admin CLI, secret
leakage, and the Alembic upgrade/downgrade of the credential schema (in a dedicated,
throw-away database).
"""

import asyncio
import json
import logging
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from ragforge.adapters.postgres import (
    PostgresUnitOfWork,
    check_postgres_health,
    create_postgres_engine,
    create_session_factory,
    ensure_tenant,
)
from ragforge.api.app import create_app
from ragforge.api.dependencies import (
    get_api_credential_service,
    get_distributed_ingestion_service,
    reset_dependencies,
)
from ragforge.cli_api_keys import execute_api_keys_command
from ragforge.core.api_keys import generate_api_key, hash_api_key
from ragforge.core.config import Settings
from ragforge.core.metrics import PipelineMetrics
from ragforge.domain.enums import ApiScope
from ragforge.domain.exceptions import (
    ApiCredentialConflictError,
    ApiCredentialNotFoundError,
    ApiCredentialStateError,
    ApiKeyAuthenticationError,
    ApiKeyAuthorizationError,
    PersistenceError,
)
from ragforge.services.api_credentials import ApiCredentialService
from tests.unit.test_m1_2_hardening import _Service

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
ALL = [ApiScope.QUERY]


def _pg_url() -> str:
    return (
        os.environ.get("RAGFORGE_TEST_DATABASE_URL")
        or os.environ.get("RAGFORGE_DATABASE_URL")
        or "postgresql+asyncpg://postgres:postgres@localhost:5433/ragforge"
    )


def _key_id(token: str) -> str:
    return token[4:20]  # rfk_<16 hex key id>_<secret>


def _secret(token: str) -> str:
    return token[21:]


def _alembic(url: str) -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", url)
    return cfg


class _Clock:
    def __init__(self) -> None:
        self.now = datetime.now(UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, delta: timedelta) -> None:
        self.now += delta


class _Env:
    def __init__(self, session_factory: Any) -> None:
        self.session_factory = session_factory
        self.clock = _Clock()
        self.metrics = PipelineMetrics()
        self.service = self.make_service()

    def uow(self) -> PostgresUnitOfWork:
        return PostgresUnitOfWork(self.session_factory)

    def make_service(self, **kwargs: Any) -> ApiCredentialService:
        kwargs.setdefault("clock", self.clock)
        kwargs.setdefault("metrics", self.metrics)
        return ApiCredentialService(self.uow, **kwargs)

    async def tenant(self, status: str = "active") -> UUID:
        tid = uuid4()
        async with self.uow() as uow:
            await ensure_tenant(uow.session, tenant_id=tid, slug=f"m14-{tid.hex[:12]}", name="m14")
            if status != "active":
                await uow.session.execute(
                    text("UPDATE tenants SET status = :s WHERE id = :t"), {"s": status, "t": tid}
                )
            await uow.commit()
        return tid

    async def scalar(self, sql: str, **params: Any) -> Any:
        async with self.uow() as uow:
            value = (await uow.session.execute(text(sql), params)).scalar()
            await uow.commit()
        return value

    async def events(self, key_id: str) -> list[str]:
        async with self.uow() as uow:
            rows = (
                await uow.session.execute(
                    text(
                        "SELECT event_type FROM api_credential_events WHERE key_id = :k ORDER BY id"
                    ),
                    {"k": key_id},
                )
            ).scalars()
            result = list(rows)
            await uow.commit()
        return result


@pytest.fixture
async def env() -> Any:
    url = _pg_url()
    engine = create_postgres_engine(database_url=url)
    try:
        if not await check_postgres_health(engine):
            pytest.skip(f"PostgreSQL unavailable at {url}")
    except Exception as exc:
        await engine.dispose()
        pytest.skip(f"PostgreSQL unavailable: {exc}")
    await asyncio.to_thread(command.upgrade, _alembic(url), "head")
    try:
        yield _Env(create_session_factory(engine))
    finally:
        await engine.dispose()


async def _issue(env: _Env, tenant: UUID, scopes: list[ApiScope] | None = None, **kw: Any) -> Any:
    return await env.service.create(
        tenant_id=tenant, name="svc", scopes=scopes or ALL, actor="test", **kw
    )


# --------------------------------------------------------------------------------------
# Storage and verification
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_only_hash_is_stored_and_key_authenticates(env: _Env) -> None:
    tid = await env.tenant()
    issued = await _issue(env, tid, [ApiScope.QUERY, ApiScope.INGEST])
    token = issued.api_key.get_secret_value()
    secret_part = _secret(token)
    kid = issued.credential.key_id

    row_text = await env.scalar("SELECT c::text FROM api_credentials c WHERE key_id = :k", k=kid)
    assert token not in row_text and secret_part not in row_text
    assert await env.scalar(
        "SELECT secret_hash FROM api_credentials WHERE key_id = :k", k=kid
    ) == hash_api_key(token)
    audit_text = await env.scalar(
        "SELECT string_agg(e::text, '|') FROM api_credential_events e WHERE key_id = :k", k=kid
    )
    assert secret_part not in audit_text

    principal = await env.service.authenticate(token, ApiScope.INGEST)
    assert principal.tenant_id == tid and principal.key_id == kid and principal.source == "managed"
    first_use = await env.scalar("SELECT last_used_at FROM api_credentials WHERE key_id=:k", k=kid)
    assert first_use is not None

    env.clock.advance(timedelta(seconds=10))  # within the 60 s write interval
    await env.service.authenticate(token, ApiScope.QUERY)
    assert (
        await env.scalar("SELECT last_used_at FROM api_credentials WHERE key_id=:k", k=kid)
        == first_use
    )
    env.clock.advance(timedelta(seconds=120))
    await env.service.authenticate(token, ApiScope.QUERY)
    assert (
        await env.scalar("SELECT last_used_at FROM api_credentials WHERE key_id=:k", k=kid)
        > first_use
    )


@pytest.mark.asyncio
async def test_malformed_unknown_and_wrong_secret_are_rejected(env: _Env) -> None:
    tid = await env.tenant()
    issued = await _issue(env, tid)
    token = issued.api_key.get_secret_value()
    kid = issued.credential.key_id

    for bad in ["", "garbage", token + "x", token[:-1], token.upper(), " " + token]:
        with pytest.raises(ApiKeyAuthenticationError) as exc_info:
            await env.service.authenticate(bad, ApiScope.QUERY)
        assert exc_info.value.reason == "malformed"
    _, unknown = generate_api_key()
    with pytest.raises(ApiKeyAuthenticationError) as exc_info:
        await env.service.authenticate(unknown, ApiScope.QUERY)
    assert exc_info.value.reason == "unknown_key"

    _, other_secret = generate_api_key(kid)  # right key id, wrong secret
    for _ in range(3):
        with pytest.raises(ApiKeyAuthenticationError) as exc_info:
            await env.service.authenticate(other_secret, ApiScope.QUERY)
        assert exc_info.value.reason == "invalid_secret"
    # Audited, but throttled to one row per key/reason window.
    assert (await env.events(kid)).count("auth_rejected_invalid_secret") == 1
    assert env.metrics.api_auth_failures_total["invalid_secret"] == 3
    # The genuine key still works.
    assert (await env.service.authenticate(token, ApiScope.QUERY)).tenant_id == tid


@pytest.mark.asyncio
async def test_duplicate_key_ids_are_impossible_and_retried(env: _Env) -> None:
    tid = await env.tenant()
    existing = await _issue(env, tid)
    dup_kid = existing.credential.key_id
    calls: list[str] = []

    def colliding_then_fresh() -> tuple[str, str]:
        if not calls:
            calls.append("dup")
            return generate_api_key(dup_kid)
        calls.append("fresh")
        return generate_api_key()

    issued = await env.make_service(key_generator=colliding_then_fresh).create(
        tenant_id=tid, name="retry", scopes=ALL, actor="test"
    )
    assert calls == ["dup", "fresh"] and issued.credential.key_id != dup_kid

    always_dup = env.make_service(key_generator=lambda: generate_api_key(dup_kid))
    with pytest.raises(ApiCredentialConflictError):
        await always_dup.create(tenant_id=tid, name="x", scopes=ALL, actor="test")
    assert await env.scalar("SELECT count(*) FROM api_credentials WHERE key_id=:k", k=dup_kid) == 1


# --------------------------------------------------------------------------------------
# Lifecycle: expiration, revocation, rotation
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_expired_keys_are_rejected(env: _Env) -> None:
    tid = await env.tenant()
    issued = await _issue(env, tid, expires_at=env.clock.now + timedelta(hours=1))
    token = issued.api_key.get_secret_value()
    await env.service.authenticate(token, ApiScope.QUERY)
    env.clock.advance(timedelta(hours=1))
    with pytest.raises(ApiKeyAuthenticationError) as exc_info:
        await env.service.authenticate(token, ApiScope.QUERY)
    assert exc_info.value.reason == "expired"
    assert "auth_rejected_expired" in await env.events(issued.credential.key_id)
    with pytest.raises(ApiCredentialStateError):
        await _issue(env, tid, expires_at=env.clock.now - timedelta(seconds=1))


@pytest.mark.asyncio
async def test_revocation_is_immediate_idempotent_and_audited(env: _Env) -> None:
    tid = await env.tenant()
    issued = await _issue(env, tid)
    token = issued.api_key.get_secret_value()
    kid = issued.credential.key_id
    revoked = await env.service.revoke(tenant_id=tid, key_id=kid, actor="ops", reason="leak")
    assert revoked.status == "revoked" and revoked.revoked_reason == "leak"
    again = await env.service.revoke(tenant_id=tid, key_id=kid, actor="ops")
    assert again.revoked_at == revoked.revoked_at and again.revoked_reason == "leak"
    with pytest.raises(ApiKeyAuthenticationError) as exc_info:
        await env.service.authenticate(token, ApiScope.QUERY)
    assert exc_info.value.reason == "revoked"
    events = await env.events(kid)
    assert events.count("revoked") == 1 and "auth_rejected_revoked" in events


@pytest.mark.asyncio
async def test_rotation_overlap_then_expiry_of_old_key(env: _Env) -> None:
    tid = await env.tenant()
    old = await _issue(env, tid, [ApiScope.QUERY, ApiScope.JOBS_READ])
    new = await env.service.rotate(
        tenant_id=tid, key_id=old.credential.key_id, actor="ops", overlap=timedelta(hours=2)
    )
    assert new.credential.scopes == old.credential.scopes
    assert new.credential.tenant_id == tid
    assert new.credential.rotated_from_id == old.credential.id
    old_token, new_token = old.api_key.get_secret_value(), new.api_key.get_secret_value()

    # Overlap: both keys work, so clients can switch without downtime.
    for token in (old_token, new_token):
        assert (await env.service.authenticate(token, ApiScope.JOBS_READ)).tenant_id == tid
    # A second concurrent rotation of the same key is refused.
    with pytest.raises(ApiCredentialStateError):
        await env.service.rotate(tenant_id=tid, key_id=old.credential.key_id, actor="ops")

    env.clock.advance(timedelta(hours=2, seconds=1))
    with pytest.raises(ApiKeyAuthenticationError) as exc_info:
        await env.service.authenticate(old_token, ApiScope.QUERY)
    assert exc_info.value.reason == "expired"
    assert (await env.service.authenticate(new_token, ApiScope.QUERY)).tenant_id == tid
    events = await env.events(old.credential.key_id)
    assert "rotated" in events


@pytest.mark.asyncio
async def test_rotation_completion_and_zero_overlap_retire_old_key_now(env: _Env) -> None:
    tid = await env.tenant()
    old = await _issue(env, tid)
    new = await env.service.rotate(
        tenant_id=tid, key_id=old.credential.key_id, actor="ops", overlap=timedelta(days=1)
    )
    with pytest.raises(ApiCredentialStateError):  # only rotation products can complete
        await env.service.complete_rotation(
            tenant_id=tid, key_id=old.credential.key_id, actor="ops"
        )
    done = await env.service.complete_rotation(
        tenant_id=tid, key_id=new.credential.key_id, actor="ops"
    )
    assert done.id == old.credential.id and done.status == "revoked"
    with pytest.raises(ApiKeyAuthenticationError):
        await env.service.authenticate(old.api_key.get_secret_value(), ApiScope.QUERY)
    await env.service.authenticate(new.api_key.get_secret_value(), ApiScope.QUERY)
    assert "rotation_completed" in await env.events(old.credential.key_id)

    # overlap=0 revokes immediately; revoked keys cannot be rotated again.
    immediate = await env.service.rotate(
        tenant_id=tid, key_id=new.credential.key_id, actor="ops", overlap=timedelta(0)
    )
    with pytest.raises(ApiKeyAuthenticationError):
        await env.service.authenticate(new.api_key.get_secret_value(), ApiScope.QUERY)
    await env.service.authenticate(immediate.api_key.get_secret_value(), ApiScope.QUERY)
    with pytest.raises(ApiCredentialStateError):
        await env.service.rotate(tenant_id=tid, key_id=new.credential.key_id, actor="ops")


@pytest.mark.asyncio
async def test_rotation_keeps_lifetime_policy_for_expiring_keys(env: _Env) -> None:
    tid = await env.tenant()
    old = await _issue(env, tid, expires_at=env.clock.now + timedelta(days=90))
    env.clock.advance(timedelta(days=80))
    new = await env.service.rotate(
        tenant_id=tid, key_id=old.credential.key_id, actor="ops", overlap=timedelta(days=30)
    )
    assert new.credential.expires_at is not None
    assert abs(new.credential.expires_at - (env.clock.now + timedelta(days=90))) < timedelta(
        seconds=1
    )
    # The overlap never extends an old key beyond its original expiry.
    old_expiry = await env.scalar(
        "SELECT expires_at FROM api_credentials WHERE id = :i", i=old.credential.id
    )
    assert old_expiry == old.credential.expires_at


# --------------------------------------------------------------------------------------
# Authorization: scopes and tenants
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scopes_are_enforced_least_privilege(env: _Env) -> None:
    tid = await env.tenant()
    query_only = await _issue(env, tid, [ApiScope.QUERY])
    token = query_only.api_key.get_secret_value()
    await env.service.authenticate(token, ApiScope.QUERY)
    for scope in (ApiScope.INGEST, ApiScope.DELETE, ApiScope.JOBS_READ, ApiScope.JOBS_REPLAY):
        with pytest.raises(ApiKeyAuthorizationError):
            await env.service.authenticate(token, scope)
    assert "auth_rejected_scope" in await env.events(query_only.credential.key_id)
    with pytest.raises(ApiCredentialStateError):
        await env.service.create(tenant_id=tid, name="none", scopes=[], actor="t")
    with pytest.raises(ApiCredentialStateError):
        await env.service.create(tenant_id=tid, name="bad", scopes=["admin"], actor="t")


@pytest.mark.asyncio
async def test_credentials_never_cross_tenants(env: _Env) -> None:
    ta, tb = await env.tenant(), await env.tenant()
    a_key = await _issue(env, ta)
    kid = a_key.credential.key_id
    # Tenant B's administrative scope cannot see or touch tenant A's credential.
    assert await env.service.list(tb, include_revoked=True) == []
    with pytest.raises(ApiCredentialNotFoundError):
        await env.service.revoke(tenant_id=tb, key_id=kid, actor="b")
    with pytest.raises(ApiCredentialNotFoundError):
        await env.service.rotate(tenant_id=tb, key_id=kid, actor="b")
    principal = await env.service.authenticate(a_key.api_key.get_secret_value(), ApiScope.QUERY)
    assert principal.tenant_id == ta
    # The database itself forbids a rotation chain across tenants.
    with pytest.raises(PersistenceError):
        async with env.uow() as uow:
            await uow.credentials.insert(
                credential_id=uuid4(),
                tenant_id=tb,
                key_id=generate_api_key()[0],
                secret_hash=hash_api_key(generate_api_key()[1]),
                hash_algorithm="sha256",
                name="cross",
                scopes=frozenset(ALL),
                created_at=env.clock.now,
                created_by="t",
                expires_at=None,
                rotated_from_id=a_key.credential.id,
            )
    # Unknown tenants cannot receive credentials.
    with pytest.raises(ApiCredentialNotFoundError):
        await _issue(env, uuid4())
    # A suspended tenant's keys stop working.
    suspended = await env.tenant()
    s_key = await _issue(env, suspended)
    await env.scalar("UPDATE tenants SET status='suspended' WHERE id=:t RETURNING id", t=suspended)
    with pytest.raises(ApiKeyAuthenticationError) as exc_info:
        await env.service.authenticate(s_key.api_key.get_secret_value(), ApiScope.QUERY)
    assert exc_info.value.reason == "tenant_inactive"


# --------------------------------------------------------------------------------------
# Concurrency
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_authentication_and_revocation(env: _Env) -> None:
    tid = await env.tenant()
    issued = await _issue(env, tid)
    token = issued.api_key.get_secret_value()
    service = env.make_service(last_used_interval_seconds=0)  # write on every success

    async def auth() -> Any:
        try:
            return await service.authenticate(token, ApiScope.QUERY)
        except ApiKeyAuthenticationError as exc:
            return exc

    before = [asyncio.create_task(auth()) for _ in range(25)]
    revoke = asyncio.create_task(
        service.revoke(tenant_id=tid, key_id=issued.credential.key_id, actor="ops")
    )
    during = [asyncio.create_task(auth()) for _ in range(25)]
    results = await asyncio.gather(*before, revoke, *during)
    outcomes = [r for r in results if not hasattr(r, "status")]
    # Every outcome is either a success or a clean "revoked" rejection: no errors.
    for outcome in outcomes:
        assert getattr(outcome, "tenant_id", None) == tid or (
            isinstance(outcome, ApiKeyAuthenticationError) and outcome.reason == "revoked"
        )
    # Once revocation has committed, every authentication fails.
    after = await asyncio.gather(*(auth() for _ in range(25)))
    assert all(isinstance(r, ApiKeyAuthenticationError) and r.reason == "revoked" for r in after)
    # last_used updates never resurrected the credential.
    assert (
        await env.scalar(
            "SELECT status FROM api_credentials WHERE key_id = :k", k=issued.credential.key_id
        )
        == "revoked"
    )


@pytest.mark.asyncio
async def test_concurrent_rotations_produce_a_single_successor(env: _Env) -> None:
    tid = await env.tenant()
    old = await _issue(env, tid)
    services = [env.make_service() for _ in range(5)]
    results = await asyncio.gather(
        *(
            s.rotate(tenant_id=tid, key_id=old.credential.key_id, actor=f"op{i}")
            for i, s in enumerate(services)
        ),
        return_exceptions=True,
    )
    successes = [r for r in results if not isinstance(r, BaseException)]
    assert len(successes) == 1
    assert all(
        isinstance(r, ApiCredentialStateError) for r in results if isinstance(r, BaseException)
    )
    assert (
        await env.scalar(
            "SELECT count(*) FROM api_credentials WHERE rotated_from_id = :i AND status='active'",
            i=old.credential.id,
        )
        == 1
    )


# --------------------------------------------------------------------------------------
# HTTP layer, CLI and secret leakage
# --------------------------------------------------------------------------------------


def _app(env: _Env, svc: _Service, **overrides: Any) -> Any:
    reset_dependencies()
    settings = Settings(
        env="production",
        database_url=_pg_url(),
        embedding_provider="deterministic",
        _env_file=None,
        **overrides,
    )
    app = create_app(settings)
    app.dependency_overrides[get_distributed_ingestion_service] = lambda: svc
    app.dependency_overrides[get_api_credential_service] = lambda: env.service
    return app


@pytest.mark.asyncio
async def test_http_endpoints_enforce_managed_keys_and_never_leak_secrets(
    env: _Env, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    ta, tb = await env.tenant(), await env.tenant()
    ingest_key = (await _issue(env, ta, [ApiScope.INGEST])).api_key.get_secret_value()
    query_key = (await _issue(env, ta, [ApiScope.QUERY])).api_key.get_secret_value()
    revoked = await _issue(env, ta, [ApiScope.INGEST])
    await env.service.revoke(tenant_id=ta, key_id=revoked.credential.key_id, actor="ops")
    _, forged = generate_api_key(revoked.credential.key_id)
    svc = _Service()
    body = {"source_path": "a.md", "content": "x"}
    responses = []
    async with AsyncClient(
        transport=ASGITransport(app=_app(env, svc)), base_url="http://t"
    ) as client:

        async def ingest(headers: dict[str, str], payload: dict[str, Any] = body) -> Any:
            res = await client.post("/api/v1/ingest", json=payload, headers=headers)
            responses.append(res.text)
            return res

        assert (await ingest({})).status_code == 401
        assert (await ingest({"X-API-Key": ingest_key})).status_code == 202
        assert svc.calls == [("ingest", ta)]  # tenant came from the key
        mismatch = await ingest({"X-API-Key": ingest_key}, {**body, "tenant_id": str(tb)})
        assert mismatch.status_code == 403
        scope_denied = await ingest({"X-API-Key": query_key})
        assert scope_denied.status_code == 403 and "scope" in scope_denied.json()["detail"]
        for bad in (revoked.api_key.get_secret_value(), forged, "rfk_short"):
            res = await ingest({"X-API-Key": bad})
            assert res.status_code == 403
            assert res.json() == {"detail": "API key is not authorized for this tenant."}
        job = await client.get(f"/api/v1/jobs/{uuid4()}", headers={"X-API-Key": ingest_key})
        assert job.status_code == 403  # jobs:read not granted
    assert len(svc.calls) == 1
    assert "auth_rejected_tenant_mismatch" in await env.events(_key_id(ingest_key))

    secrets_ = [ingest_key, query_key, revoked.api_key.get_secret_value(), forged]
    logged = "\n".join(r.getMessage() for r in caplog.records)
    for token in secrets_:
        assert token not in logged and _secret(token) not in logged
        assert all(token not in text_ for text_ in responses)


@pytest.mark.asyncio
async def test_store_outage_fails_closed(env: _Env) -> None:
    tid = await env.tenant()
    token = (await _issue(env, tid, [ApiScope.INGEST])).api_key.get_secret_value()
    broken_url = urlunsplit(urlsplit(_pg_url())._replace(netloc="postgres:wrong@localhost:1"))
    broken_engine = create_postgres_engine(database_url=broken_url)
    broken = ApiCredentialService(lambda: PostgresUnitOfWork(create_session_factory(broken_engine)))
    env.service = broken
    svc = _Service()
    try:
        async with AsyncClient(
            transport=ASGITransport(app=_app(env, svc)), base_url="http://t"
        ) as client:
            res = await client.post(
                "/api/v1/ingest",
                json={"source_path": "a.md", "content": "x"},
                headers={"X-API-Key": token},
            )
        assert res.status_code == 503 and svc.calls == []
    finally:
        await broken_engine.dispose()


@pytest.mark.asyncio
async def test_admin_cli_lifecycle_prints_secret_once(
    env: _Env, capsys: pytest.CaptureFixture[str]
) -> None:
    slug = f"m14cli-{uuid4().hex[:10]}"
    settings = Settings(_env_file=None)

    async def run(*argv: str) -> str:
        from ragforge.cli import build_parser

        args = build_parser().parse_args(["api-keys", *argv])
        assert await execute_api_keys_command(args, settings, uow_factory=env.uow) == 0
        return capsys.readouterr().out

    created = await run(
        "create", "--tenant-slug", slug, "--create-tenant", "--name", "ci",
        "--scope", "query", "--scope", "ingest", "--json",
    )  # fmt: skip
    payload = json.loads(created)
    token, kid = payload["api_key"], payload["key_id"]
    assert token.startswith(f"rfk_{kid}_") and payload["scopes"] == ["ingest", "query"]
    listed = await run("list", "--tenant-slug", slug)
    assert kid in listed and token not in listed and _secret(token) not in listed
    rotated = json.loads(
        await run(
            "rotate", "--tenant-slug", slug, "--key-id", kid, "--overlap-hours", "1", "--json"
        )
    )
    new_token, new_kid = rotated["api_key"], rotated["key_id"]
    assert new_kid != kid and new_token != token
    completed = await run("complete-rotation", "--tenant-slug", slug, "--key-id", new_kid)
    assert kid in completed and "revoked" in completed and new_token not in completed
    revoked = await run("revoke", "--tenant-slug", slug, "--key-id", new_kid, "--reason", "done")
    assert "revoked" in revoked
    final = await run("list", "--tenant-slug", slug, "--include-revoked", "--json")
    assert {v["status"] for v in json.loads(final)} == {"revoked"}
    assert token not in final and new_token not in final


# --------------------------------------------------------------------------------------
# Alembic upgrade / downgrade in an isolated scratch database
# --------------------------------------------------------------------------------------


def _with_database(url: str, name: str) -> str:
    parts = urlsplit(url)
    return urlunsplit(parts._replace(path=f"/{name}"))


@pytest.mark.asyncio
async def test_migration_upgrade_downgrade_preserves_tenants(env: _Env) -> None:
    base = _pg_url()
    scratch = f"ragforge_m14_migtest_{uuid4().hex[:10]}"
    admin = create_async_engine(_with_database(base, "postgres"), isolation_level="AUTOCOMMIT")
    scratch_url = _with_database(base, scratch)
    try:
        async with admin.connect() as conn:
            await conn.execute(text(f'CREATE DATABASE "{scratch}"'))
        cfg = _alembic(scratch_url)
        await asyncio.to_thread(command.upgrade, cfg, "20261211_0002")
        engine = create_async_engine(scratch_url)

        async def tables() -> set[str]:
            async with engine.connect() as conn:
                rows = await conn.execute(
                    text("SELECT tablename FROM pg_tables WHERE schemaname='public'")
                )
                return {r[0] for r in rows}

        tid = uuid4()
        async with engine.begin() as conn:
            await conn.execute(
                text("INSERT INTO tenants (id, slug, name) VALUES (:i, :s, 'pre-m14')"),
                {"i": tid, "s": f"pre-{tid.hex[:8]}"},
            )
        assert "api_credentials" not in await tables()

        await asyncio.to_thread(command.upgrade, cfg, "head")
        assert {"api_credentials", "api_credential_events"} <= await tables()
        async with engine.begin() as conn:
            kid, token = generate_api_key()
            await conn.execute(
                text(
                    "INSERT INTO api_credentials (id, tenant_id, key_id, secret_hash, name, "
                    "scopes, created_by) VALUES (:i, :t, :k, :h, 'n', ARRAY['query'], 'm')"
                ),
                {"i": uuid4(), "t": tid, "k": kid, "h": hash_api_key(token)},
            )
            # Constraints from the migration are live.
            with pytest.raises(Exception):  # noqa: B017 - any constraint error
                async with conn.begin_nested():
                    await conn.execute(
                        text(
                            "INSERT INTO api_credentials (id, tenant_id, key_id, secret_hash, "
                            "name, scopes, created_by) VALUES (:i, :t, 'NOT-HEX', :h, 'n', "
                            "ARRAY['superuser'], 'm')"
                        ),
                        {"i": uuid4(), "t": tid, "h": "0" * 64},
                    )

        await asyncio.to_thread(command.downgrade, cfg, "20261211_0002")
        assert not {"api_credentials", "api_credential_events"} & await tables()
        async with engine.connect() as conn:
            assert (
                await conn.execute(text("SELECT count(*) FROM tenants WHERE id = :i"), {"i": tid})
            ).scalar() == 1

        await asyncio.to_thread(command.upgrade, cfg, "head")  # re-upgrade is clean
        assert {"api_credentials", "api_credential_events"} <= await tables()
        await engine.dispose()
    finally:
        async with admin.connect() as conn:
            await conn.execute(text(f'DROP DATABASE IF EXISTS "{scratch}" WITH (FORCE)'))
        await admin.dispose()
