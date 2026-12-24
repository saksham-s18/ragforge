"""PostgreSQL adapter for API credentials and their audit trail."""

from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import insert, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ragforge.adapters.postgres.exceptions import (
    PostgresIntegrityError,
    _extract_sqlstate,
    translate_postgres_error,
)
from ragforge.adapters.postgres.models import ApiCredentialEventORM, ApiCredentialORM, TenantORM
from ragforge.domain.enums import ApiCredentialEventType, ApiCredentialStatus, ApiScope
from ragforge.domain.exceptions import ApiCredentialConflictError
from ragforge.domain.models import ApiCredentialRecord
from ragforge.ports.credentials import BaseApiCredentialRepository


def _record(
    row: ApiCredentialORM, *, with_hash: bool = False, tenant_status: str | None = None
) -> ApiCredentialRecord:
    return ApiCredentialRecord(
        id=row.id,
        tenant_id=row.tenant_id,
        key_id=row.key_id,
        name=row.name,
        scopes=frozenset(ApiScope(s) for s in row.scopes),
        status=ApiCredentialStatus(row.status),
        created_at=row.created_at,
        created_by=row.created_by,
        expires_at=row.expires_at,
        revoked_at=row.revoked_at,
        revoked_reason=row.revoked_reason,
        last_used_at=row.last_used_at,
        rotated_from_id=row.rotated_from_id,
        hash_algorithm=row.hash_algorithm,
        secret_hash=row.secret_hash if with_hash else None,
        tenant_status=tenant_status,
    )


def _is_unique_violation(exc: BaseException) -> bool:
    return _extract_sqlstate(exc) == "23505"


class PostgresApiCredentialRepository(BaseApiCredentialRepository):
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_for_authentication(self, key_id: str) -> ApiCredentialRecord | None:
        try:
            stmt = (
                select(ApiCredentialORM, TenantORM.status)
                .join(TenantORM, TenantORM.id == ApiCredentialORM.tenant_id)
                .where(ApiCredentialORM.key_id == key_id)
                # Always read committed state: a revocation committed by another session
                # must be visible even if this session cached the row earlier.
                .execution_options(populate_existing=True)
            )
            row = (await self._session.execute(stmt)).first()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="credential.authenticate") from exc
        if row is None:
            return None
        return _record(row[0], with_hash=True, tenant_status=row[1])

    async def get(
        self, tenant_id: UUID, key_id: str, *, for_update: bool = False
    ) -> ApiCredentialRecord | None:
        try:
            stmt = select(ApiCredentialORM).where(
                ApiCredentialORM.tenant_id == tenant_id, ApiCredentialORM.key_id == key_id
            )
            if for_update:
                stmt = stmt.with_for_update().execution_options(populate_existing=True)
            row = (await self._session.execute(stmt)).scalar_one_or_none()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="credential.get") from exc
        return _record(row) if row is not None else None

    async def get_by_id(
        self, tenant_id: UUID, credential_id: UUID, *, for_update: bool = False
    ) -> ApiCredentialRecord | None:
        try:
            stmt = select(ApiCredentialORM).where(
                ApiCredentialORM.tenant_id == tenant_id, ApiCredentialORM.id == credential_id
            )
            if for_update:
                stmt = stmt.with_for_update().execution_options(populate_existing=True)
            row = (await self._session.execute(stmt)).scalar_one_or_none()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="credential.get_by_id") from exc
        return _record(row) if row is not None else None

    async def list_for_tenant(
        self, tenant_id: UUID, *, include_revoked: bool = False
    ) -> list[ApiCredentialRecord]:
        try:
            stmt = select(ApiCredentialORM).where(ApiCredentialORM.tenant_id == tenant_id)
            if not include_revoked:
                stmt = stmt.where(ApiCredentialORM.status == ApiCredentialStatus.ACTIVE.value)
            stmt = stmt.order_by(ApiCredentialORM.created_at.asc(), ApiCredentialORM.key_id)
            rows = (await self._session.execute(stmt)).scalars().all()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="credential.list") from exc
        return [_record(r) for r in rows]

    async def insert(
        self,
        *,
        credential_id: UUID,
        tenant_id: UUID,
        key_id: str,
        secret_hash: str,
        hash_algorithm: str,
        name: str,
        scopes: frozenset[ApiScope],
        created_at: datetime,
        created_by: str,
        expires_at: datetime | None,
        rotated_from_id: UUID | None,
    ) -> ApiCredentialRecord:
        row = ApiCredentialORM(
            id=credential_id,
            tenant_id=tenant_id,
            key_id=key_id,
            secret_hash=secret_hash,
            hash_algorithm=hash_algorithm,
            name=name,
            scopes=sorted(s.value for s in scopes),
            status=ApiCredentialStatus.ACTIVE.value,
            created_at=created_at,
            created_by=created_by,
            expires_at=expires_at,
            rotated_from_id=rotated_from_id,
        )
        try:
            self._session.add(row)
            await self._session.flush()
        except Exception as exc:
            translated = translate_postgres_error(exc, operation="credential.insert")
            if isinstance(translated, PostgresIntegrityError) and _is_unique_violation(exc):
                raise ApiCredentialConflictError(
                    "Credential uniqueness conflict (key id or active successor)."
                ) from exc
            raise translated from exc
        return _record(row)

    async def revoke(
        self, credential_id: UUID, *, revoked_at: datetime, reason: str | None
    ) -> bool:
        try:
            result = await self._session.execute(
                update(ApiCredentialORM)
                .where(
                    ApiCredentialORM.id == credential_id,
                    ApiCredentialORM.status == ApiCredentialStatus.ACTIVE.value,
                )
                .values(
                    status=ApiCredentialStatus.REVOKED.value,
                    revoked_at=revoked_at,
                    revoked_reason=reason,
                )
                .returning(ApiCredentialORM.id)
            )
            return result.scalar_one_or_none() is not None
        except Exception as exc:
            raise translate_postgres_error(exc, operation="credential.revoke") from exc

    async def set_expiry(self, credential_id: UUID, expires_at: datetime) -> None:
        try:
            await self._session.execute(
                update(ApiCredentialORM)
                .where(ApiCredentialORM.id == credential_id)
                .values(expires_at=expires_at)
            )
        except Exception as exc:
            raise translate_postgres_error(exc, operation="credential.set_expiry") from exc

    async def get_active_successor(self, credential_id: UUID) -> ApiCredentialRecord | None:
        try:
            row = (
                await self._session.execute(
                    select(ApiCredentialORM).where(
                        ApiCredentialORM.rotated_from_id == credential_id,
                        ApiCredentialORM.status == ApiCredentialStatus.ACTIVE.value,
                    )
                )
            ).scalar_one_or_none()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="credential.successor") from exc
        return _record(row) if row is not None else None

    async def touch_last_used(
        self, credential_id: UUID, *, used_at: datetime, min_interval_seconds: int
    ) -> None:
        threshold = used_at - timedelta(seconds=max(0, min_interval_seconds))
        try:
            await self._session.execute(
                update(ApiCredentialORM)
                .where(
                    ApiCredentialORM.id == credential_id,
                    # Never touches (or resurrects) a revoked credential.
                    ApiCredentialORM.status == ApiCredentialStatus.ACTIVE.value,
                    or_(
                        ApiCredentialORM.last_used_at.is_(None),
                        ApiCredentialORM.last_used_at <= threshold,
                    ),
                )
                .values(last_used_at=used_at)
            )
        except Exception as exc:
            raise translate_postgres_error(exc, operation="credential.touch") from exc

    async def record_event(
        self,
        *,
        event_type: ApiCredentialEventType,
        occurred_at: datetime,
        tenant_id: UUID | None,
        credential_id: UUID | None,
        key_id: str | None,
        actor: str | None,
        details: dict[str, Any] | None = None,
    ) -> None:
        try:
            await self._session.execute(
                insert(ApiCredentialEventORM).values(
                    event_type=event_type.value,
                    occurred_at=occurred_at,
                    tenant_id=tenant_id,
                    credential_id=credential_id,
                    key_id=key_id,
                    actor=actor,
                    details=dict(details or {}),
                )
            )
        except Exception as exc:
            raise translate_postgres_error(exc, operation="credential.audit") from exc

    async def tenant_exists(self, tenant_id: UUID) -> bool:
        try:
            found = (
                await self._session.execute(select(TenantORM.id).where(TenantORM.id == tenant_id))
            ).scalar_one_or_none()
        except Exception as exc:
            raise translate_postgres_error(exc, operation="credential.tenant_exists") from exc
        return found is not None


__all__ = ["PostgresApiCredentialRepository"]
