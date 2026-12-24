"""The live tests go where the environment says, not to whatever runs on the default port."""

import pytest
from qdrant_client import AsyncQdrantClient

from tests.integration import (
    test_m1_2_distributed_pipeline_integration,
    test_m1_2_hardening_integration,
)
from tests.integration.test_indexing_pipeline_integration import qdrant_client as indexing_client
from tests.integration.test_qdrant_integration import qdrant_client as store_client

__all__ = ["indexing_client", "store_client"]

CUSTOM = "http://127.0.0.1:55991"


@pytest.fixture(autouse=True)
def _custom_address(monkeypatch: pytest.MonkeyPatch) -> None:
    """Autouse: set before the client fixtures read it."""
    monkeypatch.setenv("RAGFORGE_TEST_QDRANT_URL", CUSTOM)


async def test_client_fixtures_use_the_configured_address(
    indexing_client: AsyncQdrantClient, store_client: AsyncQdrantClient
) -> None:
    for client in (indexing_client, store_client):
        assert client._client.rest_uri == CUSTOM  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "module", [test_m1_2_hardening_integration, test_m1_2_distributed_pipeline_integration]
)
def test_order_of_the_settings(module: object, monkeypatch: pytest.MonkeyPatch) -> None:
    address = module._qdrant_url  # type: ignore[attr-defined]
    monkeypatch.setenv("RAGFORGE_QDRANT_URL", "http://127.0.0.1:55992")
    assert address() == CUSTOM  # the test setting wins over the application's
    monkeypatch.delenv("RAGFORGE_TEST_QDRANT_URL")
    assert address() == "http://127.0.0.1:55992"
    monkeypatch.delenv("RAGFORGE_QDRANT_URL")
    assert address() == "http://localhost:6333"  # docker compose, also in CI
