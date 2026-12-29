"""Live PostgreSQL tests: what the monitoring reads from the server (M2.7)."""

from __future__ import annotations

import pytest

from ragforge.adapters.postgres import PostgresOperations
from tests.integration import test_m1_9_operations_integration as m19
from tests.integration.test_m1_2_hardening_integration import _Env
from tests.integration.test_m1_9_operations_integration import _scalar

env = m19.env
scratch_url = m19.scratch_url

pytestmark = pytest.mark.integration


async def test_backlog_reports_the_resources_of_the_server(env: _Env) -> None:
    backlog = await PostgresOperations(env.session_factory).pipeline_backlog()
    limit = int(await _scalar(env, "SELECT current_setting('max_connections')"))
    assert backlog.database_max_connections == limit
    assert 1 <= backlog.database_connections <= limit
    size = int(await _scalar(env, "SELECT pg_database_size(current_database())"))
    assert backlog.database_size_bytes == pytest.approx(size, rel=0.1)
