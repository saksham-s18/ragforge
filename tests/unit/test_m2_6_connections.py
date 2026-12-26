"""Idle Qdrant connections are given up before the server closes them (M2.6)."""

import ast
from pathlib import Path

import ragforge
from ragforge.adapters.vector_stores.qdrant import CONNECTION_LIMITS


def test_idle_connections_are_not_reused_when_qdrant_closes_them() -> None:
    """Qdrant closes them after 5 seconds; the default of httpx is to reuse them until then."""
    assert CONNECTION_LIMITS.keepalive_expiry is not None
    assert CONNECTION_LIMITS.keepalive_expiry <= 3
    clients = []
    for file in Path(ragforge.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text("utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "AsyncQdrantClient":
                names = {k.arg: ast.unparse(k.value) for k in node.keywords}
                clients.append((file.name, node.lineno, names.get("limits")))
    assert len(clients) >= 9
    assert [c for c in clients if c[2] != "CONNECTION_LIMITS"] == []
