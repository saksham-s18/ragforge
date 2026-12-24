"""Scenario registry."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from benchmarks.context import BenchContext


@dataclass(frozen=True)
class Scenario:
    name: str
    run: Callable[[BenchContext], Awaitable[None]]
    needs_kafka: bool = True
    description: str = ""


def _registry() -> dict[str, Scenario]:
    from benchmarks.scenarios import (
        components,
        ingestion,
        lexical,
        migration,
        multitenant,
        provisioning,
        quality,
        reliability,
        retrieval,
        scale,
        workers,
    )

    items = [
        Scenario("ingestion", ingestion.run, True, ingestion.__doc__ or ""),
        Scenario("retrieval", retrieval.run, True, retrieval.__doc__ or ""),
        Scenario("components", components.run, True, components.__doc__ or ""),
        Scenario("workers", workers.run, True, workers.__doc__ or ""),
        Scenario("multitenant", multitenant.run, True, multitenant.__doc__ or ""),
        Scenario("migration", migration.run, True, migration.__doc__ or ""),
        Scenario("reliability", reliability.run, True, reliability.__doc__ or ""),
        Scenario("provisioning", provisioning.run, True, provisioning.__doc__ or ""),
        Scenario("quality", quality.run, False, quality.__doc__ or ""),
        Scenario("scale", scale.run, False, scale.__doc__ or ""),
        Scenario("lexical", lexical.run, True, lexical.__doc__ or ""),
    ]
    return {s.name: s for s in items}


class _LazyRegistry(dict[str, Scenario]):
    def _load(self) -> None:
        if not super().__len__():
            self.update(_registry())

    def __getitem__(self, key: str) -> Scenario:
        self._load()
        return super().__getitem__(key)

    def __iter__(self):  # type: ignore[no-untyped-def]
        self._load()
        return super().__iter__()

    def __len__(self) -> int:
        self._load()
        return super().__len__()


SCENARIOS: dict[str, Scenario] = _LazyRegistry()
