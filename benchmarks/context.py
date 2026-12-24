"""State shared by a scenario run."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from benchmarks.config import BenchConfig
from benchmarks.dataset import SyntheticCorpus
from benchmarks.infra import BenchInfra
from benchmarks.report import RunReport
from benchmarks.system import BenchSystem


@dataclass
class BenchContext:
    cfg: BenchConfig
    infra: BenchInfra
    report: RunReport
    run_dir: Path
    corpus: SyntheticCorpus

    def system(self) -> BenchSystem:
        return BenchSystem(self.cfg, self.infra, self.run_dir, self.corpus)

    def param(self, name: str, default: object) -> object:
        return self.cfg.params.get(name, default)

    def int_param(self, name: str, default: int) -> int:
        return int(self.cfg.params.get(name, default))

    def float_param(self, name: str, default: float) -> float:
        return float(self.cfg.params.get(name, default))

    def str_param(self, name: str, default: str) -> str:
        return str(self.cfg.params.get(name, default))

    def ints_param(self, name: str, default: list[int]) -> list[int]:
        return [int(v) for v in self.cfg.params.get(name, default)]

    def strs_param(self, name: str, default: list[str]) -> list[str]:
        return [str(v) for v in self.cfg.params.get(name, default)]
