"""``ragforge evaluate``: datasets, validate, strategies, run, compare, show, answers."""

import json
from pathlib import Path
from typing import Any

import pytest

from ragforge.cli import main
from ragforge.core.config import Settings


@pytest.fixture(autouse=True)
def _settings(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None, embedding_provider="deterministic")
    monkeypatch.setattr("ragforge.cli_evaluate.get_settings", lambda: settings)
    monkeypatch.setattr("ragforge.cli_evaluate.setup_logging", lambda _: None)


def _run(*arguments: str) -> int:
    return main(["evaluate", *arguments])


def test_datasets_and_validate(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert _run("datasets", "--json") == 0
    rows = json.loads(capsys.readouterr().out)
    assert [(r["reference"], r["cases"]) for r in rows] == [
        ("handbook/dev", 48),
        ("handbook/test", 48),
    ]
    assert _run("datasets") == 0
    assert "semantic: 8" in capsys.readouterr().out
    assert _run("validate") == 0
    assert capsys.readouterr().out.count("valid ") == 2
    broken = tmp_path / "broken.json"
    broken.write_text('{"cases": []}', encoding="utf-8")
    assert _run("validate", str(broken), "handbook/dev") == 1
    output = capsys.readouterr().out
    assert "INVALID" in output and "valid    handbook/dev" in output


def test_strategies(capsys: pytest.CaptureFixture[str]) -> None:
    assert _run("strategies") == 0
    assert "configured" in capsys.readouterr().out
    assert _run("strategies", "--json") == 0
    assert {"dense", "lexical", "hybrid"} <= {
        s["name"] for s in json.loads(capsys.readouterr().out)
    }


def test_run_show_compare(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report, readable = tmp_path / "r.json", tmp_path / "r.md"
    arguments = ["run", "handbook/dev", "-s", "lexical", "-s", "dense", "-k", "3,5"]
    assert _run(*arguments, "-o", str(report), "--markdown", str(readable), "--json") == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads(report.read_text(encoding="utf-8"))
    assert printed["k_values"] == [3, 5]
    assert "# Retrieval evaluation: handbook/dev" in readable.read_text(encoding="utf-8")

    assert _run("show", str(report), "-s", "dense", "--worst", "2") == 0
    assert "2 question(s)" in capsys.readouterr().out
    assert _run("show", str(report), "--case", "dev-long-1", "--json") == 0
    [case] = json.loads(capsys.readouterr().out)
    assert case["retrieved"][0]["document"] == "errors/hld-5090.md"
    assert _run("show", str(report), "--case", "nope") == 1
    assert _run("show", str(report), "--problems") == 0
    assert "0 question(s)" in capsys.readouterr().out

    compare = ["compare", str(report), str(report)]
    assert _run(*compare, "-s", "lexical", "--fail-if-worse") == 0
    capsys.readouterr()
    # Going from lexical to the hashing test double is a clear loss.
    assert _run(*compare, "-s", "dense", "--baseline", "lexical", "--fail-if-worse") == 2
    captured = capsys.readouterr()
    assert "worse" in captured.out and "Significantly worse" in captured.err


def test_gate(capsys: pytest.CaptureFixture[str]) -> None:
    arguments = ["run", "handbook/dev", "-s", "lexical", "--min"]
    assert _run(*arguments, "mrr=0.5") == 0
    assert _run(*arguments, "mrr=0.999") == 2
    assert "[FAILED] lexical: mrr" in capsys.readouterr().err
    assert _run(*arguments, "speed=1") == 1
    assert "Unknown metric 'speed'" in capsys.readouterr().err


def test_held_out_questions_are_announced(capsys: pytest.CaptureFixture[str]) -> None:
    assert _run("run", "handbook/test", "-s", "lexical") == 0
    assert "held-out" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["run", "nowhere"], "not found"),
        (["run", "handbook/dev", "-s", "magic"], "Unknown strategy"),
        (["run", "handbook/dev", "--tenant-slug", "t"], "--backend collection"),
        (["run", "handbook/dev", "--backend", "collection"], "--tenant-id"),
        (
            ["run", "handbook/dev", "--backend", "collection", "--tenant-slug", "t"]
            + ["--collection", "c"],
            "RAGFORGE_DATABASE_URL",
        ),
        (["compare", "a.json", "b.json", "-s", "dense"], "Report not found"),
        (["answers", "handbook/dev", "--judge-model", "m"], "--judge"),
    ],
)
def test_mistakes_get_a_message(
    arguments: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(*arguments) == 1
    captured = capsys.readouterr()
    assert message in captured.err and captured.out == ""


@pytest.mark.parametrize("arguments", [["-k", "0"], ["-k", "a"], ["--min", "x"], ["--top-k", "0"]])
def test_malformed_options(arguments: list[str]) -> None:
    with pytest.raises(SystemExit):
        _run("run", "handbook/dev", *arguments)


def test_answers_offline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "answers.json"
    assert _run("answers", "handbook/dev", "-s", "lexical", "-o", str(output)) == 0
    assert "faithfulness" in capsys.readouterr().out
    report: dict[str, Any] = json.loads(output.read_text(encoding="utf-8"))
    assert report["judge"] is None and report["failed"] == 0
    assert report["generator"]["provider"] == "extractive"
    assert report["strategy"]["name"] == "lexical"


def test_no_llm_is_contacted_unless_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: Any) -> None:
        raise AssertionError("LLM provider was built")

    monkeypatch.setattr("ragforge.api.dependencies.get_primary_llm_provider", refuse)
    assert _run("answers", "handbook/dev", "-s", "lexical") == 0
    with pytest.raises(AssertionError):
        _run("answers", "handbook/dev", "-s", "lexical", "--judge")
