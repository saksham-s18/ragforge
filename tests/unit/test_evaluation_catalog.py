"""Versioned datasets: validation, fingerprints, splits and import."""

import json
from pathlib import Path
from typing import Any

import pytest

from ragforge.domain.exceptions import DatasetValidationError, DocumentNotFoundError
from ragforge.domain.models import EvaluationCase, EvaluationDataset
from ragforge.evaluation import catalog
from ragforge.evaluation.catalog import CorpusDocument

DOCUMENTS = [
    CorpusDocument(path="a.md", title="A", content="Alpha is first."),
    CorpusDocument(path="b.md", title="B", content="Beta is second."),
]


def _case(**changes: Any) -> dict[str, Any]:
    return {"id": "1", "question": "What is first?", "relevance": {"a.md": 2}} | changes


def _write(directory: Path, split: str, cases: list[dict[str, Any]]) -> Path:
    (directory / "corpus.jsonl").write_text(
        "".join(d.model_dump_json() + "\n" for d in DOCUMENTS), encoding="utf-8"
    )
    path = directory / f"{split}.json"
    payload = {
        "name": "t", "version": "1", "split": split, "corpus": "corpus.jsonl", "cases": cases
    }  # fmt: skip
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_builtin_datasets_are_valid_and_balanced() -> None:
    assert catalog.builtin_names() == ["handbook/dev", "handbook/test"]
    dev, test = (catalog.load(name) for name in catalog.builtin_names())
    assert dev.identity["corpus_fingerprint"] == test.identity["corpus_fingerprint"]
    assert not catalog.shared_questions(dev.dataset, test.dataset)
    for loaded in (dev, test):
        categories = [c.category for c in loaded.dataset.cases]
        assert {categories.count(name) for name in set(categories)} == {8}
        assert all(c.expected_answer for c in loaded.dataset.cases if c.answerable)


def test_builtin_datasets_changed_only_with_a_new_version() -> None:
    """Published numbers refer to these fingerprints: change the version with the content."""
    known = {
        ("handbook", "1.0", "dev"): "0b68dc82c0e243c3",
        ("handbook", "1.0", "test"): "19c507971ac68aed",
    }
    for name in catalog.builtin_names():
        identity = catalog.load(name).identity
        key = (identity["name"], identity["version"], identity["split"])
        assert identity["fingerprint"][:16] == known[key]
        assert identity["corpus_fingerprint"][:16] == "f2f035e38fd02dac"


def test_fingerprint_ignores_order_but_not_content() -> None:
    cases = [EvaluationCase(id=str(i), question=f"q{i}", relevance={"a.md": 1}) for i in range(3)]
    one = EvaluationDataset(name="t", cases=cases)
    reordered = EvaluationDataset(name="t", cases=cases[::-1])
    regraded = EvaluationDataset(
        name="t", cases=[cases[0].model_copy(update={"relevance": {"a.md": 2}}), *cases[1:]]
    )
    assert catalog.dataset_fingerprint(one) == catalog.dataset_fingerprint(reordered)
    assert catalog.dataset_fingerprint(one) != catalog.dataset_fingerprint(regraded)
    assert catalog.corpus_fingerprint(DOCUMENTS) == catalog.corpus_fingerprint(DOCUMENTS[::-1])


@pytest.mark.parametrize(
    ("cases", "problem"),
    [
        ([_case(), _case(question="Other?")], "used 2 times"),
        ([_case(), _case(id="2", question="what is FIRST")], "appears 2 times"),
        ([_case(relevance={"missing.md": 1})], "not in the corpus"),
        ([_case(relevance={"a.md": 4})], "grades must be between"),
        ([_case(relevance={"a.md": 0})], "only irrelevant judgments"),
        ([_case(answerable=False)], "marked unanswerable but"),
        ([_case(difficulty="extreme")], "difficulty must be"),
        ([_case(relevant_passages=["Beta is second."])], "passage not found"),
    ],
)
def test_invalid_datasets_are_refused(
    tmp_path: Path, cases: list[dict[str, Any]], problem: str
) -> None:
    with pytest.raises(DatasetValidationError, match=problem):
        catalog.load(_write(tmp_path, "dev", cases))


def test_question_in_both_splits_is_refused(tmp_path: Path) -> None:
    dev = _write(tmp_path, "dev", [_case()])
    test = _write(tmp_path, "test", [_case(id="9", question="What is first")])
    for path in (dev, test):
        with pytest.raises(DatasetValidationError, match="is also in"):
            catalog.load(path)


def test_malformed_files(tmp_path: Path) -> None:
    path = _write(tmp_path, "dev", [_case()])
    (tmp_path / "corpus.jsonl").write_text('{"path": "a.md"}\n', encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="line 1"):
        catalog.load(path)
    (tmp_path / "corpus.jsonl").write_text("\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="no documents"):
        catalog.load(path)
    (tmp_path / "corpus.jsonl").unlink()
    with pytest.raises(DocumentNotFoundError):
        catalog.load(path)
    path.write_text("", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="empty"):
        catalog.load(path)
    with pytest.raises(DocumentNotFoundError, match="handbook/dev"):
        catalog.load("no/such")


def test_corpus_lines_may_contain_unicode_line_separators(tmp_path: Path) -> None:
    file = tmp_path / "corpus.jsonl"
    text = "one\u2028two\u0085three"
    line = json.dumps({"path": "a", "title": "t", "content": text}, ensure_ascii=False)
    file.write_text(line + "\n", encoding="utf-8")
    assert catalog.load_corpus(file)[0].content == text


def test_plain_expected_sources_count_as_judgments() -> None:
    source = {"question": "q", "expected_source": "a.md"}
    case = EvaluationCase.model_validate(source)
    assert case.judgments == {"a.md": 1}
    assert source == {"question": "q", "expected_source": "a.md"}  # input is not modified


def test_beir_import_removes_leaked_and_repeated_questions(tmp_path: Path) -> None:
    source = tmp_path / "beir"
    (source / "qrels").mkdir(parents=True)

    def lines(name: str, rows: list[dict[str, str]]) -> None:
        text = "\n".join(json.dumps(row) for row in rows)
        (source / name).write_text(text, encoding="utf-8")

    lines("corpus.jsonl", [{"_id": f"d{i}", "title": "T", "text": f"text {i}"} for i in (1, 2, 3)])
    lines(
        "queries.jsonl",
        [
            {"_id": "q1", "text": "Held out?"},
            {"_id": "q2", "text": "held out"},
            {"_id": "q3", "text": "Twice."},
            {"_id": "q4", "text": "twice"},
        ],
    )
    head = "query-id\tcorpus-id\tscore\n"
    (source / "qrels/test.tsv").write_text(head + "q1\td1\t1\n", encoding="utf-8")
    (source / "qrels/train.tsv").write_text(
        head + "q2\td1\t1\nq3\td2\t1\nq4\td3\t1\n", encoding="utf-8"
    )
    catalog.import_beir(source, tmp_path / "set", name="mini")
    dev = catalog.load(tmp_path / "set/dev.json").dataset
    assert [(c.id, c.judgments) for c in dev.cases] == [("q3", {"d2": 1, "d3": 1})]
    assert [c.id for c in catalog.load(tmp_path / "set/test.json").dataset.cases] == ["q1"]
    (source / "qrels/test.tsv").unlink()
    with pytest.raises(DocumentNotFoundError):
        catalog.import_beir(source, tmp_path / "other", name="mini")
