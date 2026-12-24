"""Versioned evaluation sets: a corpus plus judged questions, split into dev and test.

A set is a directory::

    handbook/
        corpus.jsonl   {"path", "title", "content"} per line
        dev.json       questions to tune with
        test.json      held-out questions, only for confirming a decision

Sets that ship with the package live in ``ragforge/evaluation/datasets`` and are addressed
as ``<set>/<split>``; any other set by the path of its split file. ``load`` always validates,
and the fingerprints identify exactly what a report was measured on.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from ragforge.domain.exceptions import DatasetValidationError, DocumentNotFoundError
from ragforge.domain.models import EvaluationCase, EvaluationDataset
from ragforge.evaluation.dataset import load_evaluation_dataset

BUILTIN_ROOT = Path(__file__).parent / "datasets"
SPLITS = ("dev", "test")
DIFFICULTIES = ("easy", "medium", "hard")
MAX_GRADE = 3


class CorpusDocument(BaseModel):
    """One document of an evaluation corpus; ``path`` is what judgments refer to."""

    path: str
    title: str
    content: str


def _digest(value: Any) -> str:
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def corpus_fingerprint(documents: Iterable[CorpusDocument]) -> str:
    """Identity of the corpus content; the order of the documents does not matter."""
    return _digest(sorted([d.path, d.title, d.content] for d in documents))


def dataset_fingerprint(dataset: EvaluationDataset) -> str:
    """Identity of questions and judgments; independent of the order of the cases."""
    cases = sorted((c.model_dump(mode="json") for c in dataset.cases), key=lambda c: str(c["id"]))
    return _digest(
        {"name": dataset.name, "version": dataset.version, "split": dataset.split, "cases": cases}
    )


def normalize_question(text: str) -> str:
    return " ".join("".join(c if c.isalnum() else " " for c in text.casefold()).split())


def _relevant(case: EvaluationCase) -> list[str]:
    return [path for path, grade in case.judgments.items() if grade > 0]


def dataset_problems(
    dataset: EvaluationDataset, documents: Sequence[CorpusDocument] | None = None
) -> list[str]:
    """Everything that would make scores of this dataset wrong or not comparable."""
    problems: list[str] = []
    if not dataset.cases:
        problems.append("the dataset has no cases")
    if dataset.split is not None and dataset.split not in SPLITS:
        problems.append(f"split must be one of {', '.join(SPLITS)}, got {dataset.split!r}")
    problems += [
        f"case id {case_id!r} is used {n} times"
        for case_id, n in Counter(c.id for c in dataset.cases).items()
        if n > 1
    ]
    problems += [
        f"question {question!r} appears {n} times"
        for question, n in Counter(normalize_question(c.question) for c in dataset.cases).items()
        if n > 1
    ]
    contents = {d.path: d.content for d in documents} if documents is not None else None
    for case in dataset.cases:
        where = f"case {case.id!r}"
        if not case.question.strip():
            problems.append(f"{where}: empty question")
        if case.difficulty is not None and case.difficulty not in DIFFICULTIES:
            problems.append(f"{where}: difficulty must be one of {', '.join(DIFFICULTIES)}")
        if any(not 0 <= grade <= MAX_GRADE for grade in case.relevance.values()):
            problems.append(f"{where}: grades must be between 0 and {MAX_GRADE}")
        relevant = _relevant(case)
        if not case.answerable and (relevant or case.expected_chunks):
            problems.append(f"{where}: marked unanswerable but has relevant documents")
        if case.answerable and case.relevance and not relevant:
            problems.append(f"{where}: only irrelevant judgments; mark it unanswerable instead")
        if contents is None:
            continue
        problems += [
            f"{where}: judged document {path!r} is not in the corpus"
            for path in case.judgments
            if path not in contents
        ]
        sources = [contents[path] for path in relevant if path in contents]
        problems += [
            f"{where}: passage not found in a relevant document: {passage[:60]!r}"
            for passage in case.relevant_passages
            if not any(passage in text for text in sources)
        ]
    if documents is not None:
        problems += [
            f"corpus path {path!r} is used {n} times"
            for path, n in Counter(d.path for d in documents).items()
            if n > 1
        ]
        problems += [f"corpus document {d.path!r} is empty" for d in documents if not d.content]
    return problems


def shared_questions(one: EvaluationDataset, other: EvaluationDataset) -> list[str]:
    """Questions that occur in both splits: such a test set is not held out."""
    known = {normalize_question(c.question) for c in one.cases}
    return [c.question for c in other.cases if normalize_question(c.question) in known]


def load_corpus(path: str | Path) -> list[CorpusDocument]:
    """Documents of a JSON Lines corpus file, sorted by path."""
    target = Path(path)
    if not target.is_file():
        raise DocumentNotFoundError(f"Evaluation corpus not found: {target}")
    documents: list[CorpusDocument] = []
    # Not splitlines(): it also breaks at U+2028 and others, which JSON strings may contain.
    for number, line in enumerate(target.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            documents.append(CorpusDocument.model_validate_json(line))
        except ValidationError as exc:
            raise DatasetValidationError(
                f"Invalid corpus document at line {number} of '{target.name}': "
                f"{exc.errors(include_url=False, include_input=False)}"
            ) from exc
    if not documents:
        raise DatasetValidationError(f"Evaluation corpus '{target.name}' has no documents.")
    return sorted(documents, key=lambda d: d.path)


@dataclass(frozen=True)
class EvaluationSet:
    """A validated dataset with the corpus its judgments refer to."""

    dataset: EvaluationDataset
    documents: tuple[CorpusDocument, ...]

    @property
    def identity(self) -> dict[str, Any]:
        """What a report has to state for its numbers to be comparable."""
        return {
            "name": self.dataset.name,
            "version": self.dataset.version,
            "split": self.dataset.split,
            "cases": len(self.dataset.cases),
            "fingerprint": dataset_fingerprint(self.dataset),
            "documents": len(self.documents),
            "corpus_fingerprint": corpus_fingerprint(self.documents),
        }


def builtin_names() -> list[str]:
    return sorted(
        f"{directory.name}/{split}"
        for directory in BUILTIN_ROOT.iterdir()
        for split in SPLITS
        if (directory / f"{split}.json").is_file()
    )


def resolve(reference: str | Path) -> Path:
    """File of a built-in ``<set>/<split>`` or of any dataset given by path."""
    if str(reference) in builtin_names():
        return BUILTIN_ROOT / f"{reference}.json"
    target = Path(reference)
    if not target.is_file():
        raise DocumentNotFoundError(
            f"Evaluation dataset not found: {reference}. "
            f"Built-in datasets: {', '.join(builtin_names())}."
        )
    return target


def load(reference: str | Path) -> EvaluationSet:
    """Load a dataset with its corpus.

    Raises:
        DocumentNotFoundError: the dataset or its corpus does not exist.
        DatasetValidationError: with every problem found, also when the sibling split shares
            questions with this one.
    """
    path = resolve(reference)
    dataset = load_evaluation_dataset(path)
    if dataset.corpus is None:
        raise DatasetValidationError(f"Dataset '{path.name}' does not name its corpus file.")
    documents = load_corpus(path.parent / dataset.corpus)
    problems = dataset_problems(dataset, documents)
    if dataset.split in SPLITS:
        sibling = path.parent / f"{'test' if dataset.split == 'dev' else 'dev'}.json"
        if sibling.is_file() and sibling != path:
            problems += [
                f"question {question!r} is also in {sibling.name}"
                for question in shared_questions(load_evaluation_dataset(sibling), dataset)
            ]
    if problems:
        raise DatasetValidationError(
            f"Dataset '{dataset.name}' ({path.name}) has {len(problems)} problem(s): "
            + "; ".join(problems)
        )
    return EvaluationSet(dataset, tuple(documents))


def import_beir(
    source: str | Path, target: str | Path, *, name: str, dev_split: str = "train"
) -> list[Path]:
    """Convert an unpacked BEIR dataset (corpus, queries, qrels) into an evaluation set.

    BEIR sets are too large, and often not licensed, to ship with RAGForge. ``test`` holds the
    official test queries. ``dev`` is made from ``dev_split`` without the questions that are
    also in ``test`` (published sets do contain some); questions asked twice within a split
    become one case with the judgments of both.
    """
    root, out = Path(source), Path(target)

    def rows(file: str) -> list[dict[str, Any]]:
        path = root / file
        if not path.is_file():
            raise DocumentNotFoundError(f"BEIR file not found: {path}")
        lines = path.read_text(encoding="utf-8").split("\n")
        try:
            return [json.loads(line) for line in lines if line.strip()]
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(f"Invalid JSON in {path.name}: {exc}") from exc

    questions = {str(r["_id"]): str(r["text"]) for r in rows("queries.jsonl")}
    documents = [
        CorpusDocument(path=str(r["_id"]), title=str(r.get("title", "")), content=str(r["text"]))
        for r in rows("corpus.jsonl")
    ]
    out.mkdir(parents=True, exist_ok=True)
    corpus = out / "corpus.jsonl"
    corpus.write_text(
        "".join(d.model_dump_json() + "\n" for d in documents), encoding="utf-8", newline="\n"
    )
    written = [corpus]
    held_out: set[str] = set()
    for split, qrels in (("test", "test"), ("dev", dev_split)):
        path = root / "qrels" / f"{qrels}.tsv"
        if not path.is_file():
            raise DocumentNotFoundError(f"BEIR qrels not found: {path}")
        judged: dict[str, dict[str, int]] = {}
        first: dict[str, str] = {}  # normalized question -> query id
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            if line.strip():
                query, document, grade = line.split("\t")
                question = normalize_question(questions[query])
                if question not in held_out:
                    judged.setdefault(first.setdefault(question, query), {})[document] = int(grade)
        if split == "test":
            held_out = set(first)
        dataset = EvaluationDataset(
            name=name,
            version="1",
            split=split,
            corpus=corpus.name,
            cases=[
                EvaluationCase(id=query, question=questions[query], relevance=grades)
                for query, grades in judged.items()
                if any(grade > 0 for grade in grades.values())
            ],
        )
        file = out / f"{split}.json"
        file.write_text(
            dataset.model_dump_json(indent=1, exclude_defaults=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        written.append(file)
    return written
