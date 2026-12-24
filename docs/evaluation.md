# Retrieval and answer evaluation

How to measure whether RAGForge finds the right documents and answers from them, what was
measured, and which retrieval settings follow from it.

## Results in short

Compared with hybrid search as it was (20 candidates per channel, reciprocal rank fusion), on
questions that were never used for tuning:

| Change | SciFact test, 300 questions | Handbook test, 40 questions | Cost |
|---|---|---|---|
| Score fusion, 50 candidates | nDCG@5 0.682 → 0.700 (p = 0.049) | 0.839 → 0.829 (no evidence of a difference) | about the same latency |
| The same plus a cross-encoder on the best 10 | nDCG@5 0.682 → **0.712** (p = 0.005) | 0.839 → **0.901** (p = 0.35; too few questions to be sure) | median 665 ms instead of 150 ms per search, 250 MiB per process |

- **Reranking with a cross-encoder is the improvement worth having.** It was ahead on all five
  question sets. The SciFact test alone is strong enough to prove it. It stays off by default
  because it needs a model download and about half a second of CPU per question.
- **Score fusion helps a little on average, not everywhere**, so the default remains `rrf`.
- **The `deterministic` reranker (word overlap) makes results worse.** On the handbook test
  nDCG@5 fell from 0.839 to 0.650. `ragforge config check` now warns about it.

p-values are adjusted for the number of strategies compared (see [Comparisons](#comparisons)).

### Recommended settings

For hybrid search with the best measured ranking:

```bash
RAGFORGE_HYBRID_ENABLED=true
RAGFORGE_DEFAULT_SEARCH_STRATEGY=hybrid
RAGFORGE_FUSION_STRATEGY=relative_score
RAGFORGE_HYBRID_CANDIDATE_K=50
RAGFORGE_RERANKING_ENABLED=true
RAGFORGE_RERANKER_PROVIDER=cross_encoder
RAGFORGE_RERANK_CANDIDATE_K=10
```

Build the production image with `--build-arg RERANKER_MODEL=Xenova/ms-marco-MiniLM-L-6-v2`; its
processes do not download models. Before relying on these settings, repeat the comparison with
[your own questions](#your-own-questions).

## Running an evaluation

```bash
ragforge evaluate datasets                       # built-in question sets
ragforge evaluate validate                       # check them, or files of your own
ragforge evaluate strategies                     # what can be compared

# Offline, in memory. The first strategy is the baseline of the comparison.
ragforge evaluate run handbook/dev -s hybrid -s hybrid-score -s dense \
  --provider fastembed -k 1,3,5 -o report.json --markdown report.md

ragforge evaluate show report.json -s hybrid --worst 5       # single questions
ragforge evaluate compare before.json after.json -s hybrid --fail-if-worse
ragforge evaluate answers handbook/dev -s hybrid             # grounding and citations
```

`--backend memory` (the default) indexes the corpus in the process: exact vector search and
BM25. `--backend collection --tenant-slug SLUG --collection NAME` searches an existing
collection with the production adapters, PostgreSQL authorization and serving-epoch check
included. The second one measures what users get. It only reads, and it refuses to start when
judged documents are missing from the collection.

The strategy `configured` is what the `RAGFORGE_*` settings of the environment select.

`run` exits with 2 when a question failed or a `--min METRIC=VALUE` was missed, and `compare
--fail-if-worse` when a metric is significantly worse, so both can stop a pipeline.

## Architecture

```
dataset + corpus (evaluation/catalog.py)
        |
run_experiment (evaluation/experiment.py) -- metrics, intervals, tests (evaluation/metrics.py)
        |
backend (evaluation/backends.py): in memory, or a tenant collection
        |
ContextSelector (services/context.py) -> RetrievalService -> optional reranker
        |
report as JSON or Markdown (evaluation/reports.py)
```

`ContextSelector` decides how many candidates are retrieved, calls the reranker and handles its
failure. Answer generation uses the same class, so the evaluation has no retrieval code of
its own that could differ from production.

`ragforge evaluate retrieval`, the older command, still works as before.

## Datasets

| Name | Content | Use |
|---|---|---|
| `handbook/dev` | 48 questions on 60 documents of a fictional company | tuning, CI |
| `handbook/test` | 48 other questions on the same documents | confirming a decision, once |

Each has 8 questions per category: exact keyword, semantic (no word in common with the
answer), rare terminology, long, ambiguous (several relevant documents) and no answer. They
were written by hand for this project, together with the corpus. That makes them small, and
kinder than real questions.

A dataset is one JSON file next to a `corpus.jsonl` with `path`, `title` and `content` per line:

```json
{
  "name": "handbook", "version": "1.0", "split": "dev", "corpus": "corpus.jsonl",
  "cases": [{
    "id": "dev-exact-keyword-1",
    "question": "HLD-4012",
    "category": "exact_keyword",
    "difficulty": "easy",
    "relevance": {"errors/hld-4012.md": 2},
    "relevant_passages": ["the access token was issued for a different audience"],
    "expected_answer": "The access token was issued for a different audience than the API that received it."
  }]
}
```

- `relevance` maps document paths to grades: 2 answers the question, 1 helps, 0 does not.
- `"answerable": false` marks a question that the corpus does not answer. Without either, a
  question counts as not judged and is reported separately.
- Validation finds repeated ids and questions, judged documents or passages that do not exist,
  contradictory judgments, and questions shared by the development and the test split.
- Reports contain fingerprints of questions and corpus. `compare` refuses reports with
  different questions.

### Your own questions

Write such a file with the `path`s of your ingested documents, then run it against the
collection with `--backend collection`. Fifty questions show large differences; differences of
0.02 in nDCG need several hundred.

`ragforge evaluate import-beir SOURCE TARGET --name NAME` converts a downloaded data set in BEIR
format. SciFact is not part of this repository because its license excludes commercial use.

## Metrics

Ranks count returned *chunks* and judgments apply to *documents*. A second chunk of the same
document takes a place but earns nothing.

| Metric | Meaning |
|---|---|
| `recall@k` | share of the relevant documents found |
| `precision@k` | share of the k places filled with a new relevant document |
| `hit_rate@k` | 1 if anything relevant was found |
| `mrr` | 1 / rank of the first relevant document |
| `mrr_best` | the same for documents of the highest grade only |
| `map` | mean precision at the rank of every relevant document |
| `ndcg@k` | rewards high grades at high ranks; 1 is the best possible order |

Also reported: empty and duplicate results, failed and degraded questions, latency p50, p95 and
p99, questions per second, and model calls per question. A failed question scores 0. Questions
without an answer or without judgments never enter the averages.

### Comparisons

Strategies answer the same questions, so the *differences per question* are tested: a 95 %
bootstrap interval and a paired randomization test. With several strategies, p-values are
adjusted by Holm's method for each metric. The verdict is "better" or "worse" only below 0.05.
"No evidence of a difference" does not mean "equal", least of all with 40 questions.

### Answers

`evaluate answers` runs the production answer generation and scores every answer.

| Metric | Meaning |
|---|---|
| `faithfulness` | share of sentences whose words, numbers and negation match a context passage |
| `citation_correctness` | share of citations that support the citing sentence |
| `citation_coverage` | share of sentences with a supporting citation |
| `reference_recall`, `reference_f1` | word overlap with the reference answer |
| `context_relevance`, `passage_recall` | whether the context was the right one |
| `refusal_correct` | answered what can be answered, refused what cannot |

These compare words. They find invented numbers, names and reversed statements, but count a
correct paraphrase as unsupported. `--judge` adds grades by the configured LLM for faithfulness,
answer relevance and context relevance. They are reported separately, with model and prompt
version. The judge costs one paid call per answer and is never used in CI.

The default generator, `extractive`, is not a language model: it copies one sentence from the
context. It checks prompt, attribution and metrics without cost, and its faithfulness is 1.0 by
construction. `--generator configured` evaluates the real model. That has not been done here,
because no provider key was available.

## Measurements

Measured on 24 December 2026 through PostgreSQL and Qdrant with `BAAI/bge-small-en-v1.5` on an
i7-13700HX laptop, 4 inference threads, no GPU.

### Held-out questions

The settings were fixed on development questions first; each test set was then run once.
Recall@5 / MRR / nDCG@5 / Precision@5:

| Strategy | SciFact test (300 questions, 5,183 documents) | Handbook test (40 judged questions) |
|---|---|---|
| dense | .753 / .646 / .669 / .167 | .865 / .823 / .801 / .230 |
| lexical | .698 / .595 / .614 / .149 | .769 / .761 / .738 / .215 |
| hybrid (baseline) | .768 / .665 / .682 / .166 | .883 / .850 / .839 / .245 |
| hybrid-score | .774 / .686 / .700 / .168 | .860 / .860 / .829 / .240 |
| hybrid-score-rerank | **.783 / .699 / .712 / .171** | **.925 / .921 / .901 / .260** |
| hybrid-rerank-deterministic | not measured | .688 / .648 / .650 / .205 |

Difference in nDCG@5 to the baseline, with its 95 % interval: SciFact +0.030 (+0.012 to +0.049)
with reranking and +0.018 (+0.003 to +0.032) with score fusion alone; handbook +0.062 (−0.002 to
+0.138) and −0.010 (−0.083 to +0.058).

By category (handbook test, nDCG@5, 8 questions each, so read them as a tendency):

| Strategy | Exact keyword | Rare term | Long | Ambiguous | Semantic |
|---|---|---|---|---|---|
| dense | 1.00 | 0.99 | 0.84 | 0.62 | 0.56 |
| lexical | 1.00 | 0.98 | 0.73 | 0.71 | 0.28 |
| hybrid | 1.00 | 0.99 | 0.85 | 0.77 | 0.57 |
| hybrid-score | 1.00 | 0.99 | 0.88 | 0.82 | 0.45 |
| hybrid-score-rerank | 1.00 | 1.00 | 0.91 | 0.88 | 0.72 |

Keywords and rare terms are solved by every strategy. Reranking gains most where question and
answer share no words. For questions *without* an answer, retrieval still returns something
nearly always: refusing is left to the language model.

### Development questions

nDCG@5; "topics" are the 40 queries of the older `quality` benchmark:

| Strategy | SciFact dev (300 of 805) | Handbook dev (40) | Topics (40) |
|---|---|---|---|
| dense | .713 | .836 | .632 |
| lexical, `weighted` | .661 | .703 | .764 |
| lexical, `ts_rank_cd` | .360 | .717 | .785 |
| hybrid | .718 | .795 | .760 |
| hybrid-score | .731 | .811 | .795 |
| hybrid-score-rerank | .749 | .887 | .821 |

This settles the open question about lexical ranking from M2.0. `weighted` had better recall
but a lower MRR than `ts_rank_cd` on the topics. On both small collections the two are close.
On the larger SciFact collection `weighted` is far ahead (MRR .661 against .353), so it remains
the default.

### Latency and memory

One question at a time, SciFact, idle machine, 40 development questions:

| Strategy | p50 | p95 | Questions per second |
|---|---|---|---|
| dense | 60 ms | 79 ms | 16.0 |
| lexical | 137 ms | 287 ms | 6.6 |
| hybrid | 150 ms | 307 ms | 5.7 |
| hybrid-score | 212 ms | 361 ms | 4.7 |
| hybrid-score-rerank | 665 ms | 849 ms | 1.5 |

Short chunks are cheaper: in the handbook, reranking adds about 260 ms instead of 450 ms.

With 8 questions at once, `hybrid-score-rerank` reached 2.1 questions per second with a p95 of
4.5 s, `hybrid-score` 10.5 per second with 0.9 s. One process therefore reranks about **2
questions per second** on 4 cores. No strategy makes an additional LLM call.

## Reranking in production

- The API loads the model at startup and does not start without it.
- The model runs locally on the CPU, one inference at a time per process. More than 4 threads did
  not make it faster.
- `rerank_score` is the mean of the model's score and the retrieval score, each scaled to 0..1
  over the candidates. `RAGFORGE_RERANKER_WEIGHT` sets the model's share. On SciFact, the model
  alone gave no improvement; the mean did.
- If it fails or takes longer than `RAGFORGE_RERANK_TIMEOUT_SECONDS` (5), the answer uses the
  retrieval order. The HTTP response does not say so, except that its sources have no
  `rerank_score`. The log has a warning, and `ragforge_rerank_failures_total` counts it. A
  rising counter means too much load: add processes or lower `RAGFORGE_RERANK_CANDIDATE_K`.
- All tenants share the model. A request can ask for fewer reranked candidates than configured,
  not for more, and an inference stops when its caller has given up.
- A reranker cannot add anything: chunks that were not retrieved for this tenant, repeated chunks
  and changed content are discarded.

## Tried and not adopted

| Idea | Development result | Decision |
|---|---|---|
| Searching each sentence of a long question | long questions .860 instead of .869 nDCG@5, 1.6 query embeddings per question | kept as an experiment, `hybrid-score-multi-query` |
| Removing phrases such as "please tell me" | .860 instead of .869 | rejected |
| Less weight for lexical search in rank fusion | better on SciFact and handbook, −0.07 to −0.09 on topics | rejected: depends on the collection |
| Reranking 20 candidates instead of 10 | no better, twice the time | 10 recommended |
| Reranking on top of `rrf` with 20 candidates | topics .828, handbook .854, 40 SciFact questions .711 (against .821, .887, .743) | works too; score fusion was ahead on two of three |
| Score threshold to detect questions without an answer | the scores overlap (AUC 0.76 dense, 0.81 cross-encoder) | rejected: would refuse good questions |
| Rewriting questions with an LLM | not measured, no provider key | open |

## Quality gate in CI

[test_retrieval_quality_gate.py](../tests/unit/test_retrieval_quality_gate.py) runs `handbook/dev`
offline with hashing embeddings and fails when recall, MRR or nDCG drop more than 0.02 below the
values measured when it was written. A second test breaks the fusion on purpose and expects the
gate to notice. CI also runs the command line on the same questions and writes the report into
the job summary. No model, network or key is needed.

The gate finds defects in chunking, fusion and ranking. It cannot judge real embeddings or the
cross-encoder. After changing a model or a ranking setting, run the comparison yourself.

## Limitations

- Handbook and topics are synthetic. SciFact is real but consists of scientific claims, and its
  judgments are incomplete: unjudged documents count as not relevant.
- Everything is English, with one embedding model and one cross-encoder.
- The handbook test cannot confirm differences below about 0.1 in nDCG.
- Latency comes from a laptop. Measure your own hardware before setting a timeout.
