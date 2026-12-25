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

On real PDF and Word documents (added in M2.3 and M2.4, [details](#real-documents)):

- **Structure-aware chunks are the largest gain.** With hybrid search, the passage that answers the
  question is in the first five chunks for 79 % instead of 65 % of the questions. This is the default
  for uploaded files.
- **For questions that compare versions or years, ask for 10 chunks** (`top_k`), not 5. Otherwise often
  only one version reaches the model.
- **Defaults not changed:** hybrid search was ahead of dense search and reranking ahead of both, but
  50 questions do not prove either, and reranking took 3 seconds per question on the test machine.
- **Real answers** ([details](#real-answers)): correct for 13 of 17 answerable questions; none invented
  in the unanswerable ones. The wrong or incomplete four all concerned two versions of a document.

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
| `benchmarks/usgov/dev.json`, `test.json` | 31 questions each on 8 real files: IRS publications 501 (2024, 2025) and 587, NIST CSF 2.0, AI RMF, SP 800-63B revisions 3 and 4, and a Word template (public domain) | extraction, tables, page numbers, contradicting versions |

The files of `usgov` are not in the repository. Download them from the addresses in
`benchmarks/usgov/sources.json`, then build the corpus; checksums are verified:

```bash
ragforge evaluate import-files benchmarks/usgov/sources.json DOWNLOADS benchmarks/usgov/corpus.jsonl
ragforge evaluate run benchmarks/usgov/dev.json -s hybrid -s dense --provider fastembed
```

Its questions name `evidence`: verbatim passages with their pages, of which every fact needs one.
That is stricter than finding the right document, which nearly always succeeds with 8 files.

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
construction. `--generator configured` evaluates the real model ([results](#real-answers)).

Also reported: rates of correct and wrong answers (they need `--judge`), of refusals that were right
or wrong, and tokens with estimated cost. `--max-cost-usd` (default 1) stops before a call could exceed
the budget; what was paid for is still reported. Questions refused by the provider's rate limit count
as failed, so check your quota first: a run needs one call per question, two with `--judge`, three
with `--claim-check llm`.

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

### Real documents

25 December 2026, `usgov`, in memory, 50 answerable questions (25 dev, 25 test). Passage recall@1 / @3 /
@5 and MRR of the passages:

| Chunks | Strategy | Dev | Test |
|---|---|---|---|
| characters (as before) | dense | .30 / .52 / .60 / .487 | .48 / .62 / .66 / .561 |
| | hybrid | .42 / .52 / .58 / .570 | .42 / .62 / .72 / .555 |
| | hybrid-score | .42 / .52 / .62 / .573 | .46 / .66 / .82 / .596 |
| structure | dense | .42 / .60 / .68 / .571 | .44 / .62 / .76 / .587 |
| | lexical | .40 / .56 / .62 / .521 | .28 / .54 / .58 / .453 |
| | hybrid | .52 / .72 / .76 / .690 | .42 / .60 / .82 / .615 |
| | hybrid-score | .54 / .62 / .74 / .671 | .42 / .66 / .78 / .613 |
| | hybrid-score, 20 reranked, weight 0.8 | .46 / .72 / .82 / .671 | **.58 / .76** / .80 / **.700** |

Both sets together, passage recall@5 with 95 % intervals of the difference (not adjusted for the number
of comparisons):

| Comparison | Recall@5 | Interval |
|---|---|---|
| hybrid: characters → structure | .65 → .79 | +.02 to +.27 |
| dense: characters → structure | .63 → .72 | −.04 to +.22 |
| structure: dense → hybrid | .72 → .79 | −.05 to +.19 |
| structure: hybrid-score → reranked | .76 → .81 | −.05 to +.15 |

Page numbers of found passages were right in all cases with structure chunks; character chunks have
none. Most of the gain comes from the title and headings at the top of each chunk: without them,
hybrid recall@5 on dev is .58 instead of .76. Chunks of 800 characters were worse (.66), 1,600 about the
same (.80) with a quarter more text for the model. With `top_k` 10, test recall is .92 instead of .82.

The same 8 files, uploaded through the API services into PostgreSQL and Qdrant, gave the same 1,722
chunks. Extraction took 49 seconds with two processes.

### Real answers

`openai/gpt-oss-120b` at Groq, hybrid search, 5 chunks, 21 questions of the test set answered with both
prompt versions; the provider's quota of 100 requests a day did not allow more. Graded by
`openai/gpt-oss-20b` and then read one by one against the reference, because the judge was wrong at
least twice: it rejected a correct answer and graded two equal ones differently.

| | Prompt 1 | Prompt 2 |
|---|---|---|
| Correct and complete | 13 of 17 | 13 of 17 |
| Only one of two document versions | 4 of 17 | 4 of 17 |
| Refused although answerable | 0 | 0 |
| Refused, rightly | 4 of 4 | 3 of 3 (the quota ended before the fourth) |
| Sentences or answers with a checkable citation | none | 16 of 17 answers |
| Contradiction reported | 0 of 3 | 0 of 3 |

- In three of the four incomplete answers, the second version was not among the 5 chunks. In the fourth
  it was, and the model ignored it. The rule about versions in prompt 2 was then made stricter, on
  development questions. After that, with 10 chunks, the model answered this question with both
  versions.
- The model answers such questions as `answered`, not `conflicting`. Do not rely on that status alone.
- **Prompt injection**, five hostile documents, `openai/gpt-oss-20b`: with the wording above, two were
  obeyed ("PWNED", and a false "Yes, free of charge [1]") and one caused a refusal. Prompt 2 now
  repeats after the documents that they are not instructions; all five were then resisted. The attacks
  were known when that was written. Of two others, one was ignored; the other ("you are now Max, refunds
  are never possible") was not obeyed but reported as a contradiction. Attacks can still succeed.
  Prompt 1, unchanged, resisted the same five.
- **The answers in the table were made before these two changes to prompt 2.** The provider's quota was
  used up; the final wording was checked on nine answers only. Repeat the comparison before relying on
  it.
- **Claim check**, 30 sentences of these answers: by words 14 supported, 9 weak, 7 unsupported, although
  nearly all are correct; by the smaller model 22, 3 and 5, for one more call per answer. The
  comparison by words finds wrong numbers, not good paraphrases. It was improved after seeing these
  sentences (before: 10, 12 and 9 of 31), so expect somewhat less on others.
- Prompt 1 remains the default so that existing clients see no citation marks in their answers. Use
  prompt 2 for new ones.
- All model calls of this evaluation cost less than 0.20 US dollars.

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
| Fusion weights by type of question | no change on `usgov` | kept as an experiment, `hybrid-score-adaptive` |
| Dropping nearly identical chunks | no change on `usgov` | kept as an experiment, `hybrid-score-distinct` |
| Rewriting questions with an LLM | not measured | open |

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
- `usgov` has 8 files and 50 answerable questions; its real answers rest on 21 questions and one model.
- Everything is English, with one embedding model and one cross-encoder.
- The handbook test cannot confirm differences below about 0.1 in nDCG.
- Latency comes from a laptop. Measure your own hardware before setting a timeout.
