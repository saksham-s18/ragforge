# Capacity

Audience: whoever sizes a RAGForge installation or decides whether it can take more load.

All numbers were measured on 23 December 2026 on one Windows 11 laptop (24 logical CPUs,
15.7 GiB RAM of which about 1 GiB was free) with PostgreSQL, Qdrant and Kafka in a 7.6 GiB
Docker VM shared with other projects. They show **where the limits are and how they grow**.
Absolute values on a server will differ: repeat the runs at the end there before promising
anything. The LLM is not included in any latency.

## What limits what

| Resource | Limit | What to do |
|---|---|---|
| Indexing | **embedding: 97 % of the time per document.** About 3 chunks of maximum length per second for a worker with 2 CPU cores, about 7 for chunks of 300 tokens | more workers with their own cores, up to the number of Kafka partitions (6) |
| Search | tenant size, slowly; CPU cores of PostgreSQL | see below |
| PostgreSQL connections | 20 per process at most (`POOL_SIZE` 10 + `MAX_OVERFLOW` 10) | API processes + publishers + workers, times 20, plus 10 for operators, must stay below `max_connections` |
| Memory of an API process or worker | about 330 MiB, nearly all of it the embedding model | limits of 1 GiB in the compose file leave room for large documents |

## Several API containers

`RAGFORGE_API_REPLICAS=2` with `RAGFORGE_API_PORT=8000-8001` starts two; the reverse proxy
distributes requests over the ports. What holds for all of them together, and what does not:

| Limit | Scope | How |
|---|---|---|
| Requests per minute, queries at once, failed logins | **all containers** | each enforces its share: 300 per minute become 150 in each of two |
| Documents, collections, waiting events of a tenant | **all containers** | counted in PostgreSQL; soft by `RAGFORGE_TENANT_USAGE_CACHE_SECONDS` (5 s) in each |
| Files extracted at once, waiting, and per tenant | each container | they protect its memory, so more containers may do more |
| Large request bodies, connections (`--limit-concurrency` 256) | each container | the same |
| Database connections | **the sum** | 20 for each more container; an alert fires at 80 % |
| Calls to the LLM provider | none | RAGForge has no limit for all tenants together; the provider's limit then leads to the fallback |
| LLM cost per day | **all containers** | counted in PostgreSQL; can be passed by what the other containers spend in 30 seconds ([cost](#cost)) |

Measured in the rehearsal with a limit of 600 per minute: two containers admitted 636 of 1,200
requests in 5 seconds, where 649 were allowed including what is refilled in that time. Without
shares it would have been all 1,200.

The price of shares: a tenant whose requests are distributed unevenly is refused too early. With 16
queries at once and two containers, the ninth on one of them gets 429 even if the other is idle.
Distribute by least connections, without sticky sessions. A counter in a shared store would be exact,
but every request would wait for it, and its outage would stop the API or lift the limits. That is
worth it with more containers than about four, or when limits are sold to customers.

## Search

One process, 384 dimensions, ten tenants of which one owns 80 % of the text. Milliseconds,
median, for the large tenant with one and with eight simultaneous searches:

| Chunks in total | dense | lexical (`weighted`) | hybrid (`weighted`) | hybrid, only very common words |
|---|---|---|---|---|
| 2,000 | 34 / 198 | 91 / 171 | 119 / 223 | 99 / 221 |
| 20,000 | 45 / 138 | 81 / 169 | 65 / 216 | 192 / 298 |
| 100,000 | 38 / 127 | 223 / 155 | 135 / 237 | 210 / 393 |

Fifty times more text makes hybrid search at most about twice as slow. With eight
simultaneous searches, one process answers 19 to 29 hybrid searches per second at 100,000
chunks; 95 % of them took less than 0.8 s. Other projects ran on the same laptop: repeated
runs differed by a factor of two.

Without the word statistics (`RAGFORGE_LEXICAL_RANKING=ts_rank_cd`) the same lexical search
takes 2.4 s with eight simultaneous searches at 20,000 chunks. Keep the default.

## Indexing

FastEmbed `bge-small-en-v1.5`, two CPU threads per worker, documents of about six chunks of
maximum length:

| Indexing workers | Documents/s | Chunks/s | Memory of the largest worker |
|---|---|---|---|
| 1 | 0.50 | 3.0 | 330 MiB |
| 2 | 0.85 | 5.0 | 330 MiB |
| 3 | 0.81 | 5.5 | 330 MiB |

The third worker added little: the laptop was shared with the databases and two workers
already kept the available cores busy. Everything around the embedding is much faster: with a
test provider that costs no time, the same pipeline indexes 18 documents/s with one worker
and 34 with six.

Rule of thumb: **10,000 documents of this size need about three hours with two workers.** Load
large collections before the launch, not on the day.

## Changing the embedding model while serving

100 documents (617 chunks), two API processes, two publishers, real embeddings, reads and
writes running throughout:

| Step | Time | Effect on clients |
|---|---|---|
| Staging | 3.6 s | 86 concurrent writes, 0 errors, slowest 3.0 s |
| Backfill | 180 s with one worker | none, the old space keeps serving |
| Activation | 0.7 s | every query answered |
| Repair of 25 deleted vectors | 0.3 s | none |

The backfill is an indexing run: use the table above for its duration.

## Outages and crashes under load

30 documents were uploaded right before or during each fault; real embeddings, two of every
process. After every fault all documents were searchable, PostgreSQL and Qdrant held the same
number of chunks, no upload was refused, and nothing was dead-lettered.

| Fault | Time from the end of the fault until everything was indexed |
|---|---|
| A worker killed after 10 of 30 documents | 54 s |
| A publisher killed while publishing | 53 s |
| Qdrant unreachable for 60 s | 28 s |
| PostgreSQL unreachable for 60 s (for publishers and workers) | 29 s |
| Kafka unreachable for 61 s, publisher restarted meanwhile | 19 s |

An outage only delays indexing. The delay is the time to embed what has piled up.

## Continuous load

Five minutes, 0.4 uploads and four simultaneous query clients, two API processes, two
workers, retrieval without LLM:

| | Result |
|---|---|
| Uploads | 120 of 120 accepted, median 123 ms, 95 % under 338 ms |
| Queries | 7,296, no error; 25 to 32 per second, median 114 to 145 ms, 95 % under 252 ms |
| Backlog | never more than 2 documents |
| Database connections | 21 to 22 throughout |
| Memory | did not grow (API 270 MiB at the start, 239 MiB after four minutes) |

These values are for the first eight of nine half-minute windows. In the last one, Windows
took memory away from all processes at once (API from 239 to 139 MiB) and the median rose to
223 ms, still without errors. That fits the laptop running out of memory, not a leak, but it
was not proven. **Five minutes do not replace a soak test of a day on the real server.**

## Storage

| | Per chunk | 100,000 chunks |
|---|---|---|
| PostgreSQL table `chunks` with its indexes | 3.1 KB | 306 MB, of which 32 MB full-text index |
| Qdrant, vectors only (384 numbers of 4 bytes) | 1.5 KB | 154 MB, plus graph and payload |

Suggested reserve: 10 KB of disk per chunk in total (an assumption, about twice what was
measured), for the write-ahead log and for a rebuild of the vectors beside the old ones.

## Suggested sizes

These follow from the numbers above; they have not been run on a server.

| | Small | Medium |
|---|---|---|
| Chunks | up to 100,000 | up to 1,000,000 (**not measured**; extrapolated) |
| Application host | 4 CPU, 8 GiB: 2 API, 1 publisher, 2 indexers | 8 CPU, 16 GiB: 3 API, 2 publishers, 3 indexers |
| PostgreSQL | 2 CPU, 4 GiB | 4 CPU, 8 GiB |
| Qdrant | 1 CPU, 1 GiB | 2 CPU, 4 GiB |

## Limits for production

Do not go beyond these without a measurement on your own host. They are the largest values that were
measured (on a laptop), or follow from them as shown.

| | Limit | Then |
|---|---|---|
| Chunks | 100,000 | measure search with your data before loading more |
| Searches at once in one API container | 8; 19 to 29 hybrid searches per second at 100,000 chunks | a second container |
| New documents per day | 70,000 of six chunks with two workers around the clock (0.85 per second); plan with half | more workers with cores of their own, up to 6 |
| API containers | 2 were rehearsed | the share of each tenant in one container becomes small, see above |
| Loss of Qdrant | 72,000 chunks can be embedded again in 4 hours with two workers (5 per second) | with more, Qdrant snapshots, or a longer [objective](operations.md#recovery-objectives) |
| Answers per day | the budget | see below |

## Cost

An answer costs about $0.0011: 2,500 input and 400 output tokens on `openai/gpt-oss-120b` (assumed;
`ragforge usage tenants` shows yours).

| `RAGFORGE_LLM_DAILY_BUDGET_USD` | Answers per day | At most per month |
|---|---|---|
| 1 | 900 | $31 |
| 10 | 9,000 | $310 |
| 50 | 45,000 | $1,550 |

Before each call RAGForge sets aside the most it can cost (all of `RAGFORGE_LLM_MAX_TOKENS`, about
$0.004), so the last calls of a day are refused slightly below the limit. If the connection breaks or the
time is up, the provider may have charged the call: then that amount counts as spent, for each attempt. A
bad connection can thus use up the budget faster than the bill of the provider shows. With several containers the
limit can be passed by what they spend within 30 seconds: 300 answers a minute are $0.17. One tenant
can use up the budget of all: set `RAGFORGE_TENANT_LLM_DAILY_BUDGET_USD` as well. Commands of the
operator (`ragforge evaluate`, `ops llm`) have a limit of their own and are not counted.

## Targets to start with

| Signal | Target | Why this value |
|---|---|---|
| Query, 95th percentile (`/api/v1/query`) | under 10 s | almost all of it is the LLM; retrieval had a median of 0.4 s with eight simultaneous searches in the largest tenant |
| Upload accepted, 95th percentile | under 1 s | the document is stored and queued, not embedded |
| Upload to searchable | under 1 min without a backlog | about 2 s per document plus polling |
| Queries answered without a server error | 99.5 % | one host and one Qdrant node; more needs redundancy |

The alerts in [alerts.yml](../deploy/prometheus/alerts.yml) fire on the same signals.

## Repeating the measurements

The runs create their own database, collection and topics, and delete them afterwards. They
need PostgreSQL, Qdrant and Kafka, see the README for the settings.

```bash
B="python -m benchmarks"
E="--set pipeline.embedding_provider=fastembed --set pipeline.embedding_threads=2"

$B quality     --profile baseline                                   # relevance
$B scale       --profile baseline                                   # search by size
$B scale       --profile baseline --set 'params.chunk_counts=[100000]'
$B workers     --profile baseline $E                                # indexing
$B migration   --profile baseline $E --set pipeline.indexing_workers=2
$B reliability --profile baseline $E --set 'params.experiments=["sustained"]'
```

Run nothing else on the machine at the same time, and compare only runs of the same machine.
