# Operations

Audience: whoever is on call for RAGForge. Commands assume the `deploy` directory of the
host and:

```bash
export RAGFORGE_IMAGE=$(cat .deployed-image) RAGFORGE_ENV_FILE=./production.env RAGFORGE_SECRETS=./secrets
compose() { docker compose -f compose.production.yml "$@"; }
ops() { compose run --rm ops ragforge "$@"; }
```

What to keep in mind:

- **PostgreSQL is the truth.** Documents, keys and jobs exist only there. Qdrant and Kafka
  can be lost completely and rebuilt.
- **Every command below can be repeated.** If one was interrupted, run it again.
- **Do not delete rows, topics or Qdrant collections by hand.**

## First look

```bash
curl -s http://127.0.0.1:8000/health/ready   # which dependency is unavailable, which feature limited
compose ps                                   # restarts, health
ops ops status                               # outbox, dead letters, unfinished and failed jobs
ops ops diagnose                             # the same with causes and next steps
compose logs --since 15m api publisher indexer
```

Logs contain identifiers and error types, never document text, questions or keys. Ask a user who
reports a problem for the `X-Request-ID` of the response and search the logs for it.
[usage.md](usage.md) explains who uses what, latency by stage and cost.

## Alerts

### API down

`compose ps api`. If it restarts in a loop, the log names the reason: a refused
configuration (exit code 3; check with `ops config check --role api`), a schema that is too old
(`compose run --rm migrate`), or the memory limit. Docker reports a killed child process
as an ordinary exit, so look for restarts without an error message in the log, then raise
`RAGFORGE_API_MEMORY`.

### API errors

The access log and `ragforge_http_requests_total` show route and status.

| Status | Meaning | Action |
|---|---|---|
| 401, 403 | key missing, wrong, expired, revoked, or lacking a scope | [authentication failures](#authentication-failures) |
| 408, 413, 422 | request too slow, too large, or invalid | client |
| 413, 415, 422 on `/ingest/files` | file too large, unsupported or damaged; the response says which | client ([limits](documents.md#limits)) |
| 429 | a tenant reached its rate limit or quota, or has too many files in extraction | see `Retry-After`; raise the limit only if capacity allows |
| 499 | the client closed the connection before the answer | client timeout too short |
| 503 on `/ingest/files` | no capacity, or switched off; the response says which | [uploads refused](#uploads-refused) |
| 502, 503 with an LLM message | provider refuses or is unavailable | check the provider's status, key, and whether it still serves the model |
| 500 naming the LLM provider | its key is missing or rejected | renew the key |
| 503 otherwise | PostgreSQL or Qdrant unavailable | sections below |
| 504 | answer took longer than `RAGFORGE_QUERY_TIMEOUT_SECONDS` | [slow queries](#slow-queries) |

"Collection changed during retrieval" during an embedding cutover is expected for single
queries; they can be repeated. If it continues, see [embedding migrations](#embedding-migrations).

### Uploads refused

`ragforge_uploads_rejected_total` names the reason. `/health/ready` shows the state of uploads.

| Reason | Meaning | Action |
|---|---|---|
| `disabled` | `RAGFORGE_UPLOADS_ENABLED=false` | intended; [switch](documents.md#switching-uploads-off) |
| `busy`, `queue_timeout` | more files than the API processes at once | clients repeat; add an API container if it persists |
| `tenant_busy` | one tenant sends more than its share | that client should send fewer at once |
| `unavailable` | the container has no memory for extractions, or the API is stopping | the log says how much is missing; raise `RAGFORGE_API_MEMORY` |
| `too_large`, `unsupported`, `body_timeout`, `body_budget` | too large, of another type, or sent too slowly; too many large ones in transit | client |
| `cancelled` | the client left while its file waited | client timeout too short |

`ragforge_extractions_total` counts what became of files that were processed. `memory` and `timeout`:
the file needs more than the [limits](documents.md#limits) allow. Many `crashed`: a parser fails or
something kills processes; the log has the exit code. A file that fails never affects others.
Under attack, switch uploads off; questions continue.

### LLM fallback refused

The fallback provider rejects its API key (`ragforge_llm_fallback_available` 0, `/health/ready`
`"llm_fallback": "refused"`). Answers come from the primary provider only: if it fails, clients get
503, never a made-up answer. RAGForge asks the fallback again every 15 minutes. Replace the key and
restart the API, or set `RAGFORGE_LLM_FALLBACK_PROVIDER` to an empty value. Without a key there is no
fallback; `config check --role api` warns about it. Check a new key with the provider's own tools:
RAGForge makes no test call, because it would cost money.

### Slow queries

Usually the LLM: compare the duration with the provider's status page. If retrieval is slow:
`compose stats`, then the size of the largest tenant against [capacity.md](capacity.md). After
a bulk load, run `ANALYZE chunks` as `ragforge_migrator` (autovacuum does the same later).

### Indexing stopped

New documents are accepted but not found.

1. `ops ops status` shows where they wait. *Pending outbox events that get older*: publisher or
   Kafka. *No pending events, but unfinished jobs*: indexing worker, Qdrant, or lost
   Kafka data. During a bulk load the oldest job can legitimately be older than the alert
   threshold; what matters is that the numbers fall.
2. `compose logs --tail 100 publisher indexer`. Both wait and retry while a dependency is
   unavailable. Restore the dependency; nothing else is needed.
3. Container unhealthy, or alive without progress: `compose restart publisher indexer`. Work
   in progress is repeated, not lost.

### Dead letters

Events that failed several times for a reason of their own.

```bash
ops outbox status
compose logs indexer | grep -i dead
# after fixing the cause:
ops outbox replay-dead-letters
```

Failed jobs without a dead letter belong to documents that were replaced or deleted since.

### Authentication failures

`ragforge_api_auth_failures_total` has the reason. *expired* or *revoked*: a client still
uses an old key. *invalid*: guessing or a damaged key; addresses with many failures are
already answered with 429. `ops api-keys list --tenant-slug SLUG` shows state, expiry and last
use of one tenant's keys; their history is in the table `api_credential_events`.

If a key may have leaked: `ops api-keys revoke --tenant-slug SLUG --key-id ID` works at once
for all API processes. Then create a new one.

### Embedding migrations

`ops embeddings status MIGRATION_ID` and the
[migration runbook](../README.md#recovery-runbook).

## Incidents

### PostgreSQL down

Effect: the API answers 503, nothing is accepted, workers wait. Nothing is lost.
Restore the server; everything resumes by itself. If the data is lost: [restore](#restore).

### Qdrant down

Effect: dense and hybrid queries fail with 503; ingestion continues; indexing waits.
Resumes by itself.

**Qdrant lost its data**, or a backup of it was restored: queries succeed but find nothing
or too little until the index is rebuilt from PostgreSQL. Keep everything running:

```bash
ops reconcile --all --repair
ops reconcile --all            # must report no drift
```

The stored text is embedded again: plan the time from the embedding rate in
[capacity.md](capacity.md). Consider announcing degraded search meanwhile.

### Kafka down

Effect: queries work, documents are accepted and wait in PostgreSQL. After the broker
returns, the backlog drains by itself, fairly between tenants. An indexing worker that
starts while Kafka is down exits and is restarted by Docker.

### Kafka lost data

Events handed to Kafka but not yet processed are gone; their jobs stay unfinished.

```bash
compose up -d --force-recreate publisher indexer   # recreates missing topics
ops ops requeue-unfinished --older-than-seconds 0
```

## Backup

Only PostgreSQL needs a backup, plus the secrets and `production.env` in a password store.

- Managed PostgreSQL: enable automated backups with point-in-time recovery. The loss after a
  disaster is then the provider's figure, typically minutes.
- Otherwise: `pg_dump -Fc` at least daily, stored on another machine, encrypted. The
  loss is everything since the last dump.

A backup contains all documents. Protect it like the database. Restore one every quarter;
`deploy/rehearsal/run.sh` shows that the procedure works, not that your backup does.

### Restore

1. `compose stop api publisher indexer`
2. New empty server and database, then `roles.sql`.
3. `pg_restore --exit-on-error -d ragforge ragforge.dump` (or the provider's restore), then
   `roles.sql` again.
4. `compose run --rm migrate`: does nothing if the backup is from this release.
5. `compose up -d --wait`
6. `ops reconcile --all --repair`: removes vectors of documents that are newer than the
   backup and creates missing ones.
7. Smoke test. API keys created after the backup do not exist any more, and keys revoked
   after it **work again: revoke them again**.

### Disaster recovery

A lost host: install Docker on a new one, restore `deploy/`, secrets and settings, run
`deploy.sh` with the last digest. A lost region: restore PostgreSQL elsewhere, start empty
Qdrant and Kafka, then step 6. The time is dominated by the PostgreSQL restore and the
re-embedding, both proportional to the amount of text.

## Rotating credentials

| Credential | Procedure | Interruption |
|---|---|---|
| Client API key | `ops api-keys rotate --tenant-slug SLUG --key-id ID --overlap-hours 24`; hand over the new key; `complete-rotation` when the client has switched | none |
| PostgreSQL passwords | new values in the two URL files, `roles.sql` with them, `compose up -d --force-recreate api publisher indexer` | seconds |
| Qdrant key | change it on the server and in the file, recreate the containers | until both agree |
| Kafka password | add the new SCRAM credential, change the file, recreate | none for queries |
| LLM key, metrics token | create the new one, change the file, recreate `api`, delete the old one | seconds |

## Routine

- **Daily, automated:** `ops ops status --max-age-seconds 3600 --fail-on-dead-letters` (exit code
  2 on a problem) if Prometheus is not used.
- **Weekly:** `ops reconcile --all`. Drift without an incident is worth an investigation.
- **Monthly, retention:** old versions and deleted documents keep their text until they are
  purged. `compose run --rm migrate ragforge ops purge --older-than-days 30` only counts;
  `--execute` deletes. A deleted document's path, title and metadata remain as a tombstone.
- **LLM models are retired by their providers.** Subscribe to the deprecation notices of
  [Groq](https://console.groq.com/docs/deprecations) and
  [OpenAI](https://developers.openai.com/api/docs/deprecations). The log line "no longer serves the
  model" means that every answer already comes from the fallback, or that there are none.

## Drills

`bash deploy/rehearsal/run.sh all` runs these procedures against disposable services:

| Drill | What it proves |
|---|---|
| `privileges` | the application role cannot delete, alter or read files; unauthenticated or unencrypted access to the services is refused |
| `qdrant_loss`, `kafka_loss`, `postgres_loss` | recovery as described above, with the documents checked before and after |
| `credentials` | rotation of client keys, database passwords and the Qdrant key |
| `interrupted_migration` | a schema migration killed half-way is completed by running it again |
| `shutdown` | no lost work or broken answers when containers stop under load |
| `rollback` | the application works on the schema of a later release |
| `release` | `deploy.sh` updates, and returns to the previous image when the new one is broken |
