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
| 429 "daily budget of this tenant", 503 "until tomorrow" | the LLM budget is spent | [LLM cost](#llm-cost) |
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

### Primary LLM provider down

`ragforge_llm_primary_paused` is 1. After three failures in a row (timeout, rate limit, server error)
questions go to the fallback at once, and one question tries the primary every 30 seconds. Answers
return to it by themselves. Do nothing but read the provider's status page and watch the
[cost](#llm-cost). Without traffic the metric keeps its last value.

- Without a fallback, clients get 503 while the provider is down. For a long outage, make the other
  provider the primary: `RAGFORGE_LLM_PROVIDER`, `RAGFORGE_LLM_MODEL` and the key file, then restart
  the API. The data then goes to that provider: check that your contracts allow it.
- A *refused key* or an invalid request is never passed to the fallback: it has to be repaired.
- `RAGFORGE_LLM_TIMEOUT` (30 s) must stay well below `RAGFORGE_QUERY_TIMEOUT_SECONDS` (60 s).
  Otherwise the time is over before the fallback is asked. `config check` warns.

### LLM fallback refused

The fallback provider rejects its API key (`ragforge_llm_fallback_available` 0, `/health/ready`
`"llm_fallback": "refused"`). Answers come from the primary provider only: if it fails, clients get
503, never a made-up answer. RAGForge asks the fallback again every 15 minutes. Replace the key and
restart the API, or set `RAGFORGE_LLM_FALLBACK_PROVIDER` to an empty value. Without a key there is no
fallback; `config check --role api` warns about it. Check a new key, and the failover
itself, with `ops ops llm --execute --max-cost-usd 0.05`: two short questions, less than a cent. RAGForge
never makes a test call by itself.

### LLM cost

`ragforge usage tenants --days 1` shows who causes it, `usage report --tenant-id ID --by model` with
which model. The figures are estimates from `RAGFORGE_LLM_PRICES`; the invoice decides. To limit it:
lower `RAGFORGE_RATE_LIMIT_QUERY_PER_MINUTE` (all tenants) or revoke the key that is misused.

`RAGFORGE_LLM_DAILY_BUDGET_USD` ends generated answers for the day when it is spent
([how exactly](capacity.md#cost)); uploads and everything else continue. `RagforgeLlmBudgetLow` comes at
80 %, `RagforgeLlmBudgetExhausted` at the end. Decide: raise it and restart the API (a restart alone
does not refill it), or wait until midnight UTC. If one tenant is the cause, set
`RAGFORGE_TENANT_LLM_DAILY_BUDGET_USD`. It is an estimate: set a limit in the provider's account too.

`RagforgeLlmCostUnknown`: a model has no price. Add it, or the estimate is too low.

### Resources

- *Memory of an API container*: `ragforge_container_memory_bytes` against
  `..._limit_bytes`. Expected are up to 640 MB for the service and 192 MB for each extraction
  ([calculation](documents.md#memory)). It should fall after uploads end. If it only ever grows,
  restart the container and report it as a defect.
- *The kernel ended a process*: usually a file extraction, which goes first; that upload got an
  error and nothing else was affected. Raise `RAGFORGE_API_MEMORY`.
- *Database connections*: every process holds up to `POOL_SIZE + MAX_OVERFLOW`
  ([sum](capacity.md#what-limits-what)). Other users of the server count too.
- Growth: `ragforge_database_size_bytes`. The disks of the data services, and the publisher and
  indexer containers, have no metric here: use those of the provider and `docker stats`.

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

### Monitoring

`compose.monitoring.yml` runs Prometheus and Alertmanager on loopback, without a login. From your
machine: `ssh -L 9090:127.0.0.1:9090 -L 9093:127.0.0.1:9093 HOST`.

- The outside service reports a missing heartbeat: the host, Prometheus or Alertmanager is down,
  or the host cannot reach the Internet. `docker compose ps`, then the API itself.
- Silence an alert during planned work in Alertmanager (port 9093), with an end time.

### Alert delivery

Test both channels after every change of a URL, at least quarterly. Announce it: people get messages.

```bash
bash test_alerts.sh     # with COMPOSE_FILE as for deploy.sh; an error unless both channels accept
```

"Accepted" means the chat service took the message (HTTP 200). A service that is overloaded or does not
answer fails the test after two minutes, although Alertmanager still tries: `RAGFORGE_ALERT_TEST_SECONDS`
waits longer. An Alertmanager from before this version must be recreated first. Whether it wakes somebody, only that person knows:
ask. The heartbeat is tested by `docker compose stop alertmanager`: the outside service must report it.

`RagforgeAlertDeliveryFailed` goes to both channels, because one of them is broken:
`docker compose logs alertmanager` names the receiver and the error. Usually the webhook was deleted.
Create a new one, change the secret file, recreate the container, test. If *both* are broken, nobody
hears of it before the quarterly test: the heartbeat still works then.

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

### Recovery objectives

Proposed; the owner of the data decides. Loss: how much may be missing afterwards. Time: until answers
are correct again.

| Event | Loss | Time | Needs |
|---|---|---|---|
| Container or process dies | none | 1 minute | nothing |
| Bad release | none | 15 minutes | `deploy.sh` |
| Qdrant or Kafka lost | none | 4 hours | up to 72,000 chunks with two workers; more need [snapshots or workers](capacity.md#limits-for-production) |
| PostgreSQL or the host lost, managed PostgreSQL | 15 minutes | 4 hours | point-in-time recovery switched on |
| The same with `compose.backup.yml` | **24 hours** | 4 hours | a daily backup; make it more often for less loss |
| Region or provider lost | 24 hours | 1 day | a copy of the backups elsewhere |

The rehearsal restores a small database in seconds and proves only the steps. The restore test on your
host, with your data, shows whether you meet these times.

### Setup

- **Managed PostgreSQL**: enable automated backups with point-in-time recovery. The loss after a
  disaster is then the provider's figure, typically minutes. Prefer this.
- **Otherwise** [compose.backup.yml](../deploy/compose.backup.yml): `pg_dump`, encrypted for a
  public key. **The loss is everything since the last backup, up to a day**, and a restore takes
  time in proportion to the data.

Setting it up:

1. On your own machine, not on the server: `age-keygen -o ragforge-backup.key`. Store that file in
   two places outside the server. **Without it no backup can be read**; with it anyone can read them.
2. On the server, in the secrets directory: the public key (`age1...`) as `backup_public_key`, and
   `backup_database_url` with the role `ragforge_backup`. `roles.sql` creates the role when it gets
   `-v backup_password=...`; it can read everything and change nothing.
3. A directory **on another machine**, mounted and writable by user id 10001:

   ```bash
   export COMPOSE_FILE=compose.production.yml:compose.backup.yml RAGFORGE_BACKUP_DIR=/mnt/backups
   docker compose build backup
   docker compose run --rm backup create      # daily from cron, with these exports
   docker compose up -d api                   # reports the time of the last backup from now on
   ```

`RAGFORGE_BACKUP_KEEP` (14) backups are kept. A failure ends with an error, leaves no file and
keeps the old ones. No success for 26 hours raises `RagforgeBackupMissing`. With this file in
`COMPOSE_FILE`, `deploy.sh` also makes a backup before every migration.

A server that is broken into can delete the backups it can write: let the other machine keep its own
copies or snapshots.

**Keep the checksum** that `create` prints (`sha256 ...`) somewhere else than the backups, for example by
sending the output of the cron job to your log service. Encryption does not show who made a file: with
the public key anybody can make one, and a restore executes what is in it. So `restore` refuses to work
without the checksum, and checks and restores a copy of its own, for which the disk of Docker needs space.

**If the checksum is lost**, `-e RAGFORGE_BACKUP_UNVERIFIED=yes` restores without it. Do that only if nobody
else could write to the storage since the backup was made, and write down who decided it.

### Restore test

Every quarter, with a real backup, and on the server because it holds the data already. It does not
touch the running service, but needs the disk space a second time:

```bash
psql "$ADMIN_URL" -c 'CREATE DATABASE recovery'     # then roles.sql on it
export RAGFORGE_BACKUP_PRIVATE_KEY=/dev/shm/ragforge-backup.key   # bring it, remove it afterwards
docker compose run --rm restore list
export RAGFORGE_BACKUP_SHA256=...                    # as printed when FILE was made
docker compose run --rm -e RAGFORGE_BACKUP_SHA256 restore verify FILE
docker compose run --rm -e RAGFORGE_BACKUP_SHA256 -e RAGFORGE_BACKUP_DATABASE=recovery restore restore FILE
psql "$ADMIN_URL" -c 'DROP DATABASE recovery'
```

Write down the duration: it is your real recovery time.

Once a year, and before the launch, do it on **another machine**, as if this one were gone. It needs
Docker, the `deploy` directory, `production.env`, the secrets from the password store, an empty
PostgreSQL, and one backup fetched from the off-site storage into a local directory
(`RAGFORGE_BACKUP_DIR`). Take nothing from the running server: what is missing then would be missing in
an emergency.

### Restore

1. `compose stop api publisher indexer`
2. New empty server and database, then `roles.sql`.
3. Copy FILE to a local directory. `compose run --rm restore restore FILE` with private key and checksum as above (or the provider's
   restore), then `roles.sql` again. It refuses a database that has tables, and a restore that
   fails leaves it empty.
4. `compose run --rm migrate`: does nothing if the backup is from this release.
5. `compose up -d --wait api publisher indexer`
6. `ops reconcile --all --repair`: removes vectors of documents that are newer than the
   backup and creates missing ones.
7. Smoke test. API keys created after the backup do not exist any more, and keys revoked
   after it **work again: revoke them again**.

### A migration failed or destroyed data

- *It failed*: the previous release keeps serving. Every migration but `0008` is one transaction, so
  nothing changed; `0008` continues where it stopped. Repair the cause and run
  `compose run --rm migrate` again.
- *The new release is bad, the data is right*: `deploy.sh` with the previous digest. Leave the schema.
- *Data is destroyed or wrong*: stop the applications, make a backup of the present state, and
  [restore](#restore) the backup from before the migration into a new database. Everything
  written since then is lost: decide that with the owner of the data.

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
- **Weekly:** `ops ops tls`: exit code 2 if a certificate is invalid or ends within 14 days.
- **Monthly:** build and deploy a new image, also without changes: it brings the fixes of the
  [base image](security.md#image).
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
| `llm` | answers continue while the primary provider is down, hangs or limits the rate, and return to it; a refused key is not hidden; if both fail there is an error, not an invented answer |
| `budget` | certificates of the services; the check of the LLM providers and its cost limit; answers end with the daily budget, for all tenants, also after a restart |
| `alerts` | an outage reaches the right channel with the first step and the runbook, and its end too; the heartbeat leaves the host; a broken channel is noticed and reported through the other |
| `replicas` | two API containers together admit no more than one |
| `backup` | encryption, damaged and forged files, deletion of old ones, restore beside the running service and from an off-site copy alone; a failed migration changes nothing; data destroyed after one comes back |
| `qdrant_loss`, `kafka_loss`, `postgres_loss` | recovery as described above, with the documents checked before and after |
| `credentials` | rotation of client keys, database passwords and the Qdrant key |
| `interrupted_migration` | a schema migration killed half-way is completed by running it again |
| `shutdown` | no lost work or broken answers when containers stop under load |
| `rollback` | the application works on the schema of a later release |
| `uploads` | good, damaged, hostile and too many files; the parser cannot reach secrets or the network |
| `release` | `deploy.sh` makes a backup, migrates and updates, and returns to the previous image when the new one is broken |
