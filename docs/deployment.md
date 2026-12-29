# Deployment

Audience: the person who installs or updates RAGForge in production. Running it afterwards:
[operations.md](operations.md). Sizes and limits: [capacity.md](capacity.md). All settings:
[configuration.md](configuration.md).

Nothing in this repository deploys by itself. The release workflow starts by hand, and its
deploy job stays off until the repository variable `DEPLOY_ENABLED` is `true`.

## Architecture

```mermaid
flowchart LR
  client[Clients] -->|HTTPS| proxy[Reverse proxy<br/>TLS, connection limits]
  proxy -->|127.0.0.1:8000| api[API]
  api -->|TLS| pg[(PostgreSQL 16<br/>source of truth)]
  api -->|TLS + key| qdrant[(Qdrant<br/>rebuildable index)]
  api -->|HTTPS| llm[LLM provider]
  publisher[Outbox publisher] --> pg
  publisher -->|SASL_SSL| kafka[[Kafka]]
  indexer[Indexing workers] --> kafka
  indexer --> pg
  indexer --> qdrant
```

One image runs all four roles; the command selects API, publisher, indexing worker or
migration. [compose.production.yml](../deploy/compose.production.yml) starts them on one
Docker host. It contains no database on purpose: an application update cannot touch data.

One host is enough for the measured load. More hosts need no code change (all state is in
PostgreSQL, Qdrant and Kafka); [several API containers](capacity.md#several-api-containers) share the
request limits. Kubernetes adds nothing this design needs.

### Who protects what

| Protection | Enforced by the application | Must be provided by the infrastructure |
|---|---|---|
| Client authentication, scopes, tenant isolation | yes | |
| Rate limits, quotas, request size and time limits | yes; tenant limits hold for all API containers together | connection flood and DDoS protection. Bodies are received before the caller is authenticated (files after it): anonymous clients can occupy the 8 places for requests above 64 KiB, never the memory |
| TLS to clients | | reverse proxy |
| TLS to PostgreSQL, Qdrant, Kafka | refuses to start without it; `ragforge ops tls` shows issuer and expiry | certificates and their renewal, servers that reject plain connections |
| LLM spending | daily budgets, from estimated prices | a limit in the account of the provider |
| Hostile files | parsed in a [sandbox](security.md#files) | Linux 5.13 or newer |
| Least-privilege database access | [roles.sql](../deploy/postgres/roles.sql) | separate administrator credentials |
| Network access to PostgreSQL, Qdrant, Kafka | | firewall or private network: only the application host |
| Secrets | read from files, never logged | storage, access control, rotation |
| Encryption at rest, backups | | provider or volume settings, see [operations.md](operations.md#backup) |
| Outbound traffic | only the LLM provider is contacted; no URL from a user is ever fetched | egress rules (recommended) |

## Requirements for the data services

| | Requirement | Why |
|---|---|---|
| PostgreSQL | version 16; TLS with a verifiable certificate; no transaction pooler in front (PgBouncer in transaction mode breaks prepared statements and the migration lock); automated backups with point-in-time recovery; `max_connections` of at least the sum in [capacity.md](capacity.md) plus 10 | holds everything that cannot be rebuilt |
| Qdrant | version 1.19; TLS; API key; persistent volume | losing it means empty search results until it is rebuilt, not data loss |
| Kafka | version 3.9 or compatible; `SASL_SSL`; three brokers with replication factor 3 and `min.insync.replicas=2`; retention of at least 7 days; consumer group and topic permissions for one user | losing it delays indexing; events can be published again from PostgreSQL |

With one broker, everything works, but a broker loss needs the
[recovery procedure](operations.md#kafka-lost-data).

## First installation

1. **Roles.** Create the database, then run `deploy/postgres/roles.sql` as administrator
   (the header shows the command). It creates `ragforge_migrator` (owns the schema) and
   `ragforge_app` (reads and writes rows; cannot alter anything or delete rows, except old
   usage statistics).
2. **Secrets.** One file per secret in a directory that only the deployment user and user
   id 10001 can read: `database_url`, `migrator_database_url`, `qdrant_api_key`,
   `kafka_password`, `llm_api_key`, `metrics_token`; more for a fallback LLM, backups and
   monitoring, listed in the settings file.
3. **Settings.** Copy [production.env.example](../deploy/production.env.example) to
   `deploy/production.env` and replace every `CHANGE-ME`.
4. **First start.** On the first deployment no API key exists yet, so start by hand:

   ```bash
   cd deploy
   export RAGFORGE_IMAGE=REGISTRY/ragforge@sha256:DIGEST
   export RAGFORGE_ENV_FILE=./production.env RAGFORGE_SECRETS=./secrets
   compose() { docker compose -f compose.production.yml "$@"; }
   compose run --rm ops ragforge config check --role api
   compose run --rm migrate
   # Run roles.sql a second time: it narrows the rights on the tables that exist now.
   compose up -d --wait
   compose run --rm ops ragforge api-keys create --tenant-slug smoke-test --create-tenant \
     --name smoke --scope query --scope ingest --scope delete --scope jobs:read
   ```
   To rerank with the cross-encoder ([effect and cost](evaluation.md)), the image needs its
   model: build it with `--build-arg RERANKER_MODEL=Xenova/ms-marco-MiniLM-L-6-v2`. An API
   process then uses about 250 MiB more.
5. **Verify** with `deploy/smoke_test.py`: it writes a document, waits until it is indexed,
   asks for it, checks the citation, deletes it and checks that it is gone. This is also
   the only step that proves the LLM key and model name work: check in its output that the
   answer came from the primary provider, not from the fallback.
   Then check certificates and LLM providers. The second command costs less than a cent, and only
   shows the most it can cost without `--execute`:

   ```bash
   compose run --rm ops ragforge ops tls
   compose run --rm ops ragforge ops llm --execute --max-cost-usd 0.05
   ```
6. **Reverse proxy.** Terminate TLS, forward to `127.0.0.1:8000`, limit connections per
   address, and allow bodies up to `RAGFORGE_MAX_REQUEST_BODY_BYTES`. Set
   `RAGFORGE_TRUSTED_PROXIES` to the proxy's address as the container sees it. Do not
   expose `/metrics` and `/health/ready`.
7. **Monitoring.** [compose.monitoring.yml](../deploy/compose.monitoring.yml) runs Prometheus and
   Alertmanager. Create two chat webhooks, one for the channel that wakes somebody up
   (`alert_page_url`) and one that is read on working days (`alert_ticket_url`), and a check at an
   outside service that raises the alarm when it hears nothing (`alert_heartbeat_url`, expecting a
   call every 5 minutes). Set the daily cost in `prometheus/alerts.yml` (`CHANGE-ME`). Change these
   files in your repository, not on the server: the release workflow overwrites them there. Then
   `docker compose up -d --wait prometheus alertmanager` and send a
   [test alert](operations.md#alert-delivery): only a message that arrived proves the setup.
8. **Backups.** Set them up and restore one before the first real document
   ([procedure](operations.md#backup)).
9. **Approval.** Go through [production-readiness.md](production-readiness.md).

The files are combined with `COMPOSE_FILE`, which `deploy.sh` respects, for example
`export COMPOSE_FILE=compose.production.yml:compose.backup.yml:compose.monitoring.yml`.

## Updating

```bash
export RAGFORGE_ENV_FILE=./production.env RAGFORGE_SECRETS=./secrets
export RAGFORGE_SMOKE_API_KEY=... RAGFORGE_SMOKE_METRICS_TOKEN=...
bash deploy/deploy.sh REGISTRY/ragforge@sha256:DIGEST
```

The script refuses to run twice at the same time, checks the configuration, makes a backup if the schema will change (only with
`compose.backup.yml`), migrates, starts the new containers, waits until they
are healthy and runs the smoke test. If the new image does not start or fails the smoke
test, the previous image is started again and the script ends with an error. The API is
unavailable for a few seconds while its container is replaced (one host, one port); queries
in flight are completed first.

After an update, `deploy.sh` leaves two things to you:

```bash
docker compose build --no-cache backup                                 # current script and packages
docker compose up -d --force-recreate --wait prometheus alertmanager   # new rules and routes
```

## Schema migrations and rollback

The rules:

1. **Schema first, application second.** An application refuses to start, and is not ready,
   on a schema older than it needs. Migrations are never run by a starting application.
2. **A migration must keep the previous release working**: add, never rename or remove, in
   the same release. Removing something takes two releases: first stop using it, then drop
   it. The rehearsal checks that an application runs on a newer schema.
3. **Rolling back means starting the previous image**, with `deploy.sh` and its digest. The schema
   stays: the script notices that it is newer than the image and does not migrate. Downgrading the
   schema in production is not part of any procedure.
4. **A migration that destroys data is never automatic.** It needs its own release note, a
   fresh backup and a person who starts it.

Several `alembic upgrade` runs at once are safe: they wait for each other. An interrupted
one is completed by running it again.

| Revision | Content | Effect on a running system | Downgrade |
|---|---|---|---|
| `0001`, `0002` (M1.1, M1.2) | base schema, generations | first installation | drops data: never in production |
| `0003` (M1.4) | API credentials | additive | drops all API keys |
| `0004` (M1.5) | embedding spaces | additive | refused while a migrated collection depends on it |
| `0005`, `0006` (M1.6) | integrity guards | short locks on small tables | drops the guards only |
| `0007` (M1.8) | online migration backfill | short locks on small tables | safe; an open embedding migration must be retried afterwards |
| `0008` (M1.9) | indexes only | built `CONCURRENTLY`: ingestion continues, duration grows with the outbox | drops indexes only |
| `0009` (M2.5) | usage statistics, scope `usage:read` | a new table; short lock on the API credentials | drops the statistics; keys with only `usage:read` are revoked |

The release before M2.5 cannot read a key that has the scope `usage:read`: after a rollback, such
keys fail. Give the scope to separate keys, not to those that query or ingest.

Files (`/ingest/files`) are extracted in the API container. Its default limit of 1 GB is just enough
for two at a time; [memory](documents.md#memory) has the calculation and
[switching uploads off](documents.md#switching-uploads-off) the emergency switch. The image does not
contain OCR.

M2.6 lowers the memory of one extraction from 1024 to 192 MB, because two of them could need twice
what the container has, and refuses files with more than 50,000 paragraphs. If larger files were
accepted before, set `RAGFORGE_EXTRACTION_MAX_MEMORY_MB` and `RAGFORGE_API_MEMORY` accordingly.

M2.7 changes the meaning of the tenant limits: they now hold for all API containers together. With
one container nothing changes. If you run several, set `RAGFORGE_API_REPLICAS`, or each still admits
the whole limit. A slow primary LLM provider is no longer asked twice when there is a fallback. The
image has Python 3.14 and no longer contains `perl`, `mount` or `login`.

M2.8 needs no migration. New in `production.env`: `RAGFORGE_EXTRACTION_SANDBOX=required` (first check
that the host has Linux 5.13 or newer) and `RAGFORGE_LLM_DAILY_BUDGET_USD`. The API does not start with
a budget for a model that has no price. The image no longer contains `bash`, `tar`, `cp`, `sed` or
SQLite; use `sh`, and `docker compose cp` for files. Rebuild the backup image, restart Prometheus and
Alertmanager as above, and keep the checksums that backups print from now on.

Before an update from M1.8 or older, set the new required settings (`config check` lists
them): TLS modes, Qdrant key, metrics token, and `RAGFORGE_RATE_LIMIT_*` or quotas if the
defaults are too low for an existing tenant.

## Release pipeline

- `.github/workflows/ci.yml`, on every push and weekly: lint, types, unit tests, compose and
  shell checks; dependency vulnerabilities and a secret scan of the history; the live
  suite against PostgreSQL, Qdrant and Kafka; image build, image scan, and the full
  deployment rehearsal with all recovery drills.
- `.github/workflows/release.yml`, by hand for one commit: refuses a commit that is
  not merged or has no successful CI, builds, scans, pushes to the GitHub registry with SBOM and provenance, and
  prints the digest. The deploy job is prepared but disabled. To enable it: create the
  environment `production` with required reviewers, add the secrets `DEPLOY_SSH_KEY`,
  `DEPLOY_SSH_KNOWN_HOSTS` and `DEPLOY_SSH_TARGET`, set `DEPLOY_ENABLED=true`.

All actions are pinned to commits, images to digests. Update them deliberately.

## Rehearsal

`bash deploy/rehearsal/run.sh all` deploys the production files against disposable PostgreSQL,
Qdrant and Kafka with verified TLS and authentication, then runs every recovery drill from
[operations.md](operations.md) and removes everything. The upload drill sends real, damaged,
hostile and too many files to the production image and measures its memory. The rehearsal needs
2.5 GB of free memory in Docker, because the API gets the 1 GB of production, and no credentials.
`REHEARSAL_PREVIOUS_IMAGE=IMAGE` also deploys that release first and updates from it.

`bash deploy/rehearsal/public_tls.sh` complements it: the rehearsal has a CA of its own, this script
connects every client of both images to public servers with good, expired, foreign and self-signed
certificates. It needs the Internet and sends no data.

**What it does not prove.** Everything runs on one machine: the LLM providers and alert channels are
stubs, there is one Kafka broker, the database is small, and no reverse proxy, firewall, disk
failure or real load is involved. It shows that the procedures work, not that your server, keys,
webhooks and backups do.

## Cost

**Verified** (read on the providers' pages on 23 December 2026; prices without tax, they change):

| Item | Price | Source |
|---|---|---|
| Virtual machine, 4 vCPU, 8 GiB | $48.00 per month | [DigitalOcean Droplets](https://www.digitalocean.com/pricing/droplets) |
| Managed PostgreSQL, 2 vCPU, 4 GiB, one node | $60.90 per month, storage $0.215 per GiB | [DigitalOcean databases](https://www.digitalocean.com/pricing/managed-databases) |
| Managed Kafka, 3 nodes, 6 GiB together | $147.00 to $148.80 per month (two pages differ) | [DigitalOcean Kafka](https://docs.digitalocean.com/products/databases/kafka/details/pricing/) |
| `openai/gpt-oss-120b` | $0.33 per million input tokens, $0.71 output | [Groq models](https://console.groq.com/docs/models) |
| `gpt-6-luna` | $0.10 per million input tokens, $0.50 output | [OpenAI model page](https://developers.openai.com/api/docs/models/gpt-6-luna) |
| Qdrant Cloud, paid tier | no public price; calculator only | [Qdrant pricing](https://qdrant.tech/pricing) |

**Assumed** (not quotes; check before ordering):

| Setup | Calculation | Per month |
|---|---|---|
| Lean: a broker loss needs the recovery procedure | one machine for RAGForge, one for Qdrant and a single Kafka broker, managed PostgreSQL | about $157 |
| Recommended: managed data services | one machine for RAGForge, one for Qdrant, managed PostgreSQL and 3-node Kafka | about $305 |
| With a PostgreSQL standby | assumes that a standby costs as much as the primary | about $366 |
| LLM | assumes 2,500 input and 400 output tokens per question on `gpt-oss-120b` | about $1.10 per 1,000 questions |

Not included: traffic, backups outside the provider, monitoring, domain, support, staging. The
provider is an example, chosen because it publishes its prices; nothing in RAGForge
depends on it. Kafka is the largest item: it is justified by the indexing pipeline's
requirements, not by the load, which a single broker handles.
