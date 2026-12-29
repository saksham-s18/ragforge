# Usage, cost and diagnostics

What RAGForge records about its use, and how tenants and operators read it.

## What is recorded

Every API process and indexing worker adds up, per tenant and hour: requests, outcomes, latency,
tokens, estimated cost and processed chunks, by operation, API key id, scope, provider and model.
The sums are written to the PostgreSQL table `usage_rollups` every 15 seconds. Questions, answers,
document names and keys are never recorded; an API key appears with its public id.

| Operations | |
|---|---|
| Requests | `query`, `ingest`, `preview`, `read`, `delete`, `replay`, `usage` |
| Stages of an answer | `retrieval`, `rerank`, `generation`, `verification`, `answer` |
| Stages of ingestion | `extraction`, `indexing`, `embedding` |

A request contains its stages: do not add them up.

- **Costs are estimates**: tokens at the list prices in `RAGFORGE_LLM_PRICES`. The defaults are of 25
  December 2026. Update them with your contract; `calls_without_price` counts what is missing.
- Percentiles are estimated from 15 latency classes; mean and maximum are exact.
- A process that crashes loses up to 15 seconds of counts. If PostgreSQL is unavailable, counts wait
  in memory, up to a limit. Statistics never delay or fail a request, so do not use them for billing.
- Hourly rows become daily ones after `RAGFORGE_USAGE_HOURLY_RETENTION_DAYS` (30). Daily ones are
  deleted after `RAGFORGE_USAGE_DAILY_RETENTION_DAYS` (400).
- `RAGFORGE_USAGE_TRACKING_ENABLED=false` turns it off. With it on, query latency did not change
  measurably (median 212 ms both ways, 60 questions each).

## For tenants

A key with the scope `usage:read` reads the statistics of its own tenant. There is no parameter for
another one.

```bash
ragforge api-keys create --tenant-slug acme --name dashboard --scope usage:read

curl -H "X-API-Key: $KEY" "http://127.0.0.1:8000/api/v1/usage?days=30&group_by=model&operation=generation"
curl -H "X-API-Key: $KEY" "http://127.0.0.1:8000/api/v1/usage?days=7&interval=day&group_by=key_id"
curl -H "X-API-Key: $KEY" "http://127.0.0.1:8000/api/v1/usage/pipeline"
```

`group_by` accepts `operation`, `outcome`, `key_id`, `scope`, `provider` and `model`, repeatedly.
At most 1,000 rows are returned; `truncated` says that there were more. `/usage/pipeline` shows
documents, chunks, waiting and failed jobs, and when something was last indexed.

## For operators

```bash
ragforge usage tenants --days 7                     # highest cost, most requests
ragforge usage report --tenant-id ID --days 30 --by model
ragforge usage pipeline --tenant-id ID
ragforge ops diagnose                               # what is wrong and what to do; exit code 2 on errors
```

`ops diagnose` checks PostgreSQL, the schema version, Qdrant, waiting events, stuck jobs, dead letters
and open embedding migrations.

### Prometheus

Metrics have no tenant label, neither by name nor by id: `/metrics` is shared, and the number of series
must not grow with customers.

| Metric | Labels |
|---|---|
| `ragforge_operations_total` | operation, outcome |
| `ragforge_operation_duration_seconds` | operation |
| `ragforge_container_memory_bytes`, `ragforge_container_memory_limit_bytes`, `ragforge_container_oom_kills_total`, `ragforge_container_cpu_seconds_total`, `ragforge_container_cpu_throttled_seconds_total` | none; of the API container that answers |
| `ragforge_database_size_bytes`, `ragforge_database_connections`, `ragforge_database_max_connections` | none |
| `ragforge_backup_last_success_timestamp_seconds`, `ragforge_backup_last_size_bytes` | none; only with `RAGFORGE_BACKUP_STATUS_FILE` |
| `ragforge_llm_primary_paused`, `ragforge_llm_fallback_available` | none; only with a fallback |
| `ragforge_llm_budget_used_ratio`, `ragforge_llm_budget_refused_total` | none; scope. Only with a [budget](capacity.md#cost) |
| `ragforge_model_input_tokens_total`, `ragforge_model_output_tokens_total`, `ragforge_model_cost_usd_total`, `ragforge_model_calls_without_price_total` | see `/metrics` |

### Finding one request

Every response has an `X-Request-ID`. A caller may send its own (letters, digits and `-_.`), otherwise
one is generated. Log lines of the request carry it as `request_id`, and the logger `ragforge.access`
writes one line per authenticated request with route, status, duration, tenant and key id.
