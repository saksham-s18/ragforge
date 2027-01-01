#!/usr/bin/env bash
# Deployment rehearsal: the production compose file, image and configuration rules against
# disposable PostgreSQL, Qdrant and Kafka with verified TLS and authentication, followed by
# the recovery drills of docs/operations.md.
#
#   docker build -t ragforge:rehearsal .
#   bash deploy/rehearsal/run.sh all          deploy, every drill, remove everything
#   bash deploy/rehearsal/run.sh deploy       deploy and leave it running
#   bash deploy/rehearsal/run.sh drill NAME   one drill on the running rehearsal
#   bash deploy/rehearsal/run.sh down         remove containers, volumes and secrets
#
# Everything belongs to the compose project "ragforge-rehearsal". Needs 2.5 GB of
# free memory in Docker (checked). Do not build images while it is running.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export MSYS_NO_PATHCONV=1 # Git Bash: pass container paths through unchanged

WORK=rehearsal/.work
export RAGFORGE_IMAGE=${RAGFORGE_IMAGE:-ragforge:rehearsal}
export RAGFORGE_ENV_FILE=./rehearsal/rehearsal.env RAGFORGE_SECRETS=./$WORK/secrets
export RAGFORGE_LLM_FALLBACK_KEY_NAME=OPENAI_API_KEY RAGFORGE_API_PORT=${RAGFORGE_API_PORT:-18080}
export RAGFORGE_PROMETHEUS_PORT=19090 RAGFORGE_ALERTMANAGER_PORT=19093
export RAGFORGE_BACKUP_IMAGE=ragforge-backup:rehearsal RAGFORGE_BACKUP_DIR=./$WORK/backups
export RAGFORGE_BACKUP_PRIVATE_KEY=./$WORK/backup_private_key # production keeps it elsewhere
# The API has the memory of production: the upload drills check what fits into it.
export RAGFORGE_INDEXERS=1 RAGFORGE_API_MEMORY=1g RAGFORGE_INDEXER_MEMORY=450m
export RAGFORGE_PUBLISHER_MEMORY=160m RAGFORGE_OPS_MEMORY=512m

FILES=compose.production.yml:compose.backup.yml:compose.monitoring.yml:rehearsal/compose.yml
compose() {
  COMPOSE_PATH_SEPARATOR=: COMPOSE_FILE=$FILES \
    docker compose -p ragforge-rehearsal --progress quiet "$@"
}

FAILED=0 PASSED=0
check() { # name, command...
  local name=$1 out started=$SECONDS
  shift
  if out=$("$@" 2>&1); then
    PASSED=$((PASSED + 1))
    echo "PASS  $name ($((SECONDS - started))s)${out:+  [$(tail -n1 <<<"$out" | cut -c1-160)]}"
  else
    FAILED=$((FAILED + 1))
    echo "FAIL  $name ($((SECONDS - started))s)"
    tail -n 15 <<<"$out" | sed 's/^/      /'
  fi
}
ended() { # its output, its exit code
  cat "$1"
  return "$2"
}
answered() { # name, process id, its output: how a command in the background ended
  local code=0 # "check" runs commands in a subshell, which cannot wait for this shell's jobs
  wait "$2" || code=$?
  check "$1" ended "$3" "$code"
}
refused() { # expected message, command...: succeeds when the command fails that way
  local expected=$1 out
  shift
  if out=$("$@" 2>&1); then
    echo "unexpectedly succeeded: $out"
    return 1
  fi
  grep -qiE "$expected" <<<"$out" || { echo "$out"; return 1; }
}

secret() { cat "$WORK/secrets/$1"; }
put_secret() { printf '%s' "$2" >"$WORK/secrets/$1"; }
random() { od -An -N24 -tx1 /dev/urandom | tr -d ' \n'; }
load_secrets() {
  REHEARSAL_QDRANT_KEY=$(secret qdrant_api_key)
  REHEARSAL_KAFKA_PASSWORD=$(secret kafka_password)
  export REHEARSAL_QDRANT_KEY REHEARSAL_KAFKA_PASSWORD
}
create_secrets() {
  mkdir -p "$WORK/secrets" "$WORK/backups"
  chmod 777 "$WORK/backups" # the backup runs as uid 10001
  local name
  for name in pg_admin_password qdrant_api_key kafka_password llm_api_key fallback_llm_api_key \
    metrics_token app_password migrator_password backup_password; do
    put_secret "$name" "$(random)"
  done
  for name in page ticket heartbeat; do
    put_secret "alert_${name}_url" "http://llm:8080/alerts/$name"
  done
  write_database_urls
  docker build -q -t "$RAGFORGE_BACKUP_IMAGE" backup >/dev/null
  docker run --rm --entrypoint age-keygen "$RAGFORGE_BACKUP_IMAGE" 2>/dev/null \
    >"$RAGFORGE_BACKUP_PRIVATE_KEY"
  put_secret backup_public_key "$(sed -n 's/^# public key: //p' "$RAGFORGE_BACKUP_PRIVATE_KEY")"
  monitoring_files
}
# The production rules and routes, only faster: what is rehearsed is that they work together.
monitoring_files() {
  mkdir -p "$WORK/prometheus"
  sed -E 's/^( *for:) .*/\1 4s/' prometheus/alerts.yml >"$WORK/prometheus/alerts.yml"
  sed -E 's/^( *(scrape|evaluation|refresh)_interval:) .*/\1 2s/' prometheus/prometheus.yml \
    >"$WORK/prometheus/prometheus.yml"
  sed -E 's/^( *group_(wait|interval):) .*/\1 1s/' prometheus/alertmanager.yml \
    >"$WORK/prometheus/alertmanager.yml"
}
write_database_urls() {
  put_secret database_url "postgresql://ragforge_app:$(secret app_password)@postgres:5432/ragforge"
  put_secret migrator_database_url \
    "postgresql://ragforge_migrator:$(secret migrator_password)@postgres:5432/ragforge"
  put_secret backup_database_url \
    "postgresql://ragforge_backup:$(secret backup_password)@postgres:5432/ragforge"
}

psql_admin() { compose exec -T postgres psql -X -q -U postgres -v ON_ERROR_STOP=1 "$@"; }
sql() { psql_admin -At -d ragforge -c "$1"; }
apply_roles() { # database
  psql_admin -d "${1:-ragforge}" -v app_password="$(secret app_password)" \
    -v migrator_password="$(secret migrator_password)" \
    -v backup_password="$(secret backup_password)" -f /roles.sql
}
backup() { compose run --rm -T backup "$@"; }
restore() { compose run --rm -T restore "$@"; }
restore_into() { # database, file
  compose run --rm -T -e RAGFORGE_BACKUP_DATABASE="$1" \
    -e RAGFORGE_BACKUP_SHA256="$(backup_sum "$2")" restore restore "$2"
}
backup_sum() { backup_shell "sha256sum $1" | cut -d' ' -f1; }
latest_backup() { restore list | tail -n1 | cut -d' ' -f1; }
backup_shell() { compose run --rm -T --entrypoint sh backup -c "cd /backups && $1"; }
migrate() { compose run --rm -T migrate "$@"; }
ops() { compose run --rm -T ops "$@"; }
drill() { # key file, drill.py arguments...
  local key
  key=$(secret "$1")
  shift
  compose run --rm -T -e DRILL_KEY="$key" -e DRILL_METRICS_TOKEN="$(secret metrics_token)" \
    ops python /tools/drill.py "$@"
}
uploads() { # key file, uploads.py arguments...
  local key
  key=$(secret "$1")
  shift
  compose run --rm -T -e DRILL_KEY="$key" -e DRILL_OTHER_KEY="$(secret key_b)" \
    -e DRILL_METRICS_TOKEN="$(secret metrics_token)" ops python /tools/uploads.py "$@"
}
smoke() {
  compose run --rm -T -e RAGFORGE_SMOKE_API_KEY="$(secret key_a)" \
    -e RAGFORGE_SMOKE_METRICS_TOKEN="$(secret metrics_token)" \
    ops python /tools/smoke_test.py http://api:8000
}
create_key() { # tenant, file, scopes (default: all that the drills need)
  local out scope scopes=()
  for scope in ${3:-query ingest delete jobs:read}; do scopes+=(--scope "$scope"); done
  out=$(ops ragforge api-keys create --tenant-slug "$1" --create-tenant --name rehearsal \
    "${scopes[@]}" --json)
  put_secret "$2" "$(grep -oE 'rfk_[A-Za-z0-9_-]+' <<<"$out" | awk 'length > 40' | head -n1)"
  [ -s "$WORK/secrets/$2" ] || { echo "no key in the output"; return 1; }
}
in_sync() { # reconciliation without --repair finds no drift in any collection
  local out
  out=$(ops ragforge reconcile --all --json) || { echo "$out"; return 1; }
  echo "$out" | compose run --rm -T ops python -c '
import json, sys
text = sys.stdin.read()
reports = json.loads(text[text.index("["):])
drift = [r for r in reports if r["total_discrepancies"]]
print(len(reports), "collections compared;", len(drift), "with drift", drift[:1])
sys.exit(bool(drift) or not reports)'
}
exit_code() { docker inspect -f '{{.State.ExitCode}}' "$(compose ps -aq "$1")"; }
stops_cleanly() { # service, expected exit code
  compose stop "$1"
  [ "$(exit_code "$1")" = "${2:-0}" ] || { echo "exit code $(exit_code "$1")"; compose logs --tail 20 "$1"; return 1; }
}
apps_up() { compose up -d --wait --wait-timeout 120 api publisher indexer "$@"; }
# Destroys a data service of this rehearsal together with its volume. "-v" adds the anonymous
# volumes Docker created for that container (the Kafka image declares two); Docker never
# removes a volume this way that was attached by name or that another container uses.
destroy() { # service, volume
  compose rm -sfv "$1"
  docker volume rm "ragforge-rehearsal_$2" >/dev/null
}

# Refuses to start when anything of this project exists, so that a rehearsal only ever removes
# what it created itself. Must run before "trap down EXIT".
require_unused() {
  local found
  found=$(docker ps -aq --filter label=com.docker.compose.project=ragforge-rehearsal &&
    docker volume ls -q --filter name=^ragforge-rehearsal_)
  [ -z "$found" ] || { echo "a rehearsal exists already; check it, then use '$0 down'"; exit 1; }
}

deploy() {
  local free
  free=$(docker run --rm "$RAGFORGE_IMAGE" awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
  if [ "$free" -lt "${REHEARSAL_MIN_MEMORY_MB:-2500}" ]; then
    echo "Docker has only $free MB of free memory; the rehearsal could starve other containers."
    exit 1
  fi
  create_secrets
  load_secrets
  echo "== Deployment"
  check "unconfigured image refuses to start" \
    refused "Refusing to start" docker run --rm "$RAGFORGE_IMAGE"
  check "certificates" compose run --rm -T certs
  check "PostgreSQL, Qdrant, Kafka and LLM stub are up" \
    compose up -d --wait --wait-timeout 120 postgres qdrant kafka llm
  check "database roles" apply_roles
  check "workers refuse a database without schema" \
    refused "alembic upgrade head" compose run --rm -T publisher
  check "migration as schema owner" migrate
  check "roles are narrowed after the migration" apply_roles
  local role
  for role in api publisher indexer; do
    check "configuration of $role is production-safe" ops ragforge config check --role "$role"
  done
  check "API, publisher and indexer are healthy" apps_up
  check "API key for tenant A" create_key tenant-a key_a
  check "API key for tenant B" create_key tenant-b key_b
  check "smoke test" smoke
  check "tenant A documents accepted" drill key_a load a 60
  check "tenant B documents accepted" drill key_b load b 20
  check "everything indexed" drill key_a idle 120
  check "tenant A finds its facts" drill key_a facts a
  check "tenant B sees nothing of tenant A" drill key_b isolated a
  check "PostgreSQL and Qdrant agree" in_sync
}

as_app() { # sslmode, statement
  compose exec -T -e PGPASSWORD="$(secret app_password)" -e PGSSLROOTCERT=/ca.pem postgres \
    psql -X -q -v ON_ERROR_STOP=1 \
    "host=postgres user=ragforge_app dbname=ragforge sslmode=$1" -c "$2"
}
drill_privileges() {
  check "application role reads" as_app require "SELECT count(*) FROM documents"
  check "unencrypted PostgreSQL is refused" refused "no encryption|pg_hba" as_app disable "SELECT 1"
  local statement
  for statement in "DROP TABLE documents" "CREATE TABLE x (i int)" "DELETE FROM documents" \
    "TRUNCATE chunks" "ALTER TABLE chunks DISABLE TRIGGER ALL" \
    "UPDATE api_credential_events SET actor = 'x'" "UPDATE alembic_version SET version_num = 'x'" \
    "SET ROLE ragforge_migrator" "COPY documents TO PROGRAM 'id'"; do
    check "application role cannot: $statement" \
      refused "permission denied|must be owner" as_app require "$statement"
  done
  check "Qdrant without key is refused" refused "HTTP Error 40[13]" ops python -c \
    'import urllib.request as u; u.urlopen("https://qdrant:6333/collections")'
  check "Kafka without credentials is refused" refused "Unable to bootstrap|KafkaConnectionError" \
    compose run --rm -T -e RAGFORGE_KAFKA_SECURITY_PROTOCOL=SSL ops python -c '
import asyncio
from aiokafka import AIOKafkaProducer
from ragforge.adapters.kafka import KafkaSecurity
from ragforge.core.config import get_settings
s = get_settings()
async def main():
    await AIOKafkaProducer(bootstrap_servers=s.kafka_bootstrap_servers, request_timeout_ms=5000,
                           **KafkaSecurity.from_settings(s).client_kwargs()).start()
asyncio.run(main())'
}

api_state() { # restarts, processes that the kernel ended, started at
  local id
  id=$(compose ps -q api)
  docker inspect -f '{{.RestartCount}} {{.State.OOMKilled}} {{.State.StartedAt}}' "$id"
}
extraction_processes() { # their number, after sending them a signal (0: none)
  compose exec -T api python -c '
import os, sys, pathlib
found = [int(p.parent.name) for p in pathlib.Path("/proc").glob("[0-9]*/cmdline")
         if b"-m\0ragforge.extraction.child\0" in p.read_bytes()]
for pid in found: os.kill(pid, int(sys.argv[1]))
print(len(found))' "$@"
}
memory_plan() { # what the running container allows, seen from inside it
  compose exec -T api python -c '
from pathlib import Path
from ragforge.core.config import get_settings
from ragforge.extraction.runner import build_extractor
s = get_settings()
e = build_extractor(s)
limit = int(Path("/sys/fs/cgroup/memory.max").read_text())
each = e.limits.max_memory_bytes
need = s.extraction_reserved_memory_mb * 2**20 + e.max_concurrent * each
print(f"container {limit >> 20} MB, {e.max_concurrent} extractions of {each >> 20} MB")
assert e.max_concurrent == s.extraction_max_concurrent and need <= limit'
}
peak_memory() { # of the API container, against its limit; and nothing was ended for memory
  compose exec -T api python -c '
from pathlib import Path
root = Path("/sys/fs/cgroup")
events = dict(l.split() for l in (root / "memory.events").read_text().splitlines())
peak, limit = (int((root / f).read_text()) >> 20 for f in ("memory.peak", "memory.max"))
kills = events["oom_kill"]
print(f"peak {peak} of {limit} MB, ended for memory: {kills}")
assert kills == "0"'
}
sandboxed() { # what a file could do that takes over the process that reads it: nothing
  compose exec -T api python -c '
import os, pathlib, resource, socket, subprocess, sys
from ragforge.extraction import sandbox
secrets = sorted(pathlib.Path("/run/secrets").iterdir())
assert secrets and all(s.read_bytes() for s in secrets), "the service itself can read them"
sandbox.restrict(sys.path)
attempts = {f"read {s.name}": s.read_bytes for s in secrets}
attempts["read the environment"] = pathlib.Path("/proc/1/environ").read_bytes
attempts["connect"] = lambda: socket.create_connection(("postgres", 5432), 3)
attempts["open a socket"] = socket.socket
attempts["write"] = lambda: open("/tmp/x", "w")
attempts["start a program"] = lambda: subprocess.run(["/bin/sh", "-c", "exit"])
attempts["end the service"] = lambda: os.kill(1, 0)
attempts["limits of the service"] = lambda: resource.prlimit(1, resource.RLIMIT_CPU)
attempts["start a process"] = os.fork
for name, attempt in attempts.items():
    try:
        attempt()
    except (PermissionError, socket.gaierror):
        continue
    raise SystemExit("possible: " + name)
print(len(attempts), "attempts refused, among them", len(secrets), "secrets")'
}
temporary_files() { # none may be left
  local found
  found=$(compose exec -T api ls -A /tmp) || return 1
  echo "$found"
  test -z "$found"
}

service_memory() { # what the API process itself holds, also in swap, against its reserve
  compose exec -T api python -c '
import pathlib
from ragforge.core.config import get_settings
for p in pathlib.Path("/proc").glob("[0-9]*"):
    if b"uvicorn" in (p / "cmdline").read_bytes() and (p / "exe").resolve().name.startswith("python"):
        fields = dict(l.split(":", 1) for l in (p / "status").read_text().splitlines())
        held = sum(int(fields[k].split()[0]) for k in ("RssAnon", "VmSwap")) >> 10
        reserve = get_settings().extraction_reserved_memory_mb
        print(f"{held} of {reserve} MB")
        assert held <= reserve
        break
else:
    raise SystemExit("the API process was not found")'
}

drill_uploads() {
  local before pid i
  before=$(api_state)
  check "extractions fit into the container" memory_plan
  check "the process that reads files cannot reach anything" sandboxed
  check "PDF, DOCX and HTML are indexed and cited" uploads key_a formats files
  check "bad files are refused" uploads key_a refused
  check "key without the scope ingest" create_key tenant-a key_query query
  check "it can query but not upload" uploads key_query scope
  check "a flood of one tenant leaves room for others" uploads key_a flood
  check "the most memory that uploads can ask for" uploads key_a pressure
  # Repeated: memory that the service does not give back adds up.
  for i in 2 3 4; do
    check "the same again ($i)" uploads key_a pressure preview
  done
  # Its files are long, and later documents of the same tenant are indexed after them.
  check "the accepted files are indexed" drill key_a idle 600
  check "a client that leaves ends its extraction" uploads key_a leave
  uploads key_a slow 120 422 >"$WORK/killed" 2>&1 &
  pid=$!
  check "extraction in progress" uploads key_a wait-running
  check "its process is killed" extraction_processes 9
  answered "that upload is answered" "$pid" "$WORK/killed"
  check "the next upload works" uploads key_a slow 3 202
  check "no process is left" test "$(extraction_processes 0)" = 0
  check "no temporary file is left" temporary_files
  check "memory stayed within the container" peak_memory
  check "the service stays within its reserve" service_memory
  check "the API never restarted" test "$(api_state)" = "$before"
  # Longer than the shutdown may take: not accepted, so nothing may remain of it.
  uploads key_a slow 400 "0|500|503" >"$WORK/shutdown" 2>&1 &
  pid=$!
  check "long extraction in progress" uploads key_a wait-running
  check "API stops in time" stops_cleanly api 143
  answered "its client was told, or cut off" "$pid" "$WORK/shutdown"
  export REHEARSAL_UPLOADS=false
  check "API started with uploads switched off" apps_up
  check "only uploads are off" uploads key_a disabled
  check "smoke test without uploads" smoke
  unset REHEARSAL_UPLOADS
  check "API started with uploads" apps_up
  check "uploads work again" uploads key_a formats again
  check "everything indexed" drill key_a idle 120
  check "tenant B sees nothing of tenant A" drill key_b isolated a
  check "PostgreSQL and Qdrant agree" in_sync
}

drill_qdrant_loss() { # while the API and the workers keep running
  destroy qdrant qdrantdata
  check "Qdrant lost with all its data; empty instance started" compose up -d --wait qdrant
  check "new document while the index is empty" drill key_a load during 0
  check "index rebuilt from PostgreSQL" ops ragforge reconcile --all --repair
  check "nothing dead-lettered, everything indexed" drill key_a idle 180
  check "PostgreSQL and Qdrant agree" in_sync
  check "facts from before the loss" drill key_a facts a
  check "facts from during the loss" drill key_a facts during
  check "tenants are still isolated" drill key_b isolated a
}

drill_postgres_loss() {
  local before file started
  check "backup" backup create
  file=$(latest_backup)
  before=$(sql "SELECT count(*) FROM documents")
  check "documents written after the backup" drill key_a load after 0
  check "they are indexed" drill key_a idle 60
  check "applications stopped" compose stop api publisher indexer
  started=$SECONDS
  destroy postgres pgdata
  check "PostgreSQL lost with all its data; empty instance started" compose up -d --wait postgres
  check "roles recreated" apply_roles
  check "backup restored" restore_into ragforge "$file"
  check "grants reapplied" apply_roles
  check "schema is current" migrate
  check "document count matches the backup" test "$(sql "SELECT count(*) FROM documents")" = "$before"
  check "applications started" apps_up
  check "vectors newer than the backup removed" ops ragforge reconcile --all --repair
  echo "      measured: $((SECONDS - started))s from the loss to a consistent service, $before documents"
  check "PostgreSQL and Qdrant agree" in_sync
  check "facts from before the backup" drill key_a facts a
  check "facts from after the backup are gone (RPO)" drill key_a isolated after
  check "keys restored, pipeline works" smoke
}

drill_kafka_loss() {
  check "indexer stopped" stops_cleanly indexer
  check "documents accepted meanwhile" drill key_a load kafka 0
  local i
  for i in $(seq 60); do
    [ "$(sql "SELECT count(*) FROM outbox_events WHERE status <> 'completed'")" = 0 ] && break
    sleep 1
  done
  check "their events were handed to Kafka" test "$i" -lt 60
  destroy kafka kafkadata
  check "Kafka lost with all its data; empty broker started" compose up -d --wait kafka
  check "workers restarted" compose up -d --wait --force-recreate publisher indexer
  check "lost events are visible as unfinished jobs" refused "ragforge_jobs_unfinished" \
    drill key_a idle 10
  check "events published again" ops ragforge ops requeue-unfinished --older-than-seconds 0
  check "everything indexed" drill key_a idle 120
  check "facts of the lost events" drill key_a facts kafka
}

drill_credentials() {
  local old new
  old=$(secret key_b)
  check "API key rotated with overlap" rotate_key_b
  put_secret key_old "$old"
  check "old key still works" drill key_old status 200
  check "new key works" drill key_b status 200
  new=$(secret key_b)
  check "rotation completed" ops ragforge api-keys complete-rotation --tenant-slug tenant-b \
    --key-id "$(cut -d_ -f2 <<<"$new")"
  check "old key refused" drill key_old status 403
  put_secret app_password "$(random)"
  put_secret qdrant_api_key "$(random)"
  write_database_urls
  load_secrets
  check "new database password set" apply_roles
  check "Qdrant restarted with a new key" compose up -d --wait qdrant
  check "applications restarted with new secrets" apps_up --force-recreate --no-deps
  check "pipeline works with new credentials" smoke
}
rotate_key_b() {
  local out
  out=$(ops ragforge api-keys rotate --tenant-slug tenant-b --overlap-hours 1 --json \
    --key-id "$(cut -d_ -f2 <"$WORK/secrets/key_b")")
  put_secret key_b "$(grep -oE 'rfk_[A-Za-z0-9_-]+' <<<"$out" | awk 'length > 40' | head -n1)"
  [ -s "$WORK/secrets/key_b" ]
}

drill_interrupted_migration() { # in a second database of the rehearsal server
  local url i container
  psql_admin -d postgres -c "CREATE DATABASE interrupted" >/dev/null
  apply_roles interrupted
  url=$(secret migrator_database_url)
  url=${url%/ragforge}/interrupted
  isql() { psql_admin -At -d interrupted -c "$1"; }
  invalid="SELECT count(*) FROM pg_index WHERE NOT indisvalid"
  check "schema at the previous release" \
    compose run --rm -T -e RAGFORGE_DATABASE_URL="$url" migrate alembic upgrade 20261222_0007
  # An open write transaction makes CREATE INDEX CONCURRENTLY wait half-way.
  isql "BEGIN; LOCK TABLE outbox_events IN ROW EXCLUSIVE MODE; SELECT pg_sleep(40); COMMIT" \
    >/dev/null 2>&1 &
  sleep 1
  container=$(compose run -d -T -e RAGFORGE_DATABASE_URL="$url" migrate)
  for i in $(seq 30); do
    [ "$(isql "$invalid")" != 0 ] && break
    sleep 1
  done
  docker kill "$container" >/dev/null
  docker rm "$container" >/dev/null
  check "killed migration left a half-built index" test "$(isql "$invalid")" != 0
  check "recorded version is still the previous one" \
    test "$(isql "SELECT version_num FROM alembic_version")" = 20261222_0007
  isql "SELECT pg_terminate_backend(pid) FROM pg_stat_activity
        WHERE datname = 'interrupted' AND pid <> pg_backend_pid()" >/dev/null
  wait || true
  check "same command again completes it" \
    compose run --rm -T -e RAGFORGE_DATABASE_URL="$url" migrate
  check "no invalid index remains" test "$(isql "$invalid")" = 0
  check "one step down and up again" compose run --rm -T -e RAGFORGE_DATABASE_URL="$url" migrate \
    sh -c "alembic downgrade -1 && alembic upgrade head && alembic check"
  psql_admin -d postgres -c "DROP DATABASE interrupted WITH (FORCE)" >/dev/null
}

row_counts() { # of every table of a database, except the statistics that keep changing
  psql_admin -At -d "$1" -c "
    SELECT string_agg(t || '=' || (xpath('/row/n/text()', query_to_xml(
      format('SELECT count(*) AS n FROM %I', t), false, true, '')))[1]::text, ' ' ORDER BY t)
      FROM (SELECT relname::text AS t FROM pg_class
             WHERE relnamespace = 'public'::regnamespace AND relkind = 'r'
               AND relname NOT IN ('usage_rollups', 'alembic_version')) tables"
}
copy_offsite() { # through a pipe, as rclone, ssh or a storage client would read it
  backup_shell "cat $1" >"$WORK/offsite/$1"
  chmod 644 "$WORK/offsite/$1"
  test -s "$WORK/offsite/$1"
}
recovery_database() { # an empty one, next to the real one
  psql_admin -d postgres -c "DROP DATABASE IF EXISTS recovery WITH (FORCE)" \
    -c "CREATE DATABASE recovery" 2>/dev/null
  apply_roles recovery
}
recovery_migrate() { # arguments: another command than the migration to the newest schema
  local url
  url=$(secret migrator_database_url)
  compose run --rm -T -e RAGFORGE_DATABASE_URL="${url%/ragforge}/recovery" migrate "$@"
}
offsite() { # command...: with only the copy of the backup, as on another machine
  RAGFORGE_BACKUP_DIR=./$WORK/offsite compose run --rm -T "$@"
}
drill_backup() { # and what it is for: a migration that fails or destroys data
  local file before version sum key
  version="SELECT version_num FROM alembic_version"
  check "backup" backup create
  file=$(latest_backup)
  sum=$(backup_sum "$file")
  check "it can be read with the private key" restore verify "$file"
  check "and has the expected checksum" \
    compose run --rm -T -e RAGFORGE_BACKUP_SHA256="$sum" restore verify "$file"
  # Whoever can write to the storage can encrypt for the public key as well.
  key=$(secret backup_public_key)
  backup_shell "echo 'SELECT 1' | age -r $key >ragforge-20200102T000000Z.dump.age"
  check "a forged backup is refused" refused "is not the backup with this checksum" \
    compose run --rm -T -e RAGFORGE_BACKUP_SHA256="$sum" restore \
    restore ragforge-20200102T000000Z.dump.age
  check "nor is one restored without a checksum" refused "needs RAGFORGE_BACKUP_SHA256" \
    restore restore ragforge-20200102T000000Z.dump.age
  backup_shell "rm ragforge-20200102T000000Z.dump.age"
  check "its time is in the metrics" drill key_a backup-age 300
  check "it is encrypted, and only its owner may read the file" backup_shell \
    "head -c 21 $file | grep age-encryption.org && [ \$(stat -c %a $file) = 600 ]"
  check "the role for backups cannot write" refused "read-only|permission denied" compose exec -T \
    -e PGPASSWORD="$(secret backup_password)" -e PGSSLROOTCERT=/ca.pem postgres psql -X -q \
    "host=postgres user=ragforge_backup dbname=ragforge sslmode=require" -c "DELETE FROM documents"
  backup_shell "head -c -200 $file >ragforge-20200101T000000Z.dump.age"
  check "a truncated backup is noticed" refused "cannot be read" \
    restore verify ragforge-20200101T000000Z.dump.age
  check "a database with tables is never overwritten" refused "only into an empty one" \
    restore_into ragforge "$file"
  check "a failing backup is reported" refused "could not translate|failed" \
    compose run --rm -T -e RAGFORGE_BACKUP_DATABASE=missing backup create
  check "and leaves no file" test "$(backup_shell 'ls -A | grep -c partial || true')" = 0
  check "old backups are deleted" compose run --rm -T -e RAGFORGE_BACKUP_KEEP=1 backup create
  check "only the newest is left" test "$(restore list | wc -l)" = 1
  file=$(latest_backup)

  before=$(row_counts ragforge)
  check "empty database for a restore test" recovery_database
  check "restored beside the running service" restore_into recovery "$file"
  check "every table has all its rows" test "$(row_counts recovery)" = "$before"
  check "grants reapplied" apply_roles recovery

  # Off-site: another directory with nothing but the copy, and the key from elsewhere.
  mkdir -m 755 "$WORK/offsite"
  sum=$(backup_sum "$file")
  check "encrypted copy leaves the host" copy_offsite "$file"
  check "empty database on the other side" recovery_database
  check "restored from the copy alone" offsite -e RAGFORGE_BACKUP_DATABASE=recovery \
    -e RAGFORGE_BACKUP_SHA256="$sum" restore restore "$file"
  check "every table has all its rows" test "$(row_counts recovery)" = "$before"
  check "grants reapplied" apply_roles recovery
  check "schema of the previous release" recovery_migrate alembic downgrade 20261223_0008
  check "backup before the migration" \
    compose run --rm -T -e RAGFORGE_BACKUP_DATABASE=recovery backup create
  file=$(latest_backup)
  psql_admin -d recovery -c "CREATE TABLE usage_rollups (in_the_way int)"
  check "a migration that fails is reported" refused "already exists" recovery_migrate
  check "and changed nothing" test "$(psql_admin -At -d recovery -c "$version")" = 20261223_0008
  psql_admin -d recovery -c "DROP TABLE usage_rollups"
  check "after the repair it completes" recovery_migrate
  psql_admin -d recovery -c "TRUNCATE chunks CASCADE"
  check "data destroyed after the migration" \
    test "$(psql_admin -At -d recovery -c "SELECT count(*) FROM chunks")" = 0
  check "empty database again" recovery_database
  check "backup from before the migration restored" restore_into recovery "$file"
  check "and migrated" recovery_migrate
  check "every table has all its rows again" test "$(row_counts recovery)" = "$before"
  check "the schema is complete" recovery_migrate alembic check
  psql_admin -d postgres -c "DROP DATABASE recovery WITH (FORCE)"
}

drill_llm() { # simulated providers: no request leaves this machine
  check "the primary provider answers" drill key_a answers groq 4 10
  check "it is down" drill key_a llm groq down
  check "the fallback answers" drill key_a answers openai 1 10
  check "also under load" drill key_a answers openai 8 10
  check "readiness and metrics say so" drill key_a gauge ragforge_llm_primary_paused 1
  drill key_a llm groq down
  check "further questions do not wait for the primary" drill key_a answers openai 8 5
  check "it is hardly asked any more" drill key_a calls groq 0 1
  check "it works again" drill key_a llm groq ok
  check "answers return to it" drill key_a back groq 45
  check "metrics say so" drill key_a gauge ragforge_llm_primary_paused 0
  check "it accepts requests but never answers" drill key_a llm groq hang
  # Its timeout is 30 s, a query may take 60 s.
  check "questions still get an answer" drill key_a answers openai 3 45
  check "the next ones without waiting" drill key_a answers openai 8 5
  drill key_a llm groq ok
  check "answers return to the primary" drill key_a back groq 75
  check "it limits the rate" drill key_a llm groq limited
  check "the fallback answers" drill key_a answers openai 2 10
  check "both are down" drill key_a llm openai down
  check "an error, never an invented answer" drill key_a unanswered 503
  drill key_a llm openai ok
  drill key_a llm groq ok
  check "answers return to the primary" drill key_a back groq 45
  drill key_a llm openai ok
  check "the key of the primary is refused" drill key_a llm groq refused
  check "that is an error to repair" drill key_a unanswered 500
  check "the fallback does not hide it" drill key_a calls openai 0 0
  drill key_a llm groq ok
  check "everything is normal" drill key_a answers groq 4 10
}

llm_check() { compose run --rm -T ops ragforge ops llm "$@"; }
drill_budget() {
  local spent
  check "PostgreSQL, Qdrant and Kafka have valid certificates" three_valid_certificates
  check "the LLM check shows its cost first" llm_check
  drill key_a llm openai ok
  drill key_a llm groq ok
  check "nobody was asked" drill key_a calls groq 0 0
  check "primary and failover work" llm_check --execute --max-cost-usd 0.05
  check "the primary was asked once" drill key_a calls groq 1 1
  check "the fallback too" drill key_a calls openai 1 1
  sleep 16 # until the API has written its statistics
  spent=$(sql "SELECT coalesce(sum(cost_nano_usd), 0) / 1e9 FROM usage_rollups
               WHERE bucket_start >= date_trunc('day', now(), 'UTC')")
  REHEARSAL_LLM_BUDGET=$(awk -v spent="$spent" 'BEGIN {printf "%.6f", spent + 0.006}')
  export REHEARSAL_LLM_BUDGET
  check "API with a budget of \$$REHEARSAL_LLM_BUDGET, spent \$$spent" apps_up
  drill key_a llm groq ok
  check "answers end with the budget" drill key_a exhausted 20
  check "for every tenant" drill key_b unanswered 503
  check "the fallback does not step in" drill key_a calls openai 1 1
  check "a restart does not refill it" apps_up --force-recreate --no-deps
  drill key_a llm groq ok
  check "still no answers" drill key_a unanswered 503
  check "and nobody was asked" drill key_a calls groq 0 0
  unset REHEARSAL_LLM_BUDGET
  check "a higher budget" apps_up
  check "answers again" drill key_a answers groq 4 10
}
three_valid_certificates() { # the stubs of the LLM providers have none, and are reported
  local out
  out=$(compose run --rm -T ops ragforge ops tls || true)
  echo "$out"
  [ "$(grep -cE '^ok +(postgres|qdrant|kafka) ' <<<"$out")" = 3 ] &&
    [ "$(grep -cE '^error +llm .*without a verified' <<<"$out")" = 2 ]
}

test_alerts() { # the script of production
  COMPOSE_PATH_SEPARATOR=: COMPOSE_FILE=$FILES COMPOSE_PROJECT_NAME=ragforge-rehearsal \
    COMPOSE_PROGRESS=quiet RAGFORGE_ALERT_TEST_SECONDS=40 bash ./test_alerts.sh
}
drill_alerts() {
  backup_shell "rm -f /status/last" # as if no backup had ever been made
  check "Prometheus and Alertmanager accept their files" \
    compose up -d --wait --wait-timeout 90 prometheus alertmanager
  check "the heartbeat leaves the host" drill key_a alert heartbeat RagforgeWatchdog 40
  check "no backup yet: ticket" drill key_a alert ticket "TICKET: RagforgeBackupMissing" \
    "First: docker compose run" "operations.md#backup" 60
  check "backup" backup create
  check "ticket closed" drill key_a alert ticket "RESOLVED: RagforgeBackupMissing" 60
  drill key_a llm groq down
  check "questions while the primary LLM is down" drill key_a answers openai 4 10
  check "ticket" drill key_a alert ticket "TICKET: RagforgeLlmPrimaryDown" 60
  drill key_a llm groq ok
  check "answers return to the primary" drill key_a back groq 45
  check "ticket closed" drill key_a alert ticket "RESOLVED: RagforgeLlmPrimaryDown" 60
  check "API stopped" compose stop api
  check "somebody is woken up" drill key_a alert page "PAGE: RagforgeApiDown" \
    "First: docker compose ps api" "operations.md#api-down" 60
  check "API started" apps_up
  check "and told that it is over" drill key_a alert page "RESOLVED: RagforgeApiDown" 60
  check "test messages reach both channels" test_alerts
  check "the page" drill key_a alert page "TEST of the page channel" 5
  check "the ticket" drill key_a alert ticket "TEST of the ticket channel" 5
  put_secret alert_page_url "http://llm:8080/broken" # as if the webhook had been deleted
  check "Alertmanager with a broken page channel" \
    compose up -d --wait --force-recreate --no-deps alertmanager
  check "the test notices it" refused "a channel refused" test_alerts
  check "and the other channel says so" \
    drill key_a alert ticket "RagforgeAlertDeliveryFailed" 60
  put_secret alert_page_url "http://llm:8080/alerts/page"
  check "channel repaired" compose up -d --wait --force-recreate --no-deps alertmanager
  check "both channels work again" test_alerts
  check "tickets never went to the page channel" refused "received: " \
    drill key_a alert page RagforgeBackupMissing 1
  check "no message was sent twice" drill key_a alerts-once ticket page
  check "memory of the monitoring" docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' \
    "$(compose ps -q prometheus)" "$(compose ps -q alertmanager)"
  compose rm -sf prometheus alertmanager
}

drill_replicas() { # limits hold for all containers together
  local port=$RAGFORGE_API_PORT
  export RAGFORGE_API_REPLICAS=2 RAGFORGE_API_PORT=$port-$((port + 1))
  check "two API containers" apps_up
  check "they admit as much as one" drill key_b replicas 2 600
  check "both answer questions" drill key_a answers groq 8 10
  check "smoke test" smoke
  export RAGFORGE_API_REPLICAS=1 RAGFORGE_API_PORT=$port
  check "back to one" apps_up
  check "it admits the whole limit" drill key_b replicas 1 600
}

drill_shutdown() {
  check "documents accepted" drill key_a load shutdown 60
  check "indexer stops cleanly while working" stops_cleanly indexer
  check "publisher stops cleanly" stops_cleanly publisher
  check "workers started" compose up -d --wait publisher indexer
  drill key_a slow-query >"$WORK/slow" 2>&1 &
  local pid=$!
  sleep 4
  # uvicorn finishes its requests, then ends itself with the signal it received (128 + 15).
  check "API stops cleanly with a query in flight" stops_cleanly api 143
  answered "the query in flight was answered" "$pid" "$WORK/slow"
  check "API started" apps_up
  check "no work was lost" drill key_a idle 180
  check "PostgreSQL and Qdrant agree" in_sync
}

drill_rollback() { # the previous application release on the next release's schema
  local version
  version=$(sql "SELECT version_num FROM alembic_version")
  sql "UPDATE alembic_version SET version_num = '20991231_9999'"
  check "application starts on a newer schema" apps_up --force-recreate --no-deps
  check "pipeline works on it" smoke
  sql "UPDATE alembic_version SET version_num = '$version'"
}

deploy_script() { # image: the real deploy.sh on the rehearsal's compose project
  COMPOSE_PATH_SEPARATOR=: COMPOSE_FILE=$FILES \
    COMPOSE_PROJECT_NAME=ragforge-rehearsal COMPOSE_PROGRESS=quiet \
    RAGFORGE_ALLOW_LOCAL_IMAGE=1 RAGFORGE_STATE_FILE="$WORK/deployed-image" \
    RAGFORGE_SMOKE_API_KEY=$(secret key_a) \
    RAGFORGE_SMOKE_METRICS_TOKEN=$(secret metrics_token) bash ./deploy.sh "$1"
}
running_image() { docker inspect -f '{{.Config.Image}}' "$(compose ps -q api)"; }
drill_release() {
  local broken=ragforge:rehearsal-broken
  check "a tag is refused" refused "deploy a digest" env RAGFORGE_SMOKE_API_KEY=x \
    RAGFORGE_SMOKE_METRICS_TOKEN=x bash ./deploy.sh ragforge:latest
  local backups version previous=${REHEARSAL_PREVIOUS_IMAGE:-}
  if [ -n "$previous" ]; then # a real rollback: the release before this one on this schema
    check "the previous release is deployed" deploy_script "$previous"
    check "it runs" test "$(running_image)" = "$previous"
  fi
  if command -v flock >/dev/null; then
    check "a second deployment at the same time is refused" refused "Another deployment" \
      flock "$WORK/deployed-image.lock" bash -c "$(declare -f deploy_script secret); \
        WORK=$WORK FILES=$FILES deploy_script $RAGFORGE_IMAGE"
  fi
  backups=$(restore list | wc -l)
  check "a release without a migration" deploy_script "$RAGFORGE_IMAGE"
  check "needs no backup" test "$(restore list | wc -l)" = "$backups"
  version=$(sql "SELECT version_num FROM alembic_version")
  sql "UPDATE alembic_version SET version_num = '20991231_9999'"
  check "back to a release older than the schema" deploy_script "$RAGFORGE_IMAGE"
  check "which leaves the schema alone" \
    test "$(sql "SELECT version_num FROM alembic_version")" = 20991231_9999
  sql "UPDATE alembic_version SET version_num = '$version'"
  check "schema of the previous release" migrate alembic downgrade 20261223_0008
  check "deploy.sh migrates, deploys and verifies" deploy_script "$RAGFORGE_IMAGE"
  check "after a backup" test "$(restore list | wc -l)" = $((backups + 1))
  check "roles after the migration" apply_roles
  printf 'FROM %s\nCMD ["false"]\n' "$RAGFORGE_IMAGE" | docker build -q -t "$broken" - >/dev/null
  check "a broken release is reported and undone" \
    refused "Returned to $RAGFORGE_IMAGE" deploy_script "$broken"
  check "the previous image is running" test "$(running_image)" = "$RAGFORGE_IMAGE"
  check "it is still recorded as deployed" \
    test "$(cat "$WORK/deployed-image")" = "$RAGFORGE_IMAGE"
  docker image rm "$broken" >/dev/null
}

DRILLS="privileges uploads llm budget alerts replicas qdrant_loss kafka_loss credentials interrupted_migration backup shutdown rollback release postgres_loss"

down() {
  [ -f "$WORK/secrets/qdrant_api_key" ] || create_secrets
  load_secrets
  compose --profile setup --profile ops --profile migrate --profile backup --profile restore down -v --remove-orphans
  rm -rf "$WORK"
}

run_drill() {
  echo "== Drill: $1"
  "drill_$1"
}

case "${1:-}" in
deploy)
  require_unused
  deploy
  ;;
drill)
  load_secrets
  shift
  for name in "$@"; do run_drill "$name"; done
  ;;
down) down ;;
all)
  require_unused
  trap down EXIT
  deploy
  [ "$FAILED" = 0 ] && for name in $DRILLS; do run_drill "$name"; done
  ;;
*)
  sed -n '2,15p' "$0"
  exit 2
  ;;
esac
[ "$1" = down ] || echo "== $PASSED passed, $FAILED failed"
[ "$FAILED" = 0 ]
