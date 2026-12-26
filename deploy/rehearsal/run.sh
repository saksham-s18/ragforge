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
export RAGFORGE_LLM_KEY_NAME=OPENAI_API_KEY RAGFORGE_API_PORT=${RAGFORGE_API_PORT:-18080}
# The API has the memory of production: the upload drills check what fits into it.
export RAGFORGE_INDEXERS=1 RAGFORGE_API_MEMORY=1g RAGFORGE_INDEXER_MEMORY=450m
export RAGFORGE_PUBLISHER_MEMORY=160m RAGFORGE_OPS_MEMORY=512m

compose() {
  docker compose -p ragforge-rehearsal -f compose.production.yml -f rehearsal/compose.yml \
    --progress quiet "$@"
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
  mkdir -p "$WORK/secrets"
  local name
  for name in pg_admin_password qdrant_api_key kafka_password llm_api_key metrics_token \
    app_password migrator_password; do
    put_secret "$name" "$(random)"
  done
  write_database_urls
}
write_database_urls() {
  put_secret database_url "postgresql://ragforge_app:$(secret app_password)@postgres:5432/ragforge"
  put_secret migrator_database_url \
    "postgresql://ragforge_migrator:$(secret migrator_password)@postgres:5432/ragforge"
}

psql_admin() { compose exec -T postgres psql -X -q -U postgres -v ON_ERROR_STOP=1 "$@"; }
sql() { psql_admin -At -d ragforge -c "$1"; }
apply_roles() { # database
  psql_admin -d "${1:-ragforge}" -v app_password="$(secret app_password)" \
    -v migrator_password="$(secret migrator_password)" -f /roles.sql
}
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
  check "backup" compose exec -T postgres sh -c \
    'pg_dump -U postgres -Fc -f /backup/ragforge.dump ragforge && ls -l /backup/ragforge.dump'
  local before
  before=$(sql "SELECT count(*) FROM documents")
  check "documents written after the backup" drill key_a load after 0
  check "they are indexed" drill key_a idle 60
  check "applications stopped" compose stop api publisher indexer
  destroy postgres pgdata
  check "PostgreSQL lost with all its data; empty instance started" compose up -d --wait postgres
  check "roles recreated" apply_roles
  check "backup restored" compose exec -T postgres \
    pg_restore -U postgres --exit-on-error -d ragforge /backup/ragforge.dump
  check "grants reapplied" apply_roles
  check "schema is current" migrate
  check "document count matches the backup" test "$(sql "SELECT count(*) FROM documents")" = "$before"
  check "applications started" apps_up
  check "vectors newer than the backup removed" ops ragforge reconcile --all --repair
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
  COMPOSE_PATH_SEPARATOR=: COMPOSE_FILE=compose.production.yml:rehearsal/compose.yml \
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
  check "deploy.sh deploys and verifies" deploy_script "$RAGFORGE_IMAGE"
  printf 'FROM %s\nCMD ["false"]\n' "$RAGFORGE_IMAGE" | docker build -q -t "$broken" - >/dev/null
  check "a broken release is reported and undone" \
    refused "Returned to $RAGFORGE_IMAGE" deploy_script "$broken"
  check "the previous image is running" test "$(running_image)" = "$RAGFORGE_IMAGE"
  check "it is still recorded as deployed" \
    test "$(cat "$WORK/deployed-image")" = "$RAGFORGE_IMAGE"
  docker image rm "$broken" >/dev/null
}

DRILLS="privileges uploads qdrant_loss kafka_loss credentials interrupted_migration shutdown rollback release postgres_loss"

down() {
  [ -f "$WORK/secrets/qdrant_api_key" ] || create_secrets
  load_secrets
  compose --profile setup --profile ops --profile migrate down -v --remove-orphans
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
