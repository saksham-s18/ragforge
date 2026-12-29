#!/usr/bin/env bash
# Deploys one image on a Docker host: check configuration, migrate, start, verify; return
# to the previous image if the new one does not start or fails the smoke test.
#
#   export RAGFORGE_ENV_FILE=./production.env RAGFORGE_SECRETS=./secrets
#   export RAGFORGE_SMOKE_API_KEY=rfk_... RAGFORGE_SMOKE_METRICS_TOKEN=...
#   bash deploy/deploy.sh registry.example/ragforge@sha256:...
#
# Relative paths above are relative to deploy/. The schema is never downgraded: every
# migration keeps the previous release working (docs/deployment.md), so going back only
# means starting the previous image.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

image=${1:?usage: deploy.sh IMAGE@sha256:DIGEST}
if [[ $image != *@sha256:* && -z ${RAGFORGE_ALLOW_LOCAL_IMAGE:-} ]]; then
  echo "Refusing '$image': deploy a digest (name@sha256:...), a tag can change." >&2
  exit 2
fi
: "${RAGFORGE_SMOKE_API_KEY:?key of the smoke-test tenant}" "${RAGFORGE_SMOKE_METRICS_TOKEN:?}"
export RAGFORGE_IMAGE=$image COMPOSE_FILE=${COMPOSE_FILE:-compose.production.yml}
state=${RAGFORGE_STATE_FILE:-.deployed-image}

# Two deployments at once would each take the other's image for the previous one.
if command -v flock >/dev/null; then
  exec 9>"$state.lock"
  flock -n 9 || { echo "Another deployment is running." >&2; exit 3; }
else
  echo "Without 'flock' nothing prevents a second deployment at the same time." >&2
fi
previous=$(cat "$state" 2>/dev/null || true)

start() { docker compose up -d --wait --wait-timeout 180 api publisher indexer; }
verify() {
  docker compose run --rm -T -e RAGFORGE_SMOKE_API_KEY -e RAGFORGE_SMOKE_METRICS_TOKEN \
    ops python - http://api:8000 <smoke_test.py
}

echo "== Configuration"
for role in api publisher indexer; do
  docker compose run --rm -T ops ragforge config check --role "$role"
done
schema() { docker compose run --rm -T migrate alembic current "$@" 2>&1; }
if schema --check-heads >/dev/null; then
  echo "== The schema is current"
elif revision=$(schema || true) && grep -q "Can't locate revision" <<<"$revision"; then
  # Going back to an earlier release: it runs on the newer schema and cannot migrate it.
  echo "== The schema is newer than this image: it stays as it is"
else
  # With compose.backup.yml in COMPOSE_FILE: a schema change is the moment a backup is needed.
  if docker compose --profile backup config --services | grep -x backup >/dev/null; then
    echo "== Backup before the migration"
    docker compose run --rm -T backup create
  fi
  echo "== Migration (the previous release keeps serving)"
  docker compose run --rm -T migrate
fi
echo "== Start"
if start && echo "== Verification" && verify; then
  printf '%s\n' "$image" >"$state"
  echo "Deployed $image (before: ${previous:-nothing})"
  exit 0
fi
docker compose logs --tail 40 api publisher indexer >&2 || true
if [[ -z $previous ]]; then
  echo "FAILED, and there is no previous image to return to." >&2
  exit 1
fi
echo "FAILED. Returning to $previous" >&2
export RAGFORGE_IMAGE=$previous
start && verify && echo "Returned to $previous. Not deployed: $image" >&2
exit 1
