#!/usr/bin/env bash
# Publicly trusted certificates: the rehearsal has a CA of its own and proves nothing about them.
# Every client of the images (asyncpg, Qdrant, Kafka, libpq of the backups) must accept them with
# the CAs of the image, and refuse certificates that expired, belong to another host or come from an
# unknown CA. Needs the Internet; opens TLS connections to public web servers and sends no data.
#
#   bash deploy/rehearsal/public_tls.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export MSYS_NO_PATHCONV=1

image=${RAGFORGE_IMAGE:-ragforge:rehearsal}
backup=${RAGFORGE_BACKUP_IMAGE:-ragforge-backup:rehearsal}
# libpq offers the protocol "postgresql" (ALPN); most web servers then hang up before they show a
# certificate. This one does not.
good=${PUBLIC_TLS_HOST:-badssl.com}
bad=(expired.badssl.com wrong.host.badssl.com self-signed.badssl.com untrusted-root.badssl.com)
network=ragforge-rehearsal-tls
here=$(pwd -W 2>/dev/null || pwd)
# The settings of a real deployment that uses the system CAs, without any service.
in_image() {
  docker run --rm --network "$1" --read-only --cap-drop ALL -v "$here/public_tls.py:/public_tls.py:ro" \
    -e RAGFORGE_ENV=development "$image" python /public_tls.py "${@:2}"
}

[ -z "$(docker network ls -q --filter "name=^$network\$")" ] || {
  echo "the network $network exists already; is another run active?"
  exit 1
}
docker network create "$network" >/dev/null
relay=
cleanup() {
  [ -z "$relay" ] || docker rm -fv "$relay" >/dev/null
  docker network rm "$network" >/dev/null
}
trap cleanup EXIT

port=5433 targets=() aliases=()
for host in "$good" "${bad[@]}"; do
  address=$(docker run --rm "$image" python -c \
    'import socket, sys; print(socket.gethostbyname(sys.argv[1]))' "$host")
  targets+=("$port=$address") aliases+=(--network-alias "$host")
  port=$((port + 1))
done
relay=$(docker run -d --network "$network" "${aliases[@]}" --read-only --cap-drop ALL \
  -v "$here/public_tls.py:/public_tls.py:ro" -e RAGFORGE_ENV=development \
  "$image" python /public_tls.py relay "${targets[@]}")
sleep 3

libpq() { # host, port
  local out
  out=$(docker run --rm --network "$network" --read-only --cap-drop ALL --entrypoint psql "$backup" \
    "host=$1 port=$2 user=nobody dbname=none sslmode=verify-full sslrootcert=/etc/ssl/certs/ca-certificates.crt connect_timeout=15" \
    -c "SELECT 1" 2>&1) && { echo "connected to a web server"; return 1; }
  case $out in
  *"certificate verify failed"* | *"does not match host name"*) echo "refused: ${out##*: }"; return 1 ;;
  *"received invalid response"* | *"server closed the connection"* | *"expected authentication request"*) echo "trusted (then no PostgreSQL)" ;;
  *) echo "$out"; return 1 ;;
  esac
}

failed=0
expect() { # trusted|refused, name, command...
  local wanted=$1 name=$2 out
  shift 2
  out=$("$@" 2>&1) || true
  out=$(tail -n1 <<<"$out")
  if [[ $out == "$wanted"* ]]; then
    echo "PASS  $name  [${out:0:110}]"
  else
    echo "FAIL  $name: expected '$wanted', got: ${out:0:300}"
    failed=$((failed + 1))
  fi
}
port=5433
for host in "$good" "${bad[@]}"; do
  wanted=refused
  [ "$host" != "$good" ] || wanted=trusted
  expect "$wanted" "asyncpg $host" in_image "$network" asyncpg "$host" "$port"
  expect "$wanted" "libpq   $host" libpq "$host" "$port"
  expect "$wanted" "qdrant  $host" in_image bridge qdrant "$host"
  expect "$wanted" "kafka   $host" in_image bridge kafka "$host"
  port=$((port + 1))
done
echo "== $failed failed"
[ "$failed" = 0 ]
