#!/usr/bin/env bash
# Encrypted backups of the RAGForge database. Runs in the image of ./Dockerfile:
#
#   compose() { docker compose -f compose.production.yml -f compose.backup.yml "$@"; }
#   compose run --rm backup create           dump, encrypt, check, record, delete old ones
#   compose run --rm backup list             backups, oldest first
#   compose run --rm restore verify FILE     decrypt FILE and read all of it
#   compose run --rm -e RAGFORGE_BACKUP_SHA256=... restore restore FILE
#                                            restore FILE into an EMPTY database, if it has the
#                                            checksum that 'create' printed
#                                            (-e RAGFORGE_BACKUP_DATABASE=NAME: into another one)
#
# Backups are encrypted for a public key (age). This host cannot read them: the private key
# is needed only by 'restore' and is kept somewhere else (docs/operations.md, Backup).
#
# Encryption hides a backup but does not prove where it comes from: whoever can write to the
# storage and knows the public key can put another one there. The checksum that 'create' prints
# does prove it, if it is kept somewhere else than the backups. So 'restore' needs it. If it is
# lost and you trust the storage: -e RAGFORGE_BACKUP_UNVERIFIED=yes restores without.
#
#   /run/secrets/DATABASE_URL     create: the role ragforge_backup, restore: ragforge_migrator
#   /run/secrets/BACKUP_KEY       create: public key (age1...), restore: private key
#   /backups                      the files
#   /private                      restore: a copy that others cannot change, deleted afterwards
#   /status/last                  "time size name" of the last success; the API reports its age
set -euo pipefail
umask 077
cd /backups

die() {
  echo "backup: $*" >&2
  exit 1
}
decoded() { printf '%b' "$(printf '%s' "$1" | sed 's/\\/\\\\/g; s/%/\\x/g')"; }
connection() { # the URL as libpq variables: an argument would show the password in 'ps'
  url=$(cat /run/secrets/DATABASE_URL)
  case $url in postgres*://*:*@*/*) ;; *) die "the secret DATABASE_URL is not a PostgreSQL URL" ;; esac
  url=${url#*://}
  user=${url%@*} server=${url##*@}
  host=${server%%/*} database=${server#*/}
  PGUSER=$(decoded "${user%%:*}") PGPASSWORD=$(decoded "${user#*:}")
  PGHOST=${host%%:*} PGPORT=5432 PGDATABASE=${RAGFORGE_BACKUP_DATABASE:-${database%%\?*}}
  case $host in *:*) PGPORT=${host##*:} ;; esac
  PGSSLMODE=${RAGFORGE_DATABASE_SSL_MODE:-verify-full}
  # The system CAs by path: libpq refuses the name "system" with verify-ca, which RAGForge accepts.
  PGSSLROOTCERT=${RAGFORGE_DATABASE_SSL_ROOT_CERT:-/etc/ssl/certs/ca-certificates.crt}
  PGOPTIONS='-c client_min_messages=error'
  export PGUSER PGPASSWORD PGHOST PGPORT PGDATABASE PGSSLMODE PGSSLROOTCERT PGOPTIONS
}
backups() { # names, oldest first; only files that this script wrote
  find . -maxdepth 1 -type f -name 'ragforge-????????T??????Z.dump.age' | sed 's|^\./||' | sort
}
decrypt() { age --decrypt --identity /run/secrets/BACKUP_KEY "$1"; }
checksum() { # of the standard input
  sha256sum | cut -d' ' -f1
}
genuine() { # copies the file to $copy; if a checksum is given, the copy has it
  copy=/private/$1
  trap 'rm -f "$copy"' EXIT
  # Everything afterwards reads the copy: the file could be exchanged after the check.
  cp "$1" "$copy" || die "$1 cannot be copied; is there space for it on the disk of Docker?"
  sum=$(checksum <"$copy")
  if [ -z "${RAGFORGE_BACKUP_SHA256:-}" ]; then
    echo "$1 has the checksum $sum; compare it with the one that 'create' printed" >&2
  elif [ "$sum" != "$RAGFORGE_BACKUP_SHA256" ]; then
    die "$1 is not the backup with this checksum; it has $sum"
  fi
}
known() { # a name from 'list', not a path
  [ -n "${1:-}" ] || die "which file? See 'list'"
  backups | grep -xF "$1" >/dev/null || die "there is no backup $1"
}

create() {
  keep=${RAGFORGE_BACKUP_KEEP:-14}
  case $keep in '' | *[!0-9]* | 0) die "RAGFORGE_BACKUP_KEEP must be a number above 0" ;; esac
  key=$(cat /run/secrets/BACKUP_KEY)
  case $key in age1*) ;; *) die "BACKUP_KEY must be the PUBLIC key (age1...)" ;; esac
  connection
  started=$(date +%s)
  name=ragforge-$(date -u +%Y%m%dT%H%M%SZ).dump.age
  trap 'rm -f "$name.partial"' EXIT
  # The checksum of what was written, not of what the storage returns.
  sum=$(pg_dump --format=custom --no-owner --no-privileges |
    age --encrypt --recipient "$key" | tee "$name.partial" | checksum)
  [[ $sum =~ ^[0-9a-f]{64}$ ]] || die "the checksum could not be calculated"
  sync "$name.partial"
  mv "$name.partial" "$name"
  trap - EXIT
  size=$(stat -c %s "$name")
  # Only now is it a success. Written in one step, so that nobody reads half of it.
  printf '%s %s %s\n' "$started" "$size" "$name" >/status/last.new
  chmod 644 /status/last.new
  mv /status/last.new /status/last
  backups | head -n "-$keep" | while read -r old; do
    rm -f "$old"
    echo "deleted $old (keeping $keep)"
  done
  echo "created $name: $size bytes in $(($(date +%s) - started)) s, sha256 $sum"
}

verify() {
  known "${1:-}"
  genuine "$1"
  # Reads to the end: age authenticates every block, pg_restore parses every row.
  objects=$(decrypt "$copy" | pg_restore --file=- | grep -c '^COPY public[.].* FROM stdin;$') || die "$1 cannot be read"
  echo "$1 is intact: data of $objects tables"
}

restore() {
  known "${1:-}"
  if [ -z "${RAGFORGE_BACKUP_SHA256:-}" ] && [ "${RAGFORGE_BACKUP_UNVERIFIED:-}" != yes ]; then
    die "restore needs RAGFORGE_BACKUP_SHA256, the checksum that 'create' printed; see docs/operations.md, Restore"
  fi
  genuine "$1"
  connection
  tables=$(psql -XAtq -v ON_ERROR_STOP=1 -c \
    "SELECT count(*) FROM pg_class WHERE relnamespace = 'public'::regnamespace AND relkind = 'r'")
  [ "$tables" = 0 ] || die "the database has $tables tables; restore only into an empty one"
  started=$(date +%s)
  # One transaction: a restore that fails leaves the database empty.
  decrypt "$copy" | pg_restore --no-owner --no-privileges --single-transaction --exit-on-error \
    --dbname="$PGDATABASE"
  psql -XAtq -v ON_ERROR_STOP=1 -c ANALYZE
  echo "restored $1 in $(($(date +%s) - started)) s. Next: roles.sql, then the migration"
}

command=${1:-}
[ $# = 0 ] || shift
case $command in
create | verify | restore) "$command" "$@" ;;
list) backups | while read -r name; do echo "$name $(stat -c %s "$name")"; done ;;
*)
  sed -n '2,12p' "$0"
  exit 2
  ;;
esac
