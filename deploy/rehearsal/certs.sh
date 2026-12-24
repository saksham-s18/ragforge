#!/bin/sh
# Private CA and one server certificate per service, for the rehearsal only.
# /ca holds the public CA certificate (mounted into clients); /tls holds the keys.
set -eu
cd /tls
[ -s /ca/ca.pem ] && exit 0
openssl req -x509 -newkey rsa:2048 -nodes -days 30 -subj "/CN=ragforge rehearsal CA" \
  -addext "keyUsage=critical,keyCertSign,cRLSign" -keyout ca.key -out ca.pem 2>/dev/null
issue() { # name uid
  mkdir -p "$1"
  openssl req -newkey rsa:2048 -nodes -subj "/CN=$1" -keyout "$1/key.pem" -out "$1/req.pem" 2>/dev/null
  printf 'subjectAltName=DNS:%s,DNS:localhost\nextendedKeyUsage=serverAuth\n' "$1" >"$1/ext"
  openssl x509 -req -days 30 -in "$1/req.pem" -CA ca.pem -CAkey ca.key -CAcreateserial \
    -extfile "$1/ext" -out "$1/cert.pem" 2>/dev/null
  cat "$1/key.pem" "$1/cert.pem" >"$1/keystore.pem"
  chown -R "$2:$2" "$1"
  chmod 600 "$1/key.pem" "$1/keystore.pem"
}
issue postgres 70
issue qdrant 0
issue kafka 1000
chmod 600 ca.key
cp ca.pem /ca/ca.pem
chmod 644 /ca/ca.pem
