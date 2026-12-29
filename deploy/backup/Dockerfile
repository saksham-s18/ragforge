# Encrypted PostgreSQL backups: pg_dump and pg_restore of the server's major version, and age.
# Used by ../compose.backup.yml. The packages are the newest of this Alpine release at build time:
# rebuild it with every RAGForge release.
FROM alpine:3.24@sha256:f59abe656b692d901e184be3445e084786602108599d2a51d229c0f5a48c71bf
RUN apk upgrade --no-cache && apk add --no-cache age bash postgresql16-client
COPY backup.sh /usr/local/bin/backup
# A new volume takes over the owner of this directory.
RUN install -d -o 10001 -g 10001 /status
USER 10001:10001
ENTRYPOINT ["bash", "/usr/local/bin/backup"]
