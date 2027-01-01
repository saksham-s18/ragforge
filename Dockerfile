# syntax=docker/dockerfile:1
# One image, four roles: the command selects the API, the outbox publisher, the indexing
# worker or the one-shot migration. Base images are pinned by digest.

FROM ghcr.io/astral-sh/uv:0.11.32@sha256:df4cae8f3a96d175e2e5f992e597550000edbe78fdc2594d5cd8de1a217f504c AS uv

FROM python:3.14-slim@sha256:6d1ef73b35eb9aa9e2e268517bc82e2e8ec7a74dbac397b46c70b020331084d0 AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Dependencies first: they change less often than the source.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable
# The embedding model is part of the release: no download at startup, no runtime
# dependency on a model hub, and every replica embeds with identical weights.
# RERANKER_MODEL (e.g. Xenova/ms-marco-MiniLM-L-6-v2, 80 MB) adds the model that
# RAGFORGE_RERANKER_PROVIDER=cross_encoder needs.
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ARG RERANKER_MODEL=
RUN .venv/bin/python -c "import sys; from fastembed import TextEmbedding; \
TextEmbedding(sys.argv[1], cache_dir='/models')" "$EMBEDDING_MODEL" \
 && if [ -n "$RERANKER_MODEL" ]; then .venv/bin/python -c "import sys; \
from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextCrossEncoder(sys.argv[1], cache_dir='/models')" "$RERANKER_MODEL"; fi \
 && chmod -R a+rX /models

FROM python:3.14-slim@sha256:6d1ef73b35eb9aa9e2e268517bc82e2e8ec7a74dbac397b46c70b020331084d0
RUN groupadd --system --gid 10001 ragforge \
 && useradd --system --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin ragforge \
 # Where compose.backup.yml mounts the volume with the time of the last backup. A new volume
 # takes over the owner of this directory.
 && install -d -o 10001 -g 10001 /status \
 # Nothing is installed at runtime; removing pip removes its (vendored) attack surface.
 && python -m pip uninstall --yes pip
# Everything that serving, indexing and migrating do not need: package management, users and
# login, mounting, shells and tools for people. These packages had most of the high findings for
# which Debian has no fix. What is left of them: docs/security.md, Image.
# Python modules without which nothing here fails go with the libraries they need. SQLite is one:
# the Qdrant client imports it for its local mode, so an empty module takes its place.
RUN set -eu; cd /usr/local/lib/python3.14 \
 && rm lib-dynload/_curses*.so lib-dynload/readline.*.so lib-dynload/_uuid.*.so \
    lib-dynload/_sqlite3.*.so lib-dynload/_dbm.*.so lib-dynload/_gdbm.*.so \
 && rm -r sqlite3/* \
 && echo 'def connect(*_, **__): raise RuntimeError("SQLite is not part of this image")' \
    >sqlite3/__init__.py \
 # The packages' scripts would prepare for a next installation; there is none.
 && rm /var/lib/dpkg/info/*.prerm /var/lib/dpkg/info/*.postrm /var/lib/dpkg/info/*.postinst \
 && dpkg --purge --no-triggers \
    --force-remove-essential --force-remove-protected --force-depends \
    apt sqv debian-archive-keyring libapt-pkg7.0 libseccomp2 \
    adduser passwd login login.defs libpam-runtime libpam-modules libpam-modules-bin libpam0g \
    libsemanage2 libsemanage-common libsepol2 libaudit1 libaudit-common libcap-ng0 libbsd0 \
    mount util-linux bsdutils libmount1 libblkid1 libsmartcols1 liblastlog2-2 libuuid1 \
    bash ncurses-bin ncurses-base libncursesw6 libtinfo6 libreadline8t64 readline-common \
    perl-base tar sed openssl openssl-provider-legacy gcc-14-base \
    libsqlite3-0 libdb5.3t64 libgdbm6t64 libacl1 libattr1 >/dev/null 2>&1 \
 && rm /usr/bin/cp /usr/bin/install /usr/bin/mv \
 # Belonged to the package openssl: how Python finds the system CA certificates.
 && mkdir /usr/lib/ssl && ln -s /etc/ssl/certs /usr/lib/ssl/certs \
 && ln -s /etc/ssl/certs/ca-certificates.crt /usr/lib/ssl/cert.pem
WORKDIR /app
COPY --from=build /app/.venv ./.venv
COPY --from=build /models /models
COPY alembic.ini ./
# Nothing above took away too much. The rehearsal has its own CA and would not notice that the
# system's certificates are missing.
RUN ["/app/.venv/bin/python", "-B", "-c", "import ssl; \
assert ssl.create_default_context().cert_store_stats()['x509_ca'] > 100, 'no system CAs'; \
import alembic.command, fastembed, ragforge.api.app, ragforge.cli, uuid, uvicorn; \
import ragforge.extraction.docx, ragforge.extraction.html, ragforge.extraction.pdf"]
ARG REVISION=unknown
LABEL org.opencontainers.image.title="ragforge" org.opencontainers.image.revision="$REVISION"
# Production by default: a container started without configuration refuses to run instead
# of serving an unauthenticated development API. MALLOC_ARENA_MAX: glibc otherwise keeps up
# to 8 heaps per CPU of the host, and the memory of large uploads stays in them.
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 \
    ORT_DISABLE_TELEMETRY=1 \
    MALLOC_ARENA_MAX=2 \
    RAGFORGE_ENV=production \
    RAGFORGE_EMBEDDING_PROVIDER=fastembed \
    RAGFORGE_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 \
    RAGFORGE_EMBEDDING_CACHE_DIR=/models
USER 10001:10001
EXPOSE 8000
STOPSIGNAL SIGTERM
# One process per container: request limits and metrics are per process, so scale by
# running more containers. --limit-concurrency answers 503 instead of queueing without
# bound. FORWARDED_ALLOW_IPS (uvicorn) names the proxies whose client address is trusted.
CMD ["uvicorn", "ragforge.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", \
     "--no-server-header", "--proxy-headers", "--limit-concurrency", "256", \
     "--timeout-keep-alive", "75", "--timeout-graceful-shutdown", "25"]
