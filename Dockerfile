# syntax=docker/dockerfile:1
# One image, four roles: the command selects the API, the outbox publisher, the indexing
# worker or the one-shot migration. Base images are pinned by digest.

FROM ghcr.io/astral-sh/uv:0.11.32@sha256:df4cae8f3a96d175e2e5f992e597550000edbe78fdc2594d5cd8de1a217f504c AS uv

FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS build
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

FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
RUN groupadd --system --gid 10001 ragforge \
 && useradd --system --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin ragforge \
 # Nothing is installed at runtime; removing pip removes its (vendored) attack surface.
 && python -m pip uninstall --yes pip
WORKDIR /app
COPY --from=build /app/.venv ./.venv
COPY --from=build /models /models
COPY alembic.ini ./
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
