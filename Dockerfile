# syntax=docker/dockerfile:1.7
#
# CPU image with the model baked in:
#   * hermetic: no runtime download from huggingface.co (no network egress, no rate limits,
#     no surprise upstream changes); the pinned revision is part of the immutable artifact
#   * fast, predictable cold start for autoscaling
#
#   docker build -t embedding-api .
#   docker run --rm -p 8000:8000 embedding-api

ARG PYTHON_IMAGE=python:3.12-slim-trixie

# ---------------------------------------------------------------- dependencies (cached layer)
FROM ${PYTHON_IMAGE} AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra cpu --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra cpu --no-editable

# ---------------------------------------------------------------- model weights (cached layer)
FROM builder AS model
ARG MODEL_ID=intfloat/multilingual-e5-large
ARG MODEL_REVISION=3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3
ENV HF_HOME=/models
RUN /app/.venv/bin/python -c "from huggingface_hub import snapshot_download; \
snapshot_download('${MODEL_ID}', revision='${MODEL_REVISION}', \
allow_patterns=['*.json', 'model.safetensors', 'sentencepiece.bpe.model', 'tokenizer*'])"

# ---------------------------------------------------------------- runtime
FROM ${PYTHON_IMAGE} AS runtime
RUN useradd --create-home --uid 10001 app
COPY --from=builder /app/.venv /app/.venv
COPY --from=model --chown=app:app /models /models
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models \
    HF_HUB_OFFLINE=1 \
    EMBED_DEVICE=cpu
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health/ready').status != 200)"
CMD ["embedding-api"]
