# GPU image for local testing (Docker Desktop, WSL2 backend) and RunPod Serverless.
# torch cu130 wheels bundle the CUDA runtime, so a slim Python base is enough;
# the host only needs an NVIDIA driver >= 580.
#   docker build -t clearshot-pipeline pipeline/
#   docker run --rm --gpus all clearshot-pipeline
FROM python:3.11-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies first so code edits don't invalidate the torch layer.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra cuda --no-install-project

COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra cuda

# Replace with the RunPod handler once the pipeline runs end to end.
CMD ["clearshot", "env"]
