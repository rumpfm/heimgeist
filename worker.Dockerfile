# The worker image: Heimgeist's trainer for a rented GPU machine (see backend/src/heimgeist/remote/worker.py).
# Built and published to ghcr.io/<owner>/heimgeist-worker:<version> by .github/workflows/worker-image.yml.
#
#   docker build -f worker.Dockerfile -t heimgeist-worker .
#
# The machine mounts the network volume at /workspace and passes HEIMGEIST_* variables; the entry point trains one
# bundle and ends. PyTorch comes from uv.lock with its CUDA libraries, so the base image needs no CUDA of its own,
# only an NVIDIA driver on the machine that supports CUDA 13.

FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv
ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /opt/heimgeist
# dependencies first: they change rarely, so this layer is reused between versions
COPY README.md ./
COPY backend/pyproject.toml backend/uv.lock backend/.python-version backend/
RUN cd backend && uv sync --frozen --no-dev --no-install-project
COPY backend/src backend/src
RUN cd backend && uv sync --frozen --no-dev

ENV PATH="/opt/venv/bin:$PATH" HEIMGEIST_ROOT=/workspace HEIMGEIST_PORT=8000
EXPOSE 8000
ENTRYPOINT ["heimgeist", "worker"]
