# CPU-only Linux image for running dakghar and its tests.
#
# Useful on machines where the native PyTorch build is unavailable or old, such as
# Intel Macs, and as the reference environment for CI.
#
#   docker build -t dakghar .
#   docker run --rm -v dakghar-hf:/root/.cache/huggingface dakghar            # tests
#   docker run --rm -v dakghar-hf:/root/.cache/huggingface dakghar \
#       python -m dakghar.engine "The post office opens at"

FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /usr/local/bin/uv

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

# Dependencies first, so code changes do not reinstall them. Versions come from uv.lock;
# torch is taken from PyTorch's CPU index to avoid pulling the CUDA libraries.
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-hashes --no-emit-project --group dev -o /tmp/requirements.txt \
    && uv pip install --torch-backend cpu -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

COPY . .
RUN uv pip install --no-deps -e .

CMD ["pytest", "-q"]
