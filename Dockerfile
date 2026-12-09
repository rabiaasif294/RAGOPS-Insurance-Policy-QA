
# syntax=docker/dockerfile:1

FROM python:3.12-slim

# Python runtime configuration
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    HF_HOME=/home/app/.cache/huggingface

WORKDIR /app

# Install required system libraries
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency definitions
COPY requirements.txt .

# Install CPU-only PyTorch
RUN python -m pip install --upgrade pip \
    && python -m pip install \
        --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        torch

# Install the remaining project dependencies
RUN python -m pip install \
    --no-cache-dir \
    -r requirements.txt

# Create a non-root application user
RUN groupadd --gid 10001 app \
    && useradd \
        --uid 10001 \
        --gid app \
        --create-home \
        --shell /usr/sbin/nologin \
        app \
    && mkdir -p /home/app/.cache/huggingface \
    && chown -R app:app /home/app

# Copy application source code only
COPY config/ ./config/
COPY src/ ./src/

# Run application as non-root
USER app

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
