# ==============================================================================
# Multi-Stage Dockerfile for American Options AI Lab
# ==============================================================================
# Targets:
#   - base: Common dependencies
#   - production: Optimized for serving (small image)
#   - training: Full ML stack with GPU support
#   - development: Jupyter + dev tools
# ==============================================================================

# ------------------------------------------------------------------------------
# Stage 1: Base Image
# ------------------------------------------------------------------------------
FROM python:3.10-slim AS base

LABEL maintainer="Sara <sara@example.com>"
LABEL description="American Options AI Lab"

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    wget \
    git \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd -m -s /bin/bash ailab && \
    mkdir -p /app /app/models /app/logs /app/outputs && \
    chown -R ailab:ailab /app

WORKDIR /app

# Copy requirements first (for better caching)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Install the package
RUN pip install -e .

# ------------------------------------------------------------------------------
# Stage 2: Production Image (Optimized for serving)
# ------------------------------------------------------------------------------
FROM base AS production

# Remove development dependencies to reduce image size
RUN pip uninstall -y jupyter ipython pytest || true

# Switch to non-root user
USER ailab

# Expose ports
EXPOSE 8000 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/ || exit 1

# Default command (overridden by docker-compose)
CMD ["uvicorn", "dashboard.backend.api:app", "--host", "0.0.0.0", "--port", "8000"]

# ------------------------------------------------------------------------------
# Stage 3: Training Image (Full ML stack)
# ------------------------------------------------------------------------------
FROM base AS training

# Install additional training dependencies
RUN pip install --no-cache-dir \
    jupyter \
    ipython \
    pytest \
    pytest-cov \
    black \
    flake8 \
    mypy

USER ailab

EXPOSE 8000 8888

CMD ["python", "-c", "print('Training worker ready')"]

# ------------------------------------------------------------------------------
# Stage 4: Development Image (Jupyter + dev tools)
# ------------------------------------------------------------------------------
FROM base AS development

# Install development tools
RUN pip install --no-cache-dir \
    jupyterlab \
    ipython \
    pytest \
    pytest-cov \
    black \
    flake8 \
    mypy \
    ipywidgets \
    jupyterlab-git

# Create jupyter user
RUN useradd -m -s /bin/bash jovyan && \
    chown -R jovyan:jovyan /app

USER jovyan

EXPOSE 8888

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser"]