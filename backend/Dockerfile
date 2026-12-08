###############################################################################
# Backend Dockerfile — Multi-stage build
#
# Builds the FastAPI backend (also used by the pipeline service).
# The entire project root is copied because backend/, shared/, vision/, and
# main.py cross-import each other.
#
# Build context: project root (.)
# Usage:  docker build -f backend/Dockerfile -t retail-backend .
###############################################################################

# ─── Stage 1: Builder ────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# System dependencies required by OpenCV and general C-extension builds
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        libgl1-mesa-glx \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        curl && \
    rm -rf /var/lib/apt/lists/*

# Copy all requirement files and install Python dependencies in one layer
COPY backend/requirements.txt  /build/requirements-backend.txt
COPY vision/requirements.txt   /build/requirements-vision.txt
COPY dashboard/requirements.txt /build/requirements-dashboard.txt

# Merge requirements, deduplicate, and install
RUN cat /build/requirements-backend.txt \
        /build/requirements-vision.txt \
        /build/requirements-dashboard.txt \
    | sort -u > /build/requirements-all.txt && \
    pip install --no-cache-dir --prefix=/install -r /build/requirements-all.txt && \
    pip install --no-cache-dir --prefix=/install mlflow redis psycopg2-binary

# ─── Stage 2: Runtime ────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

LABEL maintainer="Retail Intelligence Team"
LABEL description="FastAPI backend for Vision-Based Retail Intelligence System"

WORKDIR /app

# Runtime system dependencies for OpenCV
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgl1-mesa-glx \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        curl && \
    rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder
COPY --from=builder /install /usr/local

# Copy application source code (entire project root)
COPY backend/    /app/backend/
COPY shared/     /app/shared/
COPY vision/     /app/vision/
COPY main.py     /app/main.py

# Copy model weights if they exist (these are also mounted as volumes at runtime)
COPY models/     /app/models/

# Create directories that the app expects
RUN mkdir -p /app/taken_items /app/mlruns

# Non-root user for security
RUN groupadd -r appuser && useradd -r -g appuser -d /app -s /sbin/nologin appuser && \
    chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Health check
HEALTHCHECK --interval=15s --timeout=10s --start-period=30s --retries=5 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "backend.api:app", "--host", "0.0.0.0", "--port", "8000"]
