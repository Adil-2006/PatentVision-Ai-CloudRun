# PatentVision AI – FastAPI AI Backend for Google Cloud Run
# Listens on ${PORT:-8080} as required by Google Cloud Run.
# u2netp ONNX weights (4.6 MB) are pre-baked at build time for fast cold starts and offline reliability.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    NUMBA_DISABLE_JIT=1 \
    OMP_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /tmp/build
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Run as non-root UID 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    REMBG_HOME=/home/user/.rembg \
    U2NET_HOME=/home/user/.rembg

WORKDIR /home/user/app

# Pre-bake u2netp weights (4.6 MB) into U2NET_HOME so Cloud Run cold starts need no runtime download.
RUN python -c "import rembg; rembg.new_session('u2netp')"

COPY --chown=user:user backend/app ./app
COPY --chown=user:user backend/alembic ./alembic
COPY --chown=user:user backend/alembic.ini ./alembic.ini

RUN mkdir -p /home/user/app/storage

# Single worker process with bounded thread concurrency (PV_MAX_CONCURRENT_JOBS) and in-process rate limiter.
# --timeout-keep-alive 65 outlasts Google Cloud Load Balancer idle-connection timeouts.
EXPOSE 8080
CMD ["sh", "-c", "python -c \"from app.core.config import get_settings; from app.core.database import normalize_url; u = normalize_url(get_settings().database_url); print('DB target:', u.split('@')[-1] if '@' in u else u)\" && (alembic upgrade head || echo 'WARNING: Alembic migration failed, continuing startup...') && uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080} --timeout-keep-alive 65"]
