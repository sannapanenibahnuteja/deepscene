FROM python:3.12-slim-bookworm AS api

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    STORAGE_ROOT=/data/storage \
    MODEL_CACHE_DIR=/data/models \
    HF_HOME=/data/models/hub

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 deepscene \
    && useradd --uid 10001 --gid deepscene --create-home deepscene
WORKDIR /app
COPY requirements-base.txt ./
RUN python -m pip install --no-cache-dir -r requirements-base.txt
COPY --chown=10001:10001 . .
RUN mkdir -p /data/storage /data/models /data/beat \
    && chown -R 10001:10001 /data
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2", "--no-proxy-headers"]

FROM api AS worker
USER root
ARG PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN python -m pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0 --index-url ${PYTORCH_INDEX_URL} \
    && python -m pip install --no-cache-dir -r requirements-ai.txt
USER 10001:10001
CMD ["celery", "-A", "app.workers.celery_app:celery_app", "worker", "--loglevel=INFO", "--pool=prefork", "--concurrency=1", "-Q", "generation"]
