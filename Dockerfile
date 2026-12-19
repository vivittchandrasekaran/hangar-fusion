# HANGAR-FUSION web app + simulator. Build for the host architecture of the deployment target:
#   docker build --platform linux/amd64 -t hangar-fusion .
#   docker run -p 8000:8000 -v hf-data:/data hangar-fusion
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libgomp1 libglib2.0-0 curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN python scripts/make_test_objects.py \
 && useradd --create-home --uid 10001 hf \
 && mkdir -p /data && chown -R hf:hf /data /app/data/test_objects

USER hf
# Persistent job storage (mount a volume / persistent disk here). Nothing in /data is deleted
# before HF_RETENTION_HOURS (default 168 h > the 120 h judging window).
ENV DATA_DIR=/data \
    PORT=8000 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT}/api/health" || exit 1
# one worker: the mission queue lives in this process
CMD ["sh", "-c", "exec uvicorn webapp.app:app --host 0.0.0.0 --port ${PORT} --workers 1 --timeout-keep-alive 30"]
