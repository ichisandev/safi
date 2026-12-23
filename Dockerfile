FROM python:3.12-slim

WORKDIR /app

# libatomic1: Playwright's Node driver (CDP client for the Lightpanda sidecar).
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY setup.py ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . playwright

COPY main.py ./
COPY services ./services
COPY routers ./routers
COPY utils ./utils
COPY memory ./memory

ENV ENABLE_BROWSER=1
ENV LIGHTPANDA_CDP=ws://lightpanda:9222
# Memory DB; mount a volume at /data to persist it.
ENV MEMORY_DB_PATH=/data/safi_memory.db
VOLUME ["/data"]

CMD ["python3", "main.py"]
