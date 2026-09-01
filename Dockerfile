FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /usr/src/app

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    ca-certificates \
    libexpat1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    fastapi \
    "uvicorn[standard]" \
    python-multipart \
    aiofiles \
    requests \
    rasterio \
    numpy \
    pika \
    python-dotenv \
    opencv-python-headless

COPY api.py .
COPY routers ./routers
COPY services ./services
COPY static ./static

RUN mkdir -p \
    /mnt/video_pipeline \
    /mnt/orthos \
    /mnt/crops \
    /mnt/calibration \
    /mnt/results

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]