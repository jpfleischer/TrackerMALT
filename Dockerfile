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
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-constraints.txt requirements-common.txt requirements-api.txt ./

RUN python -m pip install --no-cache-dir -r requirements-api.txt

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
