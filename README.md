``` {bash}
deactivate
rm -rf venv
python3.12 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

# Commands

## Startup
```{bash}
docker network inspect clickhouse >/dev/null 2>&1 || docker network create clickhouse

docker start clickhouse_server_auto 2>/dev/null || true

docker rm -f rabbitmq ultra-video-pipeline-1 ultra-video-pipeline-api 2>/dev/null || true

docker run -d \
  --network clickhouse \
  --name rabbitmq \
  -p 5672:5672 \
  -p 15672:15672 \
  rabbitmq:3-management

docker build -t ultra-video-pipeline .
docker build -t ultra-video-pipeline-api .

docker run -d \
  --network clickhouse \
  --name ultra-video-pipeline-1 \
  --env-file .env \
  -v /data:/mnt \
  -v /data/video_pipeline:/mnt/video_pipeline \
  -e USE_AI_TS=1 \
  -e CH_ENABLED=1 \
  -e IN_QUEUE=video_filename2 \
  -e LOG_QUEUE=logs \
  -e MODEL=yolo11l.pt \
  -e TRACKER=/usr/src/app/trackers/botsort_traffic.yaml \
  -e IMGSZ=960 \
  -e CONF=0.35 \
  -e IOU=0.50 \
  -e CLASSES=2,3,5,7 \
  -e OUT_DIR=/mnt/video_pipeline/tracking_ultra \
  -e DEVICE=0 \
  ultra-video-pipeline \
  python3 /usr/src/app/app.py

docker run -d \
  --network clickhouse \
  --name ultra-video-pipeline-api \
  --env-file .env \
  -v /data/video_pipeline:/mnt/video_pipeline \
  -p 8000:8000 \
  ultra-video-pipeline-api

docker ps
```

## Cancel
```
docker rm -f ultra-video-pipeline-api ultra-video-pipeline-1 rabbitmq 2>/dev/null || true
```

