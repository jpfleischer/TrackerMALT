# TrackerMALT

TrackerMALT analyzes traffic-camera recordings to track vehicles, estimate their motion on a calibrated intersection map, and identify candidate braking events. The website supports intersection setup, video processing, trajectory review, event playback, and data export.

## Source layout

- `api.py`, `routers/`, and `static/`: FastAPI website and browser interface.
- `app.py`, `trackers/`, `tracking_motion.py`, and `feature_tracking/`: vehicle tracking, motion-quality checks and calibrated feature recovery.
- `braking/`: braking-event analysis based on mapped vehicle trajectories.
- `services/`: calibration, persistent job state, publication, and database integrations.
- `tests/`: regression checks for the application.
- `requirements-api.txt`, `requirements-worker.txt`, and Dockerfiles: separate API and processing environments.

The application uses ClickHouse for trajectory and event data and RabbitMQ to queue processing jobs. Runtime configuration is supplied through environment variables. Site-specific operational instructions and research evidence can be kept in ignored local files such as `README.local.md` and `logs/`.

## Feature-based braking measurements

Full tracking jobs can use YOLO11l segmentation and offline CoTracker3 to estimate road positions from visible vehicle features throughout partial occlusion. GPU recovery uses FP16 mixed-precision inference and jointly tracks compatible nearby vehicles at shared query frames; individual tracking is used whenever the shared measurements are incomplete. The tracker reuses the original segmentation results before BoT-SORT associates the detections. The worker preserves the original box observations and saves calibrated feature measurements with the completed job; braking recalculation reuses those measurements when the calibration matches. Unavailable feature positions break the feature trajectory, and windows without sufficient geometric evidence use the original observations. The trajectory viewer and raw export continue to expose the original observations for review.

The worker uses the verified large segmentation and scaled offline point-tracking checkpoints, downloaded into `TRACK_FEATURE_MODEL_DIR` when unavailable. Docker Compose enables feature recovery by default (`TRACKERMALT_FEATURE_RECOVERY=0` selects the original tracking pipeline). Feature recovery adds GPU processing time and can require substantial GPU memory. Compose runs one worker on GPU 0 by default; start with `docker compose --profile multi-gpu up -d` on a two-GPU host to use a second worker on GPU 1. The host GPU IDs are configurable through `TRACKERMALT_GPU_ID` and `TRACKERMALT_SECOND_GPU_ID`. On a two-GPU host, `docker compose --profile dual-gpu up -d api rabbitmq worker-dual` instead gives both GPUs to one worker, with detection on GPU 0 and background feature recovery on GPU 1. When switching modes, stop the idle `worker` and `worker-secondary` services before starting `worker-dual`, or stop `worker-dual` before starting the separate workers. Full recordings run one at a time in dual-GPU mode. The CPU thread count for feature processing is configurable through `TRACKERMALT_FEATURE_CPU_THREADS` (default 8 per worker). In the Upload page, **Reprocess tracking** runs the current tracking pipeline for a completed recording; **Recalculate braking** reuses its saved measurements.

## Database setup

The application connects to a ClickHouse instance on the external Docker network
`clickhouse`. For a new installation, set `CH_USER`, `CH_PASSWORD`, and `CH_DB`
in the local `.env` file, and start the database before the application:

```sh
docker network inspect clickhouse >/dev/null 2>&1 || docker network create clickhouse
docker compose -f compose.clickhouse.yaml up -d
```

The database uses a persistent volume and automatically loads the checked-in
[diagnostic log retention configuration](config/clickhouse/diagnostic-retention.xml).
CPU profiler traces expire after seven days. Server metrics, asynchronous metrics,
text logs and query performance metrics expire after 30 days. The policy does not
set an expiry for `system.query_log` or any application data tables.

For an existing external ClickHouse instance, its administrator should install
the same XML file in the server's `config.d` directory and apply equivalent
`ALTER TABLE ... MODIFY TTL` statements to existing system log tables. Adding a
configuration file alone does not remove previously accumulated log data. Review
and apply the policy only to the five diagnostic tables named in the XML file.
See [ClickHouse TTL documentation](https://clickhouse.com/docs/concepts/features/operations/delete/ttl)
for managing existing data. The standalone database Compose project is intended
for fresh installations; do not start another database over an existing deployment.

Vehicle speeds and decelerations are estimates derived from video. Detection quality, visibility, camera calibration, and the motion calculation affect their accuracy. Review and independent reference measurements are needed to establish physical measurement accuracy.
