# TrackerMALT

TrackerMALT analyzes traffic-camera recordings to track vehicles, estimate their motion on a calibrated intersection map, and identify candidate braking events. The website supports intersection setup, video processing, trajectory review, event playback, and data export.

## Source layout

- `api.py`, `routers/`, and `static/`: FastAPI website and browser interface.
- `app.py`, `trackers/`, and `tracking_motion.py`: video tracking and motion-quality checks.
- `braking/`: braking-event analysis based on mapped vehicle trajectories.
- `services/`: calibration, persistent job state, publication, and database integrations.
- `tests/`: regression checks for the application.
- `requirements-api.txt`, `requirements-worker.txt`, and Dockerfiles: separate API and processing environments.

The application uses ClickHouse for trajectory and event data and RabbitMQ to queue processing jobs. Runtime configuration is supplied through environment variables. Site-specific operational instructions and research evidence can be kept in ignored local files such as `README.local.md` and `logs/`.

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
