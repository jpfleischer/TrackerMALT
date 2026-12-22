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

Vehicle speeds and decelerations are estimates derived from video. Detection quality, visibility, camera calibration, and the motion calculation affect their accuracy. Review and independent reference measurements are needed to establish physical measurement accuracy.
