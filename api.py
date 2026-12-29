#!/usr/bin/env python3

import logging
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from services.trajectory_compression import TrajectoryGZipMiddleware


from routers import (
    calibration,
    geometry,
    geotiff,
    intersections,
    jobs,
    overview,
    system,
    tracksviewer,
    desktop,
    footage,
)
from routers.jobs import JOBS, JOBS_LOCK, log_queue_listener


logging.basicConfig(level=logging.INFO)

LOG = logging.getLogger("trackermalt-api")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
PAGES_DIR = STATIC_DIR / "pages"


app = FastAPI(
    title="TrackerMALT API",
    version="1.0.0",
)


app.add_middleware(TrajectoryGZipMiddleware, minimum_size=1000, compresslevel=1)


if STATIC_DIR.is_dir():
    app.mount(
        "/static",
        StaticFiles(directory=str(STATIC_DIR)),
        name="static",
    )


app.include_router(system.router)
app.include_router(jobs.router)
app.include_router(geotiff.router)
app.include_router(intersections.router)
app.include_router(overview.router)
app.include_router(geometry.router)
app.include_router(calibration.router)
app.include_router(tracksviewer.router)
app.include_router(desktop.router)
app.include_router(footage.router)


def serve_page(filename: str) -> FileResponse:
    path = PAGES_DIR / filename

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Page not found: {filename}",
        )

    return FileResponse(
        path,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.on_event("startup")
async def startup_event():
    from services.video_approaches import initialize as initialize_video_approaches
    initialize_video_approaches()
    LOG.info("Starting TrackerMALT API")

    listener = threading.Thread(
        target=log_queue_listener,
        args=(JOBS, JOBS_LOCK),
        daemon=True,
        name="rabbitmq-log-listener",
    )

    listener.start()

    LOG.info("RabbitMQ log listener started")


@app.get("/")
async def root():
    return serve_page("home.html")


@app.get("/analysis")
async def analysis_page():
    return serve_page("analysis.html")


@app.get("/calibration-page")
async def calibration_page():
    return serve_page("calibration.html")


@app.get("/crop-page")
async def crop_page():
    return serve_page("crop.html")


@app.get("/geotiff-page")
async def geotiff_page():
    return serve_page("geotiff.html")


@app.get("/geometry-page")
async def geometry_page():
    return serve_page("geometry.html")


@app.get("/intersections-page")
async def intersections_page():
    return serve_page("intersections.html")


@app.get("/intersection-management")
async def intersection_management_page():
    return serve_page("intersection-management.html")


@app.get("/jobs-results-page")
async def jobs_results_page():
    return RedirectResponse(url="/analysis#jobs", status_code=307)


@app.get("/system-page")
async def system_page():
    return serve_page("system.html")


@app.get("/footage-monitor")
async def footage_monitor_page():
    return serve_page("footage.html")


@app.get("/tracksviewer-page")
async def tracksviewer_page():
    return serve_page("tracksviewer.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
    )
