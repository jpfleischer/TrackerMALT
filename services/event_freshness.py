"""Keep saved-event warnings tied to each video's actual calibration and map grid."""
import os
from pathlib import Path
import rasterio
from fastapi import HTTPException
from services.calibration_grid import ortho_grid, matching_grid
from services.clickhouse import CH_DB, clickhouse_query, sql_escape
from services.jobs_store import list_jobs
from services.geometry_validation import geometry_input_snapshot

ORTHO_DIR = Path(os.getenv("ORTHO_DIR", "/mnt/orthos"))


def current_map_grids(intersection_id, approaches):
    response = clickhouse_query(f"""SELECT approach_id, ortho_path FROM {CH_DB}.intersections
        WHERE intersection_id = '{sql_escape(str(intersection_id))}'
        ORDER BY created_at DESC LIMIT 1 BY approach_id FORMAT JSON""")
    if not response.ok:
        raise HTTPException(502, "Could not verify event map grid")
    grids = {}
    for row in response.json().get("data", []):
        if row["approach_id"] not in approaches:
            continue
        try:
            path = Path(row["ortho_path"]).resolve()
            if ORTHO_DIR.resolve() not in path.parents:
                continue
            with rasterio.open(path) as dataset:
                grids[row["approach_id"]] = ortho_grid(dataset)
        except (OSError, ValueError, rasterio.errors.RasterioError):
            # Missing/unusable maps cannot verify saved ground coordinates.
            continue
    return grids



def mark_geometry_staleness(events, intersection_id, jobs):
    snapshots = {key: ((job.get("processing") or {}).get("braking") or {}).get("geometry")
                 for key, job in jobs.items()}
    snapshots = {key: value for key, value in snapshots.items() if value}
    if not snapshots:
        return  # Legacy results retain the existing timestamp-based warning.
    response = clickhouse_query(f"""SELECT intersection_id, approach_id,
        stopbar_points_m, divider_points_m, crs
        FROM {CH_DB}.geometry_metadata
        WHERE intersection_id = '{sql_escape(str(intersection_id))}'
        ORDER BY created_at DESC LIMIT 1 BY approach_id FORMAT JSON""")
    if not response.ok:
        raise HTTPException(502, "Could not verify event geometry")
    current = {}
    for row in response.json().get("data", []):
        try:
            current[row["approach_id"]] = geometry_input_snapshot(row["stopbar_points_m"], row["divider_points_m"], row.get("crs"))
        except (KeyError, TypeError, ValueError, RuntimeError):
            continue
    for event in events:
        key = (event["approach_id"], event["video"])
        used = snapshots.get(key)
        if used is not None and (jobs[key]["status"] != "done" or used != current.get(event["approach_id"])):
            event["needs_recalculation"] = True


def mark_calibration_staleness(events, intersection_id):
    if not events:
        return
    scope = {(event["approach_id"], event["video"]) for event in events}
    jobs = {}
    for job in list_jobs():
        if str(job.get("intersection_id")) != str(intersection_id):
            continue
        digest = job.get("content_sha256")
        video = (digest[:16] + "__" if digest else "") + job["filename"]
        key = (job.get("approach_id"), video)
        if key in scope and (key not in jobs or job.get("updated_at", "") > jobs[key].get("updated_at", "")):
            jobs[key] = job
    mark_geometry_staleness(events, intersection_id, jobs)
    # Historical events without a saved mapping cannot be tied to a profile
    # reliably. Preserve their existing geometry warning rather than guessing.
    known = {key: job for key, job in jobs.items()
             if (job.get("calibration") or {}).get("h_values")
             and (job["calibration"].get("tag"))}
    if not known:
        return
    response = clickhouse_query(f"""SELECT approach_id, tag, h_values
        FROM {CH_DB}.homography_metadata
        WHERE intersection_id = '{sql_escape(str(intersection_id))}'
        ORDER BY created_at DESC LIMIT 1 BY approach_id, tag FORMAT JSON""")
    if not response.ok:
        raise HTTPException(502, "Could not verify event calibration")
    current = {(row["approach_id"], row["tag"]): row["h_values"]
               for row in response.json().get("data", [])}
    grid_fields = ("ortho_size", "transform", "unit_scale", "crs")
    grid_approaches = {key[0] for key, job in known.items()
                       if all(field in job["calibration"] for field in grid_fields)}
    grids = current_map_grids(intersection_id, grid_approaches) if grid_approaches else {}
    for event in events:
        job = known.get((event["approach_id"], event["video"]))
        if job is None:
            continue
        calibration = job["calibration"]
        stale = (job["status"] != "done" or
                 current.get((event["approach_id"], calibration["tag"])) != calibration["h_values"])
        if all(field in calibration for field in grid_fields):
            saved_grid = {"size": calibration["ortho_size"], "transform": calibration["transform"],
                          "unit_scale": calibration["unit_scale"], "crs": calibration["crs"]}
            grid = grids.get(event["approach_id"])
            stale = stale or grid is None or not matching_grid(saved_grid, grid)
        event["needs_recalculation"] = bool(event.get("needs_recalculation") or stale)
