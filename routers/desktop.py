"""Website-side downloads in the existing desktop tool's formats."""
import datetime as dt
import json
import tempfile
import zipfile
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from starlette.background import BackgroundTask
from services.clickhouse import CH_DB, clickhouse_query, sql_escape
from services.jobs_store import list_jobs
from services.desktop_compat import desktop_geometry_record
from services.calibration_grid import ortho_grid
from services.event_freshness import mark_calibration_staleness
from routers.tracksviewer import video_approach_filter, get_processed_video
from routers.geometry import validate_identifier
import rasterio

router = APIRouter(prefix='/api/desktop', tags=['desktop compatibility'])
# ponytail: bound each archive to five million observations; select a video for larger datasets.
MAX_ROWS = 5_000_000


def query(sql, *, parquet=False):
    response = clickhouse_query(sql + (' FORMAT Parquet' if parquet else ' FORMAT JSON'), timeout=120)
    if not response.ok:
        raise HTTPException(502, 'Could not export desktop data: '+response.text[:300])
    return response.content if parquet else response.json().get('data',[])


def scope_jobs(intersection, approach, videos):
    rows = [job for job in list_jobs() if str(job.get('intersection_id')) == intersection
            and job.get('approach_id') == approach and
            ((job.get('content_sha256','')[:16]+'__' if job.get('content_sha256') else '')+job['filename']) in videos]
    if any(job['status'] != 'done' for job in rows):
        raise HTTPException(409, 'Wait for the selected recordings to finish processing before exporting')
    return {job['id']:job.get('updated_at') for job in rows}


@router.get('/video')
def download_desktop_video(video: str = Query(...)):
    response = get_processed_video(video)
    return FileResponse(response.path, media_type='video/mp4',
                        filename=Path(video).stem+'_track_smooth.mp4')


@router.get('/export')
def export_desktop(intersection_id: str = Query(...), approach_id: str = Query(...),
                   video: str | None = Query(None)):
    intersection_id = validate_identifier(intersection_id,'intersection ID')
    approach_id = validate_identifier(approach_id,'approach ID')
    intersection = sql_escape(intersection_id);approach = sql_escape(approach_id)
    where = f"intersection_id='{intersection}' " + video_approach_filter(intersection_id,approach_id)
    if video:
        where += f" AND video='{sql_escape(video)}'"
    inventory = query(f'SELECT video,count() AS n FROM {CH_DB}.raw WHERE {where} GROUP BY video')
    if not inventory:
        raise HTTPException(404,'No trajectories in the selected intersection, approach and video')
    if sum(row['n'] for row in inventory) > MAX_ROWS:
        raise HTTPException(413,'Select a single video to export this dataset')
    videos = {row['video'] for row in inventory}
    jobs_before = scope_jobs(intersection_id,approach_id,videos)
    mapping_checks = [{"video": name, "approach_id": approach_id} for name in sorted(videos)]
    mark_calibration_staleness(mapping_checks, intersection_id)
    if any(row.get("needs_recalculation") for row in mapping_checks):
        raise HTTPException(409, 'Calibration or map changed; review setup and recalculate braking before exporting')
    maps = query(f"""SELECT ortho_path FROM {CH_DB}.intersections
        WHERE intersection_id='{intersection}' AND approach_id='{approach}'
        ORDER BY created_at DESC LIMIT 1""")
    geometries = query(f"""SELECT * FROM {CH_DB}.geometry_metadata
        WHERE intersection_id='{intersection}' AND approach_id='{approach}'
        ORDER BY created_at DESC LIMIT 1""")
    if not maps or not geometries:
        raise HTTPException(409,'Save an orthophoto and geometry before exporting')
    path = Path(maps[0]['ortho_path'])
    if not path.is_file():
        raise HTTPException(409,'Registered orthophoto is unavailable')
    with rasterio.open(path) as dataset:
        geometry = desktop_geometry_record(geometries[0],ortho_grid(dataset))
    dates = query(f'SELECT DISTINCT toString(toDate(timestamp)) AS day FROM {CH_DB}.raw WHERE {where} ORDER BY day')
    keys = ','.join("'"+sql_escape(v)+"'" for v in sorted(videos))
    event_where = f"intersection_id='{intersection}' AND approach_id='{approach}' AND video IN ({keys})"
    stale = query(f"SELECT count() AS n FROM {CH_DB}.braking_events WHERE {event_where} AND created_at < toDateTime('{sql_escape(geometries[0]['created_at'])}')")
    if stale[0]['n']:
        raise HTTPException(409,'Geometry changed after these events were calculated; recalculate braking before exporting')
    output = tempfile.TemporaryFile()
    try:
        with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as archive:
            for row in dates:
                day = dt.date.fromisoformat(row['day']).isoformat()
                raw = query(f"""SELECT * EXCEPT(timestamp),toString(timestamp) AS timestamp
                    FROM {CH_DB}.raw WHERE {where} AND toDate(timestamp)='{day}'
                    ORDER BY video,track_id,frame
                    SETTINGS max_execution_time=120,max_result_rows={MAX_ROWS},result_overflow_mode='throw'""",parquet=True)
                archive.writestr('raw/part-'+day+'.parquet',raw)
            events = query(f"""SELECT * EXCEPT(event_ts,created_at),toString(event_ts) AS event_ts,toString(created_at) AS created_at
                FROM {CH_DB}.braking_events WHERE {event_where} ORDER BY video,track_id,t_start,t_end,created_at""",parquet=True)
            archive.writestr('braking_events/braking_events.parquet',events)
            base = query(f"""SELECT video,toString(fromUnixTimestamp64Milli(max(toUnixTimestamp64Milli(timestamp)-toInt64(round(secs*1000))))) AS ts_min
                FROM {CH_DB}.raw WHERE {where} GROUP BY video ORDER BY video""",parquet=True)
            archive.writestr('video_base_ts.parquet',base)
            archive.write(path,'ortho.tif')
            archive.writestr('geometry/stopbar_metadata.json',json.dumps(geometry,indent=2))
            profiles = query(f"""SELECT tag,h_values,note,created_at FROM {CH_DB}.homography_metadata
                WHERE intersection_id='{intersection}' AND approach_id='{approach}'
                ORDER BY created_at DESC LIMIT 1 BY tag""")
            archive.writestr('calibration/homographies.json',json.dumps(profiles,indent=2))
            archive.writestr('manifest.json',json.dumps({'intersection_id':intersection_id,'approach_id':approach_id,'videos':sorted(videos),'trajectory_rows':sum(row['n'] for row in inventory),'geometry_created_at':geometries[0]['created_at'],'exported_at':dt.datetime.now(dt.timezone.utc).isoformat()},indent=2))
            archive.writestr('videos/','')
            archive.writestr('README.txt',
                'Select this extracted folder in desktop Parquet mode, and open ortho.tif.\n'
                'Download matching desktop videos from the website and put them in videos/.\n'
                'Select videos/ as the desktop MP4 directory. Preserve the downloaded hash-prefixed filenames.\n'
                'Clock index ts_min is the recording origin, not the first vehicle detection.\n'
                'This is an offline snapshot. Export again after recalculation or deletion.\n'
                'Geometry JSON contains native GeoTIFF units; ground trajectories remain metres.\n'
                'For the desktop detector, set ORTHO_PATH to this ortho.tif so its unit conversion matches this dataset.\n'
                'Desktop CLI bare defaults differ from its documented workflow. Use the same explicit thresholds as the website when comparing.\n')
        if scope_jobs(intersection_id,approach_id,videos) != jobs_before:
            raise HTTPException(409,'Recordings changed during export; export again')
        mark_calibration_staleness(mapping_checks, intersection_id)
        if any(row.get("needs_recalculation") for row in mapping_checks):
            raise HTTPException(409, 'Calibration or map changed during export; recalculate braking and export again')
        output.seek(0)
        filename=f'desktop_{intersection_id}_{approach_id}.zip'
        return StreamingResponse(iter(lambda:output.read(1024*1024),b''),media_type='application/zip',
            headers={'Content-Disposition':f'attachment; filename="{filename}"'},background=BackgroundTask(output.close))
    except Exception:
        output.close()
        raise
