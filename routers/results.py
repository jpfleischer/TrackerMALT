import io
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from services.clickhouse import clickhouse_query, CH_DB

router = APIRouter(tags=["results"])


@router.get("/check/{video_name}")
async def check_video(video_name: str):
    # ... full check_video body from api.py
    pass


@router.get("/download/csv/{job_id}")
async def download_csv(job_id: str):
    # ... full download_csv body from api.py
    pass


@router.get("/download/csv/by-name/{video_name}")
async def download_csv_by_name(video_name: str):
    # ... full download_csv_by_name body from api.py
    pass