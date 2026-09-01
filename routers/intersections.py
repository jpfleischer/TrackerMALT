import json
import re
import uuid
from pathlib import Path

import aiofiles
import rasterio
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from services.clickhouse import clickhouse_query

router = APIRouter(prefix="/api/intersections", tags=["intersections"])


@router.get("")
async def list_intersections():
    pass


@router.get("/{intersection_id}")
async def get_intersection(intersection_id: str):
    pass


@router.post("")
async def create_intersection(
    intersection_id: str = Form(...),
    name: str = Form(...),
    approach_id: str = Form("toward_cam_main"),
    ortho_file: UploadFile = File(...),
):
    pass


@router.get("/{intersection_id}/ortho")
async def download_intersection_ortho(intersection_id: str):
    pass