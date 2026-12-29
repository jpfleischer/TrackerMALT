"""Recorded-footage coverage for the monitor page."""

from fastapi import APIRouter

from services.footage_coverage import footage_inventory


router = APIRouter(tags=["monitor"])


@router.get("/api/monitor/footage")
def list_footage_coverage():
    return footage_inventory()
