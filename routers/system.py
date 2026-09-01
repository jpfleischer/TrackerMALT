from fastapi import APIRouter
from fastapi.responses import JSONResponse

from services.rabbitmq import get_rabbitmq_channel, RBBT_IP
from services.clickhouse import CH_HOST

router = APIRouter(tags=["system"])


@router.get("/health")
async def health():
    connection = None
    channel = None
    try:
        connection, channel = get_rabbitmq_channel()
        return {
            "status": "healthy",
            "rabbitmq": "connected",
            "clickhouse": CH_HOST,
        }
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "rabbitmq": "unavailable",
                "error": str(exc),
            },
        )
    finally:
        try:
            if channel and channel.is_open:
                channel.close()
        except Exception:
            pass
        try:
            if connection and connection.is_open:
                connection.close()
        except Exception:
            pass