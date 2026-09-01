import os
import requests
from typing import Optional

CH_HOST     = os.getenv("CH_HOST",     "clickhouse_server_auto")
CH_PORT     = int(os.getenv("CH_PORT", "8123"))
CH_USER     = os.getenv("CH_USER",     "default")
CH_PASSWORD = os.getenv("CH_PASSWORD", "")
CH_DB       = os.getenv("CH_DB",       "trajectories")


def clickhouse_query(
    sql: str,
    database: Optional[str] = None,
    timeout: int = 60,
) -> requests.Response:
    return requests.post(
        f"http://{CH_HOST}:{CH_PORT}/",
        params={"database": database or CH_DB},
        data=sql.encode("utf-8"),
        auth=(CH_USER, CH_PASSWORD),
        timeout=timeout,
    )


def sql_escape(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace("'", "\\'")