"""Explicit camera assignments for videos whose raw rows have no approach column."""
from services.clickhouse import CH_DB, clickhouse_query


def initialize():
    response = clickhouse_query(f"""
        CREATE TABLE IF NOT EXISTS {CH_DB}.video_approaches (
            intersection_id String, video String, approach_id String,
            assigned_at DateTime64(6) DEFAULT now64(6)
        ) ENGINE = MergeTree ORDER BY (intersection_id, video, assigned_at)
    """)
    response.raise_for_status()
