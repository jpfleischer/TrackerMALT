from __future__ import annotations
from typing import List

import numpy as np
import json
import logging
import uuid
from services.event_publication import event_write_lock

from .chio import ClickHouseHTTP
from .detect import BrakingEvent


def ensure_braking_events_schema(ch: ClickHouseHTTP) -> None:
    db = ch.db
    sql = f"""
    CREATE TABLE IF NOT EXISTS {db}.braking_events
    (
        intersection_id String,
        approach_id     String,
        video           String,
        track_id        UInt32,
        class           String,

        t_start         Float64,
        t_end           Float64,

        r_start         Float64,
        r_end           Float64,

        v_start         Float64,
        v_end           Float64,
        dv              Float64,

        a_min           Float64,
        avg_decel       Float64,
        severity        String,

        event_ts        Nullable(DateTime64(3)),
        trajectory_snapshot String DEFAULT '',
        created_at      DateTime DEFAULT now()
    )
    ENGINE = MergeTree
    ORDER BY (intersection_id, approach_id, video, track_id, t_start)
    """
    ch._post_sql(sql, use_db=False)
    ch._post_sql(f"ALTER TABLE {db}.braking_events ADD COLUMN IF NOT EXISTS trajectory_snapshot String DEFAULT ''", use_db=False)


def _dt64ms_to_str(dt64) -> str:
    # "2026-01-02T23:45:40.123" -> "2026-01-02 23:45:40.123"
    s = np.datetime_as_string(dt64, unit="ms")
    return s.replace("T", " ")


def event_rows(events):
    lines = []
    for ev in events:
        row = {
            "intersection_id": ev.intersection_id,
            "approach_id": ev.approach_id,
            "video": ev.video,
            "track_id": int(ev.track_id),
            "class": ev.cls,
            "t_start": float(ev.t_start),
            "t_end": float(ev.t_end),
            "r_start": float(ev.r_start),
            "r_end": float(ev.r_end),
            "v_start": float(ev.v_start),
            "v_end": float(ev.v_end),
            "dv": float(ev.dv),
            "a_min": float(ev.a_min),
            "avg_decel": float(ev.avg_decel),
            "severity": ev.severity,
            # Nullable(DateTime64(3)) accepts string or null in JSONEachRow
            "event_ts": None if ev.event_ts is None else _dt64ms_to_str(ev.event_ts),
            "trajectory_snapshot": ev.trajectory_snapshot,
        }
        lines.append(json.dumps(row, separators=(",", ":"), allow_nan=False))

    return lines


def insert_braking_events(ch: ClickHouseHTTP, events: List[BrakingEvent], chunk_size: int = 5000) -> None:
    lines = event_rows(events)
    for i in range(0, len(lines), chunk_size):
        ch._post_sql(f"INSERT INTO {ch.db}.braking_events SETTINGS async_insert=0 FORMAT JSONEachRow\n"
                     + "\n".join(lines[i:i + chunk_size]) + "\n", use_db=False)


def replace_braking_events(ch, events, *, intersection_id, approach_id, video, should_cancel=None):
    # Serialize/validate every event before touching saved data.
    for event in events:
        if (event.intersection_id, event.approach_id, event.video) != (intersection_id, approach_id, video):
            raise ValueError("Braking result does not match its video/intersection/approach")
    lines = event_rows(events)
    params = dict(intersection_id=intersection_id, approach_id=approach_id, video=video)
    scope = "intersection_id={intersection_id:String} AND approach_id={approach_id:String} AND video={video:String}"
    table = f"{ch.db}.braking_events"
    stage = f"{ch.db}.braking_events_stage_{uuid.uuid4().hex}"
    # ponytail: copy the small event table under one shared lock; use video
    # partitions if measured publication size/lock time becomes a bottleneck.
    with event_write_lock():
        if should_cancel:
            should_cancel()
        ch._post_sql(f"CREATE TABLE {stage} AS {table}", use_db=False)
        try:
            ch._post_sql(f"INSERT INTO {stage} SELECT * FROM {table} WHERE NOT ({scope}) SETTINGS async_insert=0",
                         params=params, use_db=False, timeout=180)
            for i in range(0, len(lines), 5000):
                ch._post_sql(f"INSERT INTO {stage} SETTINGS async_insert=0 FORMAT JSONEachRow\n"
                             + "\n".join(lines[i:i + 5000]) + "\n", use_db=False)
            if should_cancel:
                should_cancel()
            # Atomic metadata operation: readers see one completed snapshot.
            # Never retry EXCHANGE: a lost response may already mean success.
            ch._post_sql(f"EXCHANGE TABLES {table} AND {stage}", use_db=False, timeout=180)
        finally:
            try:
                ch._post_sql(f"DROP TABLE IF EXISTS {stage}", use_db=False)
            except Exception:
                logging.getLogger("braking").exception("Could not remove staging table %s", stage)
