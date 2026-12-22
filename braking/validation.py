"""Read-only workbook comparison: python3 -m braking.validation --help."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

from .chio import ClickHouseHTTP


def read_reference(path):
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as workbook:
        shared = []
        if "xl/sharedStrings.xml" in workbook.namelist():
            shared = ["".join(cell.itertext()) for cell in
                      ET.fromstring(workbook.read("xl/sharedStrings.xml")).findall("s:si", ns)]
        rows = ET.fromstring(workbook.read("xl/worksheets/sheet1.xml")).findall(".//s:row", ns)
        result = []
        for row in rows[1:]:
            values = {}
            for cell in row.findall("s:c", ns):
                value = cell.find("s:v", ns)
                text = value.text if value is not None else ""
                if cell.get("t") == "s":
                    text = shared[int(text)]
                elif cell.get("t") == "inlineStr":
                    text = "".join(cell.find("s:is", ns).itertext())
                values[cell.get("r").rstrip("0123456789")] = text
            if not values.get("A") and not values.get("B"):
                continue
            timestamp = dt.datetime.strptime(values["A"] + " " + values["B"], "%m/%d/%Y %H:%M:%S")
            severity = values["D"].strip().lower()
            if severity not in {"mild", "moderate", "severe"}:
                raise ValueError(f"Unknown reference severity at workbook row {row.get('r')}")
            result.append({"timestamp": timestamp, "severity": severity,
                           "reference_track_id": values.get("C"), "workbook_row": int(row.get("r"))})
    return result


def match_event_times(reference, events, tolerance_s=5.0):
    """Maximize pairs, then minimize total time error; identity is not established.

    On sorted timestamps an optimal absolute-distance assignment never needs
    crossing pairs. Dynamic programming avoids the old augmenting search
    moving an already-near match onto a farther event unnecessarily.
    """
    refs = sorted(range(len(reference)), key=lambda i: reference[i]["timestamp"])
    candidates = sorted((i for i, event in enumerate(events) if event.get("timestamp") is not None),
                        key=lambda i: events[i]["timestamp"])
    choices = [bytearray(len(candidates) + 1) for _ in range(len(refs) + 1)]
    previous = [(0, 0.)] * (len(candidates) + 1)
    for i, ref_index in enumerate(refs, 1):
        current = [(0, 0.)]
        for j, event_index in enumerate(candidates, 1):
            best, choice = previous[j], 1
            if current[j - 1] > best:
                best, choice = current[j - 1], 2
            delta = abs((reference[ref_index]["timestamp"] - events[event_index]["timestamp"]).total_seconds())
            paired = (previous[j - 1][0] + 1, previous[j - 1][1] - delta)
            if delta <= tolerance_s and paired > best:
                best, choice = paired, 3
            current.append(best)
            choices[i][j] = choice
        previous = current
    pairs = []
    i, j = len(refs), len(candidates)
    while i and j:
        choice = choices[i][j]
        if choice == 3:
            pairs.append((refs[i - 1], candidates[j - 1]))
            i -= 1
            j -= 1
        elif choice == 1:
            i -= 1
        else:
            j -= 1
    return sorted(pairs)


def compare_video(reference, events, *, start, end, tolerance_s=5.0):
    reference = [row for row in reference if start <= row["timestamp"] <= end]
    pairs = match_event_times(reference, events, tolerance_s)
    matched_reference = {i for i, _ in pairs}
    matched_events = {j for _, j in pairs}
    matches = []
    for i, j in pairs:
        matches.append({**reference[i], "detected_timestamp": events[j]["timestamp"],
                        "detected_track_id": events[j].get("track_id"),
                        "detected_severity": events[j]["severity"],
                        "difference_s": (events[j]["timestamp"] - reference[i]["timestamp"]).total_seconds()})
    return {"recording_start": start, "available_end": end, "reference_count": len(reference),
            "candidate_count": len(events), "timestamp_matches": len(pairs),
            "severity_matches": sum(reference[i]["severity"] == events[j]["severity"] for i, j in pairs),
            "precision_proxy": len(pairs) / len(events) if events else None,
            "recall_proxy": len(pairs) / len(reference) if reference else None,
            "f1_proxy": 2 * len(pairs) / (len(reference) + len(events)) if reference or events else None,
            "matches": matches,
            "unmatched_references": [row for i, row in enumerate(reference) if i not in matched_reference],
            "unmatched_candidates": [row for j, row in enumerate(events) if j not in matched_events]}


def comparison_timestamp(event, recording_start, anchor):
    """The cleaned workbook uses start time; retain centroid comparisons explicitly."""
    if anchor == "start":
        return recording_start + dt.timedelta(seconds=float(event["t_start"]))
    return dt.datetime.fromisoformat(str(event["event_ts"])) if event.get("event_ts") is not None else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--intersection", required=True, type=int, choices=range(256))
    parser.add_argument("--approach", required=True)
    parser.add_argument("--video", help="Exact stored video key, including its hash prefix")
    parser.add_argument("--replay", action="store_true", help="Evaluate current processing without writing events")
    parser.add_argument("--video-root", type=Path, help="Source-video directory, required for --replay")
    parser.add_argument("--tolerance-seconds", type=float, default=5.0)
    parser.add_argument("--time-anchor", choices=("start", "representative"), default="start",
                        help="Workbook times are braking starts; representative reproduces earlier comparisons")
    args = parser.parse_args()
    if args.tolerance_seconds < 0:
        parser.error("Timestamp tolerance must be nonnegative")
    if args.replay and args.video_root is None:
        parser.error("--replay requires --video-root for recording frame rate and dimensions")
    reference = read_reference(args.reference)
    ch = ClickHouseHTTP(host=os.getenv("CH_HOST", "clickhouse_server_auto"),
                       port=int(os.getenv("CH_PORT", "8123")), user=os.getenv("CH_USER", "default"),
                       password=os.getenv("CH_PASSWORD", ""), database=os.getenv("CH_DB", "trajectories"),
                       timeout=120)
    params = {"intersection": args.intersection, "approach": args.approach}
    video_clause = ""
    if args.video:
        params["video"] = args.video
        video_clause = "AND raw.video = {video:String}"
    response = ch._post_sql(f"""SELECT raw.video,
        max(toUnixTimestamp64Milli(timestamp) - toInt64(round(secs * 1000))) recording_start_ms,
        max(timestamp) available_end
        FROM {ch.db}.raw raw
        INNER JOIN (SELECT video, argMax(approach_id, assigned_at) approach_id
                    FROM {ch.db}.video_approaches WHERE intersection_id = toString({{intersection:UInt8}})
                    GROUP BY video) assignments ON raw.video = assignments.video
        WHERE raw.intersection_id = {{intersection:UInt8}} AND assignments.approach_id = {{approach:String}}
        {video_clause} GROUP BY raw.video ORDER BY recording_start_ms FORMAT JSONEachRow""",
        params=params, timeout=120)
    inventory = [json.loads(line) for line in response.text.splitlines() if line]
    if not inventory:
        parser.error("No stored videos match the selected intersection, approach, and video")
    response = ch._post_sql(f"""SELECT video, track_id, event_ts, t_start, severity
        FROM {ch.db}.braking_events WHERE intersection_id = {{event_intersection:String}}
        AND approach_id = {{approach:String}} FORMAT JSONEachRow""",
        params={"event_intersection": str(args.intersection), "approach": args.approach}, timeout=120)
    events = [json.loads(line) for line in response.text.splitlines() if line]
    reports = []
    for video in inventory:
        start = dt.datetime.utcfromtimestamp(video["recording_start_ms"] / 1000.)
        end = dt.datetime.fromisoformat(video["available_end"])
        candidates = [{**event, "timestamp": comparison_timestamp(event, start, args.time_anchor)}
                      for event in events if event["video"] == video["video"]]
        saved = compare_video(reference, candidates, start=start, end=end, tolerance_s=args.tolerance_seconds)
        if args.replay:
            import cv2
            from .runner import detect
            filename = Path(video["video"].split("__", 1)[-1]).name
            sources = list(args.video_root.rglob(filename))
            if len(sources) != 1:
                raise RuntimeError(f"Expected one source video for {filename}, found {len(sources)}")
            cap = cv2.VideoCapture(str(sources[0]))
            fps = cap.get(cv2.CAP_PROP_FPS)
            width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            if min(fps, width, height) <= 0:
                raise RuntimeError(f"Cannot read source-video metadata for {filename}")
            generated = detect(ch, video=video["video"], intersection_id=str(args.intersection),
                               approach_id=args.approach, fps=fps, frame_width=width, frame_height=height)
            candidates = [{"timestamp": comparison_timestamp(
                               {"event_ts": event.event_ts, "t_start": event.t_start}, start, args.time_anchor),
                           "track_id": event.track_id, "severity": event.severity} for event in generated]
        report = compare_video(reference, candidates, start=start, end=end, tolerance_s=args.tolerance_seconds)
        print(f"Compared {video['video']}: {report['timestamp_matches']}/{report['reference_count']} "
              f"timestamp matches, {report['candidate_count']} candidates", file=sys.stderr, flush=True)
        reports.append({"video": video["video"], **report, "saved_candidate_count": saved["candidate_count"],
                        "saved_timestamp_matches": saved["timestamp_matches"], "saved_severity_matches": saved["severity_matches"]})
    covered = sum(any(report["recording_start"] <= row["timestamp"] <= report["available_end"]
                      for report in reports) for row in reference)
    print(json.dumps({"note": "Recording-clock timestamp comparison; pairing does not certify vehicle identity or physical accuracy.",
                      "time_anchor": args.time_anchor,
                      "reference_total": len(reference), "covered_references": covered,
                      "references_outside_available_intervals": len(reference) - covered,
                      "videos": reports}, default=str, indent=2))


if __name__ == "__main__":
    main()
