"""Verified tracking boxes for event overlays, separate from braking positions."""

import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import uuid


ALGORITHM = "smoothed_tracking_boxes_v1"


class BoxEvidenceWriter:
    def __init__(self, path, *, video, intersection_id, fps, frame_width, frame_height):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.temporary = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        self.header = {
            "schema": 1, "algorithm": ALGORITHM, "video": video,
            "intersection_id": str(intersection_id), "fps": float(fps),
            "frame_size": [int(frame_width), int(frame_height)],
        }
        self.binary = self.temporary.open("xb")
        self.compressed = gzip.GzipFile(fileobj=self.binary, mode="wb", mtime=0)
        self.stream = io.TextIOWrapper(self.compressed, encoding="utf-8")
        self.stream.write(json.dumps(self.header, separators=(",", ":")) + "\n")
        self.last_frame = -1
        self.observations = 0
        self.complete = False

    def record(self, frame, track_ids, boxes):
        if self.complete or frame <= self.last_frame or len(track_ids) != len(boxes):
            raise ValueError("Tracking box observations are not sequential and aligned")
        self.last_frame = frame
        rows = []
        seen = set()
        width, height = self.header["frame_size"]
        for track_id, box in zip(track_ids, boxes):
            track_id = int(track_id)
            values = [float(value) for value in box]
            x1, y1, x2, y2 = values
            if (track_id in seen or not all(math.isfinite(value) for value in values)
                    or not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height):
                raise ValueError("Invalid tracking box")
            seen.add(track_id)
            rows.append([track_id, *values])
        self.observations += len(rows)
        self.stream.write(json.dumps([int(frame), rows], separators=(",", ":")) + "\n")

    def finish(self):
        if self.complete:
            raise ValueError("Tracking box evidence was already completed")
        self.stream.write(json.dumps({"complete": True, "observations": self.observations}) + "\n")
        self.stream.close()
        self.binary.close()
        with self.temporary.open("rb") as source:
            os.fsync(source.fileno())
        digest = hashlib.sha256(self.temporary.read_bytes()).hexdigest()
        os.replace(self.temporary, self.path)
        self.complete = True
        return {"path": str(self.path), "sha256": digest,
                "algorithm": ALGORITHM, "observations": self.observations}

    def abort(self):
        if not self.complete:
            self.stream.close()
            self.binary.close()
            self.temporary.unlink(missing_ok=True)


def load_event_boxes(reference, *, video, intersection_id, fps, frame_width, frame_height, wanted):
    """Read only requested (track ID, frame) boxes after validating full evidence."""
    path = Path(reference["path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != reference["sha256"]:
        raise ValueError("Tracking box evidence has changed since tracking")
    expected = {
        "schema": 1, "algorithm": ALGORITHM, "video": video,
        "intersection_id": str(intersection_id), "fps": float(fps),
        "frame_size": [int(frame_width), int(frame_height)],
    }
    found = {}
    count = 0
    last_frame = -1
    with gzip.open(path, "rt", encoding="utf-8") as source:
        if json.loads(next(source)) != expected:
            raise ValueError("Tracking box evidence does not match this recording")
        complete = None
        for line in source:
            row = json.loads(line)
            if isinstance(row, dict):
                complete = row
                break
            frame, boxes = row
            if type(frame) is not int or frame <= last_frame:
                raise ValueError("Invalid tracking box frame order")
            last_frame = frame
            seen = set()
            for entry in boxes:
                track_id, x1, y1, x2, y2 = entry
                if (type(track_id) is not int or track_id in seen
                        or not all(isinstance(value, (int, float)) and math.isfinite(value)
                                   for value in (x1, y1, x2, y2))
                        or not 0 <= x1 < x2 <= frame_width or not 0 <= y1 < y2 <= frame_height):
                    raise ValueError("Invalid tracking box observation")
                seen.add(track_id)
                if (track_id, frame) in wanted:
                    found[(track_id, frame)] = [x1, y1, x2, y2]
            count += len(boxes)
        if complete != {"complete": True, "observations": count} or next(source, None) is not None:
            raise ValueError("Incomplete tracking box evidence")
    return found
