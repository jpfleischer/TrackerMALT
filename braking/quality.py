"""Load completed image-motion evidence and guard affected braking candidates."""
import json
import math
import os
from collections import defaultdict
from pathlib import Path


def jump_protection_enabled():
    value = os.getenv('BRAKING_REJECT_BOX_JUMPS', 'false').strip().lower()
    if value not in {'true', 'false'}:
        raise ValueError('BRAKING_REJECT_BOX_JUMPS must be true or false')
    return value == 'true'


def _integer(value, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError('Invalid frame counter in motion-quality evidence')
    return value


def jump_intervals(records, fps):
    """A gap is a review trigger, not proof of false braking. Require image-supported shift."""
    intervals = defaultdict(list)
    for row in records:
        status = row.get('status')
        if status != 'suspected_box_jump':
            continue
        end = _integer(row['frame'])
        track_id = _integer(row['track_id'])
        if not math.isclose(float(row['seconds']), end/fps, abs_tol=1e-6, rel_tol=0):
            raise ValueError('Motion-quality clock disagrees with source frames')
        width = _integer(row['lag_frames'], 1)
        if width > end:
            raise ValueError('Motion-quality interval starts before the recording')
        intervals[track_id].append(((end-width)/fps, end/fps))
    return {tid: merge_intervals(spans) for tid, spans in intervals.items()}


def merge_intervals(spans):
    merged = []
    for start,end in sorted(spans):
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end < start:
            raise ValueError('Invalid unreliable-motion interval')
        if merged and start <= merged[-1][1] + 1e-6:
            merged[-1] = (merged[-1][0], max(end,merged[-1][1]))
        else:
            merged.append((start,end))
    return merged


def _read_evidence_row(line):
    try:
        row = json.loads(line)
    except (TypeError, ValueError) as exc:
        raise ValueError('Tracking-quality evidence is empty, incomplete or invalid') from exc
    if not isinstance(row, dict):
        raise ValueError('Tracking-quality evidence must contain object records')
    return row


def load_quality(path, *, video, source, fps, frame_width, frame_height):
    """Require completed evidence from this exact tracking source, never latest-file guessing."""
    rows = []
    with Path(path).open(encoding='utf-8') as stream:
        header = _read_evidence_row(next(stream, ''))
        try:
            matches = (header.get('type') == 'header' and header.get('schema_version') == 1
                and header.get('algorithm') == 'visible_body_translation_v2'
                and header.get('video') == video and header.get('source') == str(source)
                and header.get('frame_size') == [frame_width,frame_height]
                and math.isfinite(fps) and fps > 0
                and math.isclose(float(header['fps']), fps, abs_tol=1e-6, rel_tol=0))
        except (KeyError, TypeError, ValueError):
            matches = False
        if not matches:
            raise ValueError('Motion-quality evidence does not match this recording')
        footer = None
        last_frame = -1
        for line in stream:
            row = _read_evidence_row(line)
            if footer is not None:
                raise ValueError('Unexpected data after motion-quality completion')
            if row.get('type') == 'footer':
                footer = row
            else:
                if row.get('status') not in {'unknown','reacquired','body_motion_measured','suspected_box_jump'}:
                    raise ValueError('Unrecognized motion-quality status; keep previous events')
                frame = _integer(row.get('frame'))
                _integer(row.get('track_id'))
                try:
                    valid_clock = math.isclose(float(row['seconds']), frame/fps, abs_tol=1e-6, rel_tol=0)
                except (KeyError, TypeError, ValueError):
                    valid_clock = False
                if frame < last_frame or not valid_clock:
                    raise ValueError('Motion-quality records disagree with the source frame clock')
                last_frame = frame
                if row.get('status') == 'suspected_box_jump':
                    rows.append(row)
        if footer is None or footer.get('complete') is not True:
            raise ValueError('Tracking-quality analysis is incomplete; keep previous events')
    try:
        return jump_intervals(rows, fps)
    except (KeyError, TypeError) as exc:
        raise ValueError('Invalid jump measurements in tracking-quality evidence') from exc


def motion_evidence_overlaps(t, start, end, window, intervals):
    """Only veto a candidate whose local deceleration evidence can use a flagged shift.

    Position median contributes one neighbor, two gradients contribute two,
    and velocity/acceleration smoothing each contributes its padded neighbors.
    Keep full visibility/stop context: a later box jiggle must not truncate an
    already valid brake. Time gaps retain the detector's existing hard splits.
    """
    left_radius = 3 + 2 * (int(window)//2)
    right_radius = 3 + 2 * (int(window)-1-int(window)//2)
    first = float(t[max(0,start-left_radius)])
    last = float(t[min(len(t)-1,end+right_radius)])
    return any(a <= last+1e-6 and b >= first-1e-6 for a,b in intervals)
