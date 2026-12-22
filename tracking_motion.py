"""Experimental image-supported tracking quality, independent of braking rules.

No coordinates or events are modified. Unknown visibility is never stationary.
Pixel thresholds match the retained November 12 offline translation study.
"""
from collections import deque
import math

import cv2
import numpy as np

def _visible_mask(shape, target, boxes):
    mask = np.zeros(shape, np.uint8)
    x1, y1, x2, y2 = target['smoothed_box']
    # Experimental upper-body ROI; it is not an object segmentation mask.
    h = y2 - y1
    a, b, c, d = map(int, (x1 + 3, y1 + 3, x2 - 3, y1 + .6 * h))
    a, c = np.clip([a, c], 0, shape[1])
    b, d = np.clip([b, d], 0, shape[0])
    if c > a and d > b:
        mask[b:d, a:c] = 255
    for box in boxes:
        if box['clip_track_id'] == target['clip_track_id']:
            continue
        if box['smoothed_box'][3] <= y2:
            continue
        a, b, c, d = map(int, box['smoothed_box'])
        a, c = np.clip([a - 2, c + 2], 0, shape[1])
        b, d = np.clip([b - 2, d + 2], 0, shape[0])
        mask[b:d, a:c] = 0
    return mask


def vehicle_masks(shape, target, boxes):
    wide = _visible_mask(shape, target, boxes)
    interior = wide.copy()
    x1, y1, x2, y2 = target['smoothed_box']
    interior[:, :max(0, int(x1 + .2 * (x2 - x1)))] = 0
    interior[:, max(0, int(x2 - .2 * (x2 - x1))):] = 0
    interior[:max(0, int(y1 + .1 * (y2 - y1))), :] = 0
    background = np.zeros(shape, np.uint8)
    h, w = shape
    background[int(.45*h):int(.85*h), int(.1*w):int(.9*w)] = 255
    for b in boxes:
        a, b0, c, d = map(int, b['smoothed_box'])
        a, c = np.clip([a-12, c+12], 0, w)
        b0, d = np.clip([b0-12, d+12], 0, h)
        background[b0:d, a:c] = 0
    return wide, interior, background


def _body_corners(image, mask):
    x, y, w, h = cv2.boundingRect(mask)
    if w == 0 or h == 0:
        return None
    # Preserve the block/Sobel and nonmaximum neighborhoods at the mask edge.
    left, top = max(0, x - 3), max(0, y - 3)
    right, bottom = min(image.shape[1], x + w + 3), min(image.shape[0], y + h + 3)
    points = cv2.goodFeaturesToTrack(image[top:bottom, left:right], 160, .02, 5,
                                   mask=mask[top:bottom, left:right])
    if points is not None:
        points += np.array([left, top], dtype=np.float32)
    return points


def flow(a, b, am, bm, *, background=False):
    points = (cv2.goodFeaturesToTrack(a, 160, .02, 5, mask=am) if background
              else _body_corners(a, am))
    if points is None:
        return {'status': 'unknown', 'features': 0}, None
    moved, valid, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None)
    if moved is None:
        return {'status': 'unknown', 'features': 0}, None
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None)
    if back is None:
        return {'status': 'unknown', 'features': 0}, None
    p, q = points[:, 0], moved[:, 0]
    finite = np.isfinite(q).all(axis=1) & np.isfinite(back[:, 0]).all(axis=1)
    x, y = np.rint(np.where(np.isfinite(q), q, -1)).astype(int).T
    inside = finite & (x >= 0) & (y >= 0) & (x < b.shape[1]) & (y < b.shape[0])
    visible = np.zeros(len(p), bool)
    visible[inside] = bm[y[inside], x[inside]] > 0
    good = (valid[:, 0] > 0) & (reverse[:, 0] > 0) & visible
    good &= np.linalg.norm(back[:, 0] - p, axis=1) < .5
    p, q = p[good], q[good]
    if len(p) < (20 if background else 6):
        return {'status': 'unknown', 'features': len(p)}, None
    delta = q-p
    median = np.median(delta, axis=0)
    spread = float(np.median(np.linalg.norm(delta-median, axis=1)))
    quadrants = len(set((int(x >= a.shape[1]/2), int(y >= a.shape[0]*.65)) for x, y in p))
    known = spread <= (.5 if background else 1.)
    known = known and (not background or quadrants >= 3)
    return dict(status='measured' if known else 'unknown', features=len(p),
                delta_px=median.tolist(), spread_px=spread, quadrants=quadrants), (p, q)


class MotionQualityMonitor:
    """Observe every unannotated frame; sample image motion about three times/s.

    Keep one second of sampled grayscale images. Gaps trigger review; visible
    endpoint features must independently support a box shift before rejection.
    This observer never changes coordinates or labels a hidden vehicle stopped.
    """

    def __init__(self, fps):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('A verified positive source FPS is required')
        self.fps = float(fps)
        self.stride = max(1, round(fps / 3))
        self.lag = max(self.stride, round(fps / self.stride) * self.stride)
        self.history = deque(maxlen=self.lag // self.stride + 1)
        self.last_seen = {}
        self.last_frame = -1

    def update(self, frame_index, frame, ids, boxes):
        if frame_index != self.last_frame + 1:
            raise ValueError('Motion quality requires every sequential decoded frame')
        if len(ids) != len(boxes):
            raise ValueError('Track IDs and boxes must remain aligned')
        self.last_frame = frame_index
        records = []
        current = []
        for tid, box in zip(ids, boxes):
            tid = int(tid)
            box = np.asarray(box, dtype=float)
            if box.shape != (4,) or not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
                continue
            previous = self.last_seen.get(tid)
            if previous is None or previous != frame_index - 1:
                if previous is not None:
                    records.append(dict(frame=frame_index, seconds=frame_index/self.fps,
                                        track_id=tid, status='reacquired', missing_frames=frame_index-previous-1))
            self.last_seen[tid] = frame_index
            current.append(dict(clip_track_id=tid, smoothed_box=box.tolist(),
                                footpoint=[float((box[0]+box[2])/2),float(box[3])]))
        expired = [tid for tid, seen in self.last_seen.items() if frame_index-seen > self.fps*10]
        for tid in expired:
            del self.last_seen[tid]
        if not current or frame_index % self.stride:
            return records
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        old = next((row for row in self.history if row[0] == frame_index-self.lag), None)
        background = None
        for target in current:
            tid = target['clip_track_id']
            result = dict(frame=frame_index, seconds=frame_index/self.fps, track_id=tid,
                          status='unknown', reason='insufficient continuous image evidence')
            before = next((b for b in old[2] if b['clip_track_id']==tid),None) if old else None
            if before is not None:
                am = vehicle_masks(old[1].shape,before,old[2])
                bm = vehicle_masks(gray.shape,target,current)
                if background is None:
                    background,_ = flow(old[1],gray,am[2],bm[2],background=True)
                result.update(lag_frames=self.lag, background=background,
                              point_delta_px=(np.array(target['footpoint'])-before['footpoint']).tolist())
                vectors=[]
                for j,name in enumerate(('wide','interior')):
                    measurement,_ = flow(old[1],gray,am[j],bm[j])
                    result[name]=measurement
                    if measurement['status']==background['status']=='measured':
                        vectors.append(np.array(measurement['delta_px'])-background['delta_px'])
                if len(vectors)==2 and np.linalg.norm(vectors[0]-vectors[1])<=1:
                    result.pop('reason')
                    result['body_delta_px']=np.mean(vectors,axis=0).tolist()
                    relative_point = np.array(result['point_delta_px']) - background['delta_px']
                    result['camera_relative_point_delta_px'] = relative_point.tolist()
                    jump=(np.linalg.norm(relative_point)>=3
                          and max(np.linalg.norm(v) for v in vectors)<=1)
                    result['status']='suspected_box_jump' if jump else 'body_motion_measured'
            records.append(result)
        self.history.append((frame_index,gray,current))
        return records
