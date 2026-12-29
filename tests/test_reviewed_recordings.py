"""Optional regression tests using local, reviewed recording fixtures.

Run with python -m unittest discover -s tests -p test_reviewed_recordings.py.
Set TRACKERMALT_REVIEWED_TEST_DATA to require a specific private fixture directory.
Set TRACKERMALT_RUN_VIDEO_REGRESSIONS=1 to include fresh GPU inference.
"""
import hashlib
import importlib.util
import json
import os
import sys
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from braking import runner
from braking.geometry import Geometry
from braking.track import Sample

DEFAULT_DATA = Path(__file__).parent / 'data' / 'reviewed_recordings'


class ReadOnlyInputs:
    db = 'offline'

    def __init__(self, crs):
        self.crs = crs

    def _post_sql(self, sql, **kwargs):
        if not sql.lstrip().startswith('SELECT'):
            raise AssertionError('Regression replay attempted a database write')
        return SimpleNamespace(text=json.dumps({'ortho_crs': self.crs}) + '\n')


def load_review_data(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest['schema'] != 1:
        raise ValueError('Unsupported reviewed recording fixture schema')
    cases = []
    for case in manifest['cases']:
        data = (directory / case['trajectory']).read_bytes()
        if hashlib.sha256(data).hexdigest() != case['sha256']:
            raise ValueError(f"Fixture hash mismatch: {case['id']}")
        cases.append({**case, **json.loads(data)})
    if not cases:
        raise ValueError('Reviewed recording suite has no cases')
    return manifest, cases


def sample_groups(rows, *, split_missing):
    """Rows contain frame, source seconds, road XY, camera XY and class.

    A null row means an unavailable position. For corrected tracks, each
    uninterrupted run gets its own detector segment so gaps cannot imply motion.
    Historical raw observations keep their original frame/time gaps.
    """
    groups = defaultdict(list)
    segment = 0
    previous_frame = None
    for row in rows:
        if row is None:
            segment += 1
            previous_frame = None
            continue
        frame, secs, x, y, cam_x, cam_y, cls = row
        if split_missing and previous_frame is not None and frame != previous_frame + 1:
            segment += 1
        previous_frame = frame
        timestamp = np.datetime64('2000-01-01', 'ms') + np.timedelta64(round(secs * 1000), 'ms')
        groups[('review', segment)].append(Sample(secs=secs, x_m=x, y_m=y, cls=str(cls), frame=frame,
                                                  cam_x=cam_x, cam_y=cam_y, ts=timestamp))
    return dict(groups)


def replay_case(case, geometry, threshold):
    groups = sample_groups(case['samples'], split_missing=case.get('split_missing', False))
    if not groups:
        return None
    # Use repository defaults, independent of the caller's deployment environment.
    env = {key: val for key, val in os.environ.items() if not key.startswith('BRAKING_')}
    with patch.dict(os.environ, env, clear=True), \
            patch.object(runner, 'fetch_geometry', return_value=geometry), \
            patch.object(runner, 'fetch_tracks', return_value=groups):
        return runner.detect(ReadOnlyInputs(geometry.crs), video='review',
                             intersection_id=geometry.intersection_id, approach_id=geometry.approach_id,
                             fps=case['fps'], frame_width=case['width'], frame_height=case['height'],
                             settings={'accel_g': threshold, 'speed_drop': case['speed_drop']})


def overlaps(event, window):
    return event.t_start <= window[1] and event.t_end >= window[0]


def displacement(case, specification):
    points = {row[0]: np.array(row[4:6], dtype=float) for row in case['samples'] if row is not None}
    frames, lag = specification['end_frames'], specification['lag_frames']
    if any(f not in points or f - lag not in points for f in frames):
        raise AssertionError('Missing observations in the reviewed stationary interval')
    return float(np.median([np.linalg.norm(points[f] - points[f - lag]) for f in frames]))


def assert_case(test, case, geometry):
    coverage = sum(row is not None for row in case['samples'])
    if 'minimum_samples' in case:
        test.assertGreaterEqual(coverage, case['minimum_samples'], 'Insufficient trajectory coverage')
    if 'stationary' in case:
        test.assertLessEqual(displacement(case, case['stationary']), case['stationary']['max_median_px'])
    if 'reference_motion' in case:
        reference = case['reference_motion']
        observed = {row[0]: np.asarray(row[2:4], dtype=float) for row in case['samples'] if row is not None}
        frames = [row[0] for row in reference['positions']]
        test.assertTrue(all(frame in observed for frame in frames), 'A reviewed contact frame is missing')
        measured = np.array([observed[frame] for frame in frames])
        expected = np.array([row[1:] for row in reference['positions']])
        position_error = np.linalg.norm(measured - expected, axis=1)
        test.assertLessEqual(float(position_error.max()), reference['max_position_error_m'])
        elapsed = np.diff(frames) / case['fps']
        measured_speed = np.linalg.norm(np.diff(measured, axis=0), axis=1) / elapsed
        expected_speed = np.linalg.norm(np.diff(expected, axis=0), axis=1) / elapsed
        test.assertLessEqual(float(np.mean(abs(measured_speed - expected_speed))), reference['max_mean_speed_error_m_s'])
    results = {}
    for threshold in case['thresholds']:
        events = replay_case(case, geometry, threshold)
        requirements = case.get('expectations', {}).get(str(threshold), {})
        if requirements:
            test.assertIsNotNone(events, 'An unavailable trajectory cannot validate a braking expectation')
            for window in requirements.get('required', []):
                test.assertTrue(any(overlaps(event, window) for event in events), f'Missing event in {window}')
            for window in requirements.get('forbidden', []):
                test.assertFalse(any(overlaps(event, window) for event in events), f'Unexpected event in {window}')
            if 'max_events' in requirements:
                test.assertLessEqual(len(events), requirements['max_events'])
        results[str(threshold)] = None if events is None else [
            {'start': e.t_start, 'end': e.t_end, 'avg_decel': e.avg_decel, 'severity': e.severity} for e in events]
    return results


class ReviewedRecordingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        requested = os.getenv('TRACKERMALT_REVIEWED_TEST_DATA')
        directory = Path(requested) if requested else DEFAULT_DATA
        if not (directory / 'manifest.json').is_file() and not requested:
            raise unittest.SkipTest('Local reviewed recording fixtures are unavailable')
        cls.manifest, cls.cases = load_review_data(directory)
        cls.geometry = Geometry(**cls.manifest['geometry'])

    def test_reviewed_trajectories(self):
        for case in self.cases:
            with self.subTest(case=case['id']):
                assert_case(self, case, self.geometry)

    def test_missing_positions_are_not_joined_into_a_motion_segment(self):
        cases = [case for case in self.cases if case.get('split_missing') and any(row is None for row in case['samples'])]
        self.assertTrue(cases, 'A reviewed incomplete trajectory is required')
        for case in cases:
            with self.subTest(case=case['id']):
                groups = sample_groups(case['samples'], split_missing=True)
                self.assertEqual(sum(map(len, groups.values())), sum(row is not None for row in case['samples']))
                for group in groups.values():
                    self.assertTrue(all(b.frame == a.frame + 1 for a, b in zip(group, group[1:])))
                if not groups:
                    self.assertIsNone(replay_case(case, self.geometry, case['thresholds'][0]))


def load_tests(loader, tests, pattern):
    """Include the local recording-level suite in normal unittest discovery."""
    directory = Path(os.getenv('TRACKERMALT_REVIEWED_TEST_DATA', str(DEFAULT_DATA)))
    integration = directory / 'test_video_regressions.py'
    if integration.is_file() and (directory / 'manifest.json').is_file():
        name = '_tracker_reviewed_video_regressions'
        spec = importlib.util.spec_from_file_location(name, integration)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        tests.addTests(loader.loadTestsFromTestCase(module.VideoRegressionTests))
    elif os.getenv('TRACKERMALT_RUN_VIDEO_REGRESSIONS') == '1':
        raise FileNotFoundError(f'Reviewed video regression fixtures unavailable in {directory}')
    return tests


if __name__ == '__main__':
    unittest.main()
