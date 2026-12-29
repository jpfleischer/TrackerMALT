"""Record the inputs needed to distinguish tracking and detector versions."""
from __future__ import annotations

import hashlib
import os
import sys
from importlib.metadata import version
from pathlib import Path

from services.braking_settings import default_settings

ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def tracking_provenance(model_path, tracker_path, settings):
    code_paths = [ROOT / name for name in ('app.py', 'box_smoothing.py', 'tracking_motion.py')]
    code_paths.extend(sorted((ROOT / 'feature_tracking').glob('*.py')))
    return {
        **settings,
        'model_file': Path(model_path).name,
        'model_sha256': file_hash(model_path),
        'tracker_sha256': file_hash(tracker_path),
        'measurement': 'smoothed_float_bottom_center',
        'code': {str(path.relative_to(ROOT)): file_hash(path) for path in code_paths},
        'software': {name: version(name) for name in ('ultralytics', 'torch', 'numpy', 'opencv-python')},
        'python': sys.version.split()[0],
    }


def braking_provenance(settings):
    return {
        'settings': dict(settings or default_settings()),
        'environment': {key: value for key, value in os.environ.items() if key.startswith('BRAKING_')},
        'code': {str(path.relative_to(ROOT)): file_hash(path)
                 for path in sorted((ROOT / 'braking').glob('*.py'))},
    }
