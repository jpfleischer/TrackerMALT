import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from services.processing_provenance import tracking_provenance, braking_provenance


class ProcessingProvenanceTests(unittest.TestCase):
    def test_changed_weights_are_distinguishable_with_identical_settings(self):
        with tempfile.TemporaryDirectory() as directory, patch('services.processing_provenance.version', return_value='test'):
            model = Path(directory) / 'model.pt'
            tracker = Path(directory) / 'tracker.yaml'
            model.write_bytes(b'first weights')
            tracker.write_text('tracker_type: botsort\n')
            first = tracking_provenance(model, tracker, {'conf': .35})
            model.write_bytes(b'different weights')
            second = tracking_provenance(model, tracker, {'conf': .35})
            self.assertEqual(first['model_file'], second['model_file'])
            self.assertEqual(first['conf'], second['conf'])
            self.assertIn('opencv-python',first['software'])
            self.assertNotIn('opencv-python-headless',first['software'])
            self.assertNotEqual(first['model_sha256'], second['model_sha256'])
            self.assertEqual(first['tracker_sha256'], second['tracker_sha256'])

    def test_braking_snapshot_records_thresholds_without_unrelated_credentials(self):
        with patch.dict('os.environ', {'CH_PASSWORD':'unrelated-secret', 'BRAKING_REQUIRE_STOP':'false'}):
            result = braking_provenance({'accel_g': .3, 'speed_drop': .8})
        self.assertEqual(result['settings'], {'accel_g': .3, 'speed_drop': .8})
        self.assertEqual(result['environment']['BRAKING_REQUIRE_STOP'], 'false')
        self.assertTrue(result['code']['braking/detect.py'])
        self.assertNotIn('unrelated-secret', json.dumps(result))
