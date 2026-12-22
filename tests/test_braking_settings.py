import unittest
from services.braking_settings import validate_settings


class BrakingSettingsTests(unittest.TestCase):
    def test_validation(self):
        self.assertEqual(validate_settings(.25, .6), {"accel_g": .25, "speed_drop": .6})
        for accel, drop in ((0, .6), (-1, .6), (float('nan'), .6), (.25, float('inf')), (3, .6)):
            with self.assertRaises(ValueError):
                validate_settings(accel, drop)
