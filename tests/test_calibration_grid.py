import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from affine import Affine
import numpy as np
from rasterio.crs import CRS

from services.calibration_grid import ortho_grid, matching_grid, save_binding, require_binding


class CalibrationGridTests(unittest.TestCase):
    def test_grid_binding_blocks_changes_and_accepts_fresh_calibration(self):
        for crs in ('EPSG:32617', 'EPSG:6438'):
            with self.subTest(crs=crs), tempfile.TemporaryDirectory() as root:
                dataset = SimpleNamespace(width=1000, height=800,
                    transform=Affine(.1, 0, 423000., 0, -.1, 2717000.), crs=CRS.from_string(crs))
                grid = ortho_grid(dataset)
                H = np.eye(3)
                with self.assertRaisesRegex(RuntimeError, 'no saved map grid'):
                    require_binding(root, '6', 'approach', 'camera', H, grid)
                save_binding(root, '6', 'approach', 'camera', H, grid)
                require_binding(root, '6', 'approach', 'camera', H, grid)
                for changed in (dict(grid, size=[2000, 1600]),
                                dict(grid, transform=[.05, 0, 423000., 0, -.05, 2717000.]),
                                dict(grid, transform=[.1, 0, 423001., 0, -.1, 2717000.]),
                                dict(grid, crs='EPSG:32618'), dict(grid, unit_scale=2)):
                    self.assertFalse(matching_grid(grid, changed))
                    with self.assertRaisesRegex(RuntimeError, 'map grid changed'):
                        require_binding(root, '6', 'approach', 'camera', H, changed)
                with self.assertRaises(RuntimeError):
                    require_binding(root, '6', 'other', 'camera', H, grid)
                new_H = np.diag([2., 2., 1.])
                with self.assertRaises(RuntimeError):
                    require_binding(root, '6', 'approach', 'camera', new_H, grid)
                resized = dict(grid, size=[2000, 1600])
                save_binding(root, '6', 'approach', 'camera', new_H, resized)
                require_binding(root, '6', 'approach', 'camera', new_H, resized)
                self.assertFalse(list(Path(root).rglob('*.tmp')))

    def test_unprojected_map_is_rejected(self):
        with self.assertRaises(ValueError):
            ortho_grid(SimpleNamespace(crs=CRS.from_string('EPSG:4326')))

    def test_equivalent_crs_notation_matches(self):
        a = {'size':[10,10], 'transform':[1,0,0,0,-1,0],
             'crs':'EPSG:32617', 'unit_scale':1.}
        self.assertTrue(matching_grid(a, dict(a, crs=CRS.from_string(a['crs']).to_wkt())))


if __name__ == '__main__':
    unittest.main()
