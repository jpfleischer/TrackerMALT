import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from services.footage_coverage import footage_inventory


class FootageCoverageTests(unittest.TestCase):
    def test_retained_video_uses_first_frame_clock_and_source_duration(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'traffic.mp4'
            source.write_bytes(b'fixture')
            jobs = [
                {'id': 'a', 'filename': 'traffic.mp4', 'path': str(source),
                 'intersection_id': '6', 'approach_id': 'East_Bound', 'status': 'failed'},
                {'id': 'b', 'filename': 'undated.mp4', 'path': str(source),
                 'intersection_id': '6', 'approach_id': 'East_Bound', 'status': 'queued'},
            ]
            with patch('services.footage_coverage.reported_start_time', side_effect=['2025-02-13 23:59:00', None]), \
                 patch('services.footage_coverage.source_duration_seconds', return_value=120):
                result = footage_inventory(jobs, upload_root=directory)
            self.assertEqual(result['videos'][0]['start'], '2025-02-13 23:59:00')
            self.assertEqual(result['videos'][0]['end'], '2025-02-14 00:01:00')
            self.assertEqual(result['videos'][0]['status'], 'failed')
            self.assertEqual(result['unplaced'][0]['reason'], 'Video clock unavailable')

    def test_processed_frames_win_over_corrupt_source_duration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'uploads'
            root.mkdir()
            source = root / 'traffic.mp4'
            source.write_bytes(b'source')
            processed = Path(directory) / 'tracking' / 'traffic.mp4'
            processed.parent.mkdir()
            processed.write_bytes(b'processed')
            job = {'id': 'a', 'filename': 'traffic.mp4', 'path': str(source),
                   'output_path': str(processed), 'status': 'done'}
            with patch('services.footage_coverage.reported_start_time', return_value='2025-02-13 08:00:00'), \
                 patch('services.footage_coverage.processed_duration_seconds', return_value=120), \
                 patch('services.footage_coverage.source_duration_seconds', return_value=86400):
                result = footage_inventory([job], upload_root=root)
            self.assertEqual(result['videos'][0]['end'], '2025-02-13 08:02:00')
            self.assertEqual(result['videos'][0]['duration_basis'], 'processed frames')

    def test_unfinished_job_uses_full_source_instead_of_partial_playback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'uploads'
            root.mkdir()
            source = root / 'traffic.mp4'
            source.write_bytes(b'source')
            processed = Path(directory) / 'tracking.mp4'
            processed.write_bytes(b'partial')
            job = {'id': 'a', 'filename': 'traffic.mp4', 'path': str(source),
                   'output_path': str(processed), 'status': 'processing'}
            with patch('services.footage_coverage.reported_start_time', return_value='2025-02-13 08:00:00'), \
                 patch('services.footage_coverage.processed_duration_seconds', return_value=30), \
                 patch('services.footage_coverage.source_duration_seconds', return_value=120):
                result = footage_inventory([job], upload_root=root)
            self.assertEqual(result['videos'][0]['end'], '2025-02-13 08:02:00')
            self.assertEqual(result['videos'][0]['duration_basis'], 'source packets')

    def test_archive_adds_unprocessed_footage_without_duplicate_job_copies(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            upload = base / 'uploads' / 'shared.mp4'
            upload.parent.mkdir()
            upload.write_bytes(b'upload')
            archive = base / 'archive' / 'clip.mp4'
            archive.parent.mkdir()
            archive.write_bytes(b'archive')
            stat = archive.stat()
            manifest = [
                {'filename': 'shared.mp4', 'intersection_id': '6', 'relative_path': 'archive/clip.mp4'},
                {'filename': 'clip.mp4', 'intersection_id': '6', 'relative_path': 'archive/clip.mp4',
                 'source_size': stat.st_size, 'source_mtime_ns': stat.st_mtime_ns,
                 'start': '2025-02-13 09:00:00', 'duration_seconds': 120,
                 'clock_basis': 'digit classifier'},
            ]
            job = {'id': 'a', 'filename': 'shared.mp4', 'path': str(upload),
                   'intersection_id': '6', 'status': 'done'}
            with patch('services.footage_coverage.reported_start_time', return_value='2025-02-13 08:00:00'), \
                 patch('services.footage_coverage.source_duration_seconds', return_value=120):
                result = footage_inventory([job], upload_root=upload.parent, archive_manifest=manifest)
            self.assertEqual([v['filename'] for v in result['videos']], ['shared.mp4', 'clip.mp4'])
            self.assertEqual(result['videos'][1]['status'], 'archive')
            self.assertEqual(result['videos'][1]['end'], '2025-02-13 09:02:00')
            self.assertEqual(result['unplaced'], [])


if __name__ == '__main__':
    unittest.main()
