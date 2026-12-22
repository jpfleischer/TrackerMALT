import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi import HTTPException
from routers import tracksviewer


class ProcessedVideoTests(unittest.TestCase):
    def test_missing_hashed_output_cannot_show_legacy_same_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = root / 'clip/clip_track_smooth.mp4'
            legacy.parent.mkdir(parents=True)
            legacy.touch()
            job = dict(id='job-a',filename='clip.mp4',content_sha256='a'*64,output_path=None)
            with patch.object(tracksviewer,'VIDEO_OUTPUT_DIR',root), patch('services.jobs_store.list_jobs',return_value=[job]):
                with self.assertRaises(HTTPException) as error:
                    tracksviewer.get_processed_video('a'*16+'__clip.mp4')
                self.assertEqual(error.exception.status_code,404)
                self.assertEqual(Path(tracksviewer.get_processed_video('clip.mp4').path),legacy)

    def test_retry_recovers_job_video_before_legacy_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job = dict(id='job-1', filename='clip.mp4', content_sha256='a' * 64, output_path=None)
            expected = root / 'job-1/clip/clip_track_smooth.mp4'
            legacy = root / 'clip/clip_track_smooth.mp4'
            for path in [expected, legacy]:
                path.parent.mkdir(parents=True)
                path.touch()
            with patch.object(tracksviewer, 'VIDEO_OUTPUT_DIR', root), patch('services.jobs_store.list_jobs', return_value=[job]):
                self.assertEqual(Path(tracksviewer.get_processed_video('a' * 16 + '__clip.mp4').path), expected)

    def test_same_filename_does_not_select_another_jobs_video(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            jobs = [dict(id='job-' + digest, filename='clip.mp4', content_sha256=digest * 64, output_path=None) for digest in ['a', 'b']]
            for job in jobs:
                path = root / job['id'] / 'clip/clip_track_smooth.mp4'
                path.parent.mkdir(parents=True)
                path.touch()
            with patch.object(tracksviewer, 'VIDEO_OUTPUT_DIR', root), patch('services.jobs_store.list_jobs', return_value=jobs):
                self.assertEqual(Path(tracksviewer.get_processed_video('b' * 16 + '__clip.mp4').path), root / 'job-b/clip/clip_track_smooth.mp4')

    def test_job_output_symlink_cannot_escape_video_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'outputs'
            outside = Path(directory) / 'outside.mp4'
            outside.touch()
            path = root / 'job-1/clip/clip_track_smooth.mp4'
            path.parent.mkdir(parents=True)
            path.symlink_to(outside)
            job = dict(id='job-1', filename='clip.mp4', content_sha256=None, output_path=str(outside))
            with patch.object(tracksviewer, 'VIDEO_OUTPUT_DIR', root), patch('services.jobs_store.list_jobs', return_value=[job]):
                with self.assertRaises(HTTPException) as error:
                    tracksviewer.get_processed_video('clip.mp4')
                self.assertEqual(error.exception.status_code, 404)


class SeekableVideoTests(unittest.TestCase):
    def test_valid_copy_is_opt_in_and_source_replacement_invalidates_it(self):
        import json
        from services.seekable_video import source_signature
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'job-1/clip/clip_track_smooth.mp4';source.parent.mkdir(parents=True);source.write_bytes(b'original')
            candidate=source.with_name(source.stem+'.seek2.mp4');candidate.write_bytes(b'seekable')
            candidate.with_suffix('.json').write_text(json.dumps({'source_signature':source_signature(source),'output_size':candidate.stat().st_size}))
            job=dict(id='job-1',filename='clip.mp4',content_sha256='a'*64,output_path=str(source))
            with patch.object(tracksviewer,'VIDEO_OUTPUT_DIR',root),patch('services.jobs_store.list_jobs',return_value=[job]):
                self.assertEqual(Path(tracksviewer.get_processed_video('a'*16+'__clip.mp4').path),source)
                self.assertEqual(Path(tracksviewer.get_processed_video('a'*16+'__clip.mp4',seekable=True).path),candidate)
                source.write_bytes(b'new tracking output')
                self.assertEqual(Path(tracksviewer.get_processed_video('a'*16+'__clip.mp4',seekable=True).path),source)
    def test_missing_invalid_or_escaping_derivative_falls_back_safely(self):
        import json
        from services.seekable_video import source_signature,seekable_video
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'inside';folder.mkdir();source=folder/'video.mp4';source.write_bytes(b'original');candidate=folder/'video.seek2.mp4';manifest=candidate.with_suffix('.json')
            self.assertEqual(seekable_video(source),source)
            candidate.write_bytes(b'partial');manifest.write_text('{invalid');self.assertEqual(seekable_video(source),source)
            manifest.write_text(json.dumps({'source_signature':source_signature(source),'output_size':999}));self.assertEqual(seekable_video(source),source)
            candidate.unlink();outside=root/'outside.mp4';outside.write_bytes(b'outside');candidate.symlink_to(outside);self.assertEqual(seekable_video(source),source)


if __name__ == '__main__':
    unittest.main()
