"""Failed or incomplete encodes must not replace completed playback."""
import subprocess,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import app

class VideoPublicationTests(unittest.TestCase):
 def setUp(self):
  self.folder=tempfile.TemporaryDirectory();self.addCleanup(self.folder.cleanup)
  self.root=Path(self.folder.name);self.target=self.root/'playback.mp4';self.target.write_bytes(b'old complete video')
  self.source=self.root/'raw.mp4';self.source.write_bytes(b'input fixture')
 def test_failed_encoder_preserves_previous_video_and_removes_its_temporary(self):
  def fail(command,**kw):
   Path(command[-1]).write_bytes(b'partial encode')
   raise subprocess.CalledProcessError(1,command)
  with patch.object(app.subprocess,'run',side_effect=fail):
   with self.assertRaises(subprocess.CalledProcessError):app.ffmpeg_compress(self.source,self.target,use_nvenc=False)
  self.assertEqual(self.target.read_bytes(),b'old complete video')
  self.assertEqual(set(self.root.iterdir()),{self.source,self.target})
 def test_success_only_publishes_after_encoding_finished(self):
  def encode(command,**kw):
   self.assertEqual(self.target.read_bytes(),b'old complete video')
   Path(command[-1]).write_bytes(b'new complete video')
   self.assertEqual(self.target.read_bytes(),b'old complete video')
  with patch.object(app.subprocess,'run',side_effect=encode):
   app.ffmpeg_compress(self.source,self.target,use_nvenc=False)
  self.assertEqual(self.target.read_bytes(),b'new complete video')
  self.assertEqual(set(self.root.iterdir()),{self.source,self.target})
 def test_gpu_failure_then_cpu_fallback_keeps_previous_video_until_success(self):
  calls=[]
  def encode(command,**kw):
   self.assertEqual(self.target.read_bytes(),b'old complete video')
   calls.append(command)
   Path(command[-1]).write_bytes(b'partial' if len(calls)==1 else b'cpu complete')
   if len(calls)==1:raise subprocess.CalledProcessError(1,command)
  with patch.object(app.subprocess,'run',side_effect=encode):app.ffmpeg_compress(self.source,self.target,use_nvenc=True)
  self.assertEqual(len(calls),2);self.assertEqual(self.target.read_bytes(),b'cpu complete')
  self.assertEqual(set(self.root.iterdir()),{self.source,self.target})
 def test_missing_or_empty_encoder_output_is_not_success(self):
  for empty in [False,True]:
   with self.subTest(empty=empty):
    def encode(command,**kw):
     if empty:Path(command[-1]).write_bytes(b'')
    with patch.object(app.subprocess,'run',side_effect=encode):
     with self.assertRaises(RuntimeError):app.ffmpeg_compress(self.source,self.target,use_nvenc=False)
    self.assertEqual(self.target.read_bytes(),b'old complete video')
if __name__=='__main__':unittest.main()
