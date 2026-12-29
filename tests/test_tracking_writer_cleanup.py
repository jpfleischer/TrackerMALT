"""Inference/iteration/annotation failure must close the owned video writer."""
import tempfile,unittest
from pathlib import Path
from tracking_fixtures import tracking_model
from unittest.mock import Mock,patch
import numpy as np
import app

class TrackingWriterCleanupTests(unittest.TestCase):
 def test_writer_closes_and_original_error_propagates_on_every_tracking_failure(self):
  for failure in ('model_start','iteration','annotation'):
   with self.subTest(failure=failure),tempfile.TemporaryDirectory() as folder:
    root=Path(folder);source=root/'source.mp4';source.touch()
    error=RuntimeError('Expected '+failure);model=tracking_model();writer=Mock();writer.isOpened.return_value=True
    frame=Mock(orig_img=np.zeros((40,40,3),np.uint8),boxes=None)
    if failure=='model_start':model.track.side_effect=error
    elif failure=='iteration':
     def outputs():yield frame;raise error
     model.track.return_value=outputs()
    else:
     boxes=Mock();boxes.__len__=Mock(return_value=1)
     for name,values in [('id',[7]),('cls',[2]),('conf',[.9]),('xyxy',[[2.,3.,12.,16.]])]:
      getattr(boxes,name).cpu.return_value.numpy.return_value=np.array(values)
     frame.boxes=boxes;model.track.return_value=iter([frame])
    def rectangle(*args,**kwargs):
     if failure=='annotation':raise error
    with patch.object(app,'source_video_metadata',return_value=(15.,40,40)),patch.object(app.cv2,'VideoWriter',return_value=writer),patch.object(app.cv2,'rectangle',side_effect=rectangle),patch.object(app,'ffmpeg_compress') as encode:
     with self.assertRaises(RuntimeError) as captured:
      app.process_video_smoothed(model,source,root/'out','tracker',960,.35,.5,[2],'cpu',.2,2.,.02,.4,1,1)
     self.assertIs(captured.exception,error)
    writer.release.assert_called_once();encode.assert_not_called()
    self.assertEqual(writer.write.call_count,1 if failure=='iteration' else 0)
if __name__=='__main__':unittest.main()
