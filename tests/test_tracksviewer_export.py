import unittest
from unittest.mock import Mock,patch
from fastapi.responses import Response,StreamingResponse
from routers import tracksviewer

class ExportTests(unittest.TestCase):
    def test_csv_is_one_complete_response_instead_of_one_chunk_per_row(self):
        content=b'video,track_id\n'+b'clip,1\n'*10000
        with patch.object(tracksviewer,'ch_query',return_value=Mock(ok=True,content=content)):
            response=tracksviewer.export_tracks(intersection_id='6',video='clip',
                start_datetime='2025-02-13T08:49:47',end_datetime='2025-02-13T09:13:36',
                vehicle_class=None,track_id=None)
        self.assertIsInstance(response,Response)
        self.assertNotIsInstance(response,StreamingResponse)
        self.assertEqual(response.body,content)
        self.assertEqual(int(response.headers['content-length']),len(content))

    def test_full_video_export_ignores_view_filters(self):
        content=b'video,track_id\nclip,1\n'
        with patch.object(tracksviewer,'ch_query',return_value=Mock(ok=True,content=content)) as query:
            response=tracksviewer.export_tracks(intersection_id='6',video='clip',
                start_datetime='2025-02-13T08:49:47',end_datetime='2025-02-13T08:50:07',
                vehicle_class='7',track_id=234,full_video=True)
        sql=query.call_args.args[0]
        self.assertIn("video = 'clip'",sql)
        self.assertIn("intersection_id = '6'",sql)
        self.assertNotIn('timestamp >=',sql)
        self.assertNotIn('timestamp <',sql)
        self.assertNotIn("class = '7'",sql)
        self.assertNotIn('track_id = 234',sql)
        self.assertEqual(response.body,content)

    def test_full_video_export_requires_selected_video_and_intersection(self):
        from fastapi import HTTPException
        for intersection,video in [('6',None),(None,'clip')]:
            with self.subTest(intersection=intersection,video=video), patch.object(tracksviewer,'ch_query') as query:
                with self.assertRaises(HTTPException) as error:
                    tracksviewer.export_tracks(intersection_id=intersection,video=video,
                        start_datetime=None,end_datetime=None,vehicle_class=None,
                        track_id=None,full_video=True)
                self.assertEqual(error.exception.status_code,422)
                query.assert_not_called()

if __name__=='__main__':
    unittest.main()
