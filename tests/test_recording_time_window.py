import unittest
from unittest.mock import Mock,patch
from fastapi import HTTPException
from routers import tracksviewer


class RecordingTimeWindowTests(unittest.TestCase):
    windows=[('2025-02-13T08:49:47','2025-02-13T08:49:52'),
             ('2025-02-13T03:49:47-05:00','2025-02-13T03:49:52-05:00'),
             ('2025-02-13T15:49:47+07:00','2025-02-13T08:49:52Z'),
             ('2025-02-13T08:49:47','2025-02-13T08:49:52+00:00')]

    def test_equivalent_instants_and_mixed_input_use_the_same_recording_window(self):
        for start,end in self.windows:
            with self.subTest(start=start,end=end):
                self.assertEqual(tracksviewer.normalize_time_window(start,end),
                    ('2025-02-13 08:49:47.000','2025-02-13 08:49:52.000'))
        self.assertEqual(tracksviewer.normalize_time_window('2025-02-13T23:59:59.123+02:00','2025-02-14T00:00:01.456+02:00'),
                         ('2025-02-13 21:59:59.123','2025-02-13 22:00:01.456'))

    def test_invalid_effective_windows_are_validation_errors(self):
        for start,end in [(None,None),('invalid','invalid'),
                          ('2025-02-13T08:00','2025-02-13T08:00Z'),
                          ('2025-02-13T08:00','2025-02-13T07:59Z'),
                          ('2025-02-13T08:00','2025-02-13T09:00-05:00'),
                          ('0001-01-01T00:00+01:00','0001-01-01T00:01+01:00')]:
            with self.subTest(start=start,end=end),self.assertRaises(HTTPException) as error:
                tracksviewer.normalize_time_window(start,end)
            self.assertEqual(error.exception.status_code,422)

    def test_trajectory_view_and_csv_export_query_the_same_instants(self):
        for function in [tracksviewer.query_tracks,tracksviewer.export_tracks]:
            queries=[]
            for start,end in self.windows:
                kwargs=dict(intersection_id='6',video='clip.mp4',start_datetime=start,end_datetime=end,vehicle_class=None)
                if function is tracksviewer.query_tracks:kwargs['approach_id']='East_Bound'
                else:kwargs['track_id']=None
                with patch.object(tracksviewer,'ch_query',return_value=Mock(ok=True,text='',content=b'video,track_id\n')) as query:
                    function(**kwargs)
                queries.append(query.call_args.args[0])
            self.assertTrue(all(sql==queries[0] for sql in queries))


if __name__=='__main__':unittest.main()
