import unittest
from unittest.mock import Mock
from clickhouse_client import ClickHouseHTTP


class IngestionScopeTests(unittest.TestCase):
    def test_same_video_in_other_intersection_does_not_skip_tracking(self):
        client = object.__new__(ClickHouseHTTP)
        client.db = 'trajectories'
        client.logger = Mock()
        video = "hash__same'video.mp4"
        def query(sql, **kwargs):
            params = kwargs['params']
            return Mock(text='1' if params.get('intersection_id', 1) == 1 else '0')
        client._post_sql = Mock(side_effect=query)
        self.assertFalse(client.video_already_ingested(video, 6))
        self.assertIn('intersection_id = {intersection_id:UInt8}',client._post_sql.call_args.args[0])
        self.assertEqual(client._post_sql.call_args.kwargs['params'],{'video':video,'intersection_id':6})
        self.assertTrue(client.video_already_ingested(video, 1))
        self.assertTrue(client.video_already_ingested(video))


if __name__ == '__main__':
    unittest.main()
