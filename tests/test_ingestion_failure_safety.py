"""Unknown INSERT outcomes must not replay a non-idempotent observation batch."""
import unittest
from unittest.mock import Mock,patch
import requests
from clickhouse_client import ClickHouseHTTP

class IngestionFailureSafetyTests(unittest.TestCase):
 def client(self):
  c=object.__new__(ClickHouseHTTP);c.db='trajectories';c.logger=Mock()
  c.header='video,frame\n';c._schema_ensured=True;c._session=Mock();c._auth=None
  c._ingest_url='http://unused';c.timeout=5;c.retries=2
  return c
 def test_response_lost_after_commit_does_not_duplicate_rows(self):
  for exception in (requests.Timeout,requests.ConnectionError):
   with self.subTest(exception=exception):
    c=self.client();committed=[]
    def insert(url,**kwargs):
     committed.extend(kwargs['data'].decode().splitlines()[1:])
     if c._session.post.call_count==1:raise exception('Committed, but response was lost')
     return Mock(status_code=200)
    c._session.post.side_effect=insert
    with patch('time.sleep'):
     with self.assertRaises(exception):c.insert_csv_rows(['clip,1\n'])
    self.assertEqual(committed,['clip,1']);self.assertEqual(c._session.post.call_count,1)
 def test_server_error_fails_the_job_without_replaying_batch(self):
  c=self.client();c._session.post.return_value=Mock(status_code=500,text='Insert failed')
  with patch('time.sleep'):
   with self.assertRaises(RuntimeError):c.insert_csv_rows(['clip,1\n'])
  self.assertEqual(c._session.post.call_count,1)
 def test_success_keeps_payload_identical_and_empty_batch_is_a_noop(self):
  c=self.client();c._session.post.return_value=Mock(status_code=200)
  c.insert_csv_rows([]);c._session.post.assert_not_called()
  c.insert_csv_rows(['clip,1\n']);self.assertEqual(c._session.post.call_args.kwargs['data'],b'video,frame\nclip,1\n')
 def test_lookup_failure_is_not_evidence_of_an_empty_video(self):
  c=self.client();c._post_sql=Mock(side_effect=RuntimeError('Database unavailable'))
  with self.assertRaises(RuntimeError):c.video_already_ingested('clip',6)
  c._post_sql.return_value=Mock(text='not a count');c._post_sql.side_effect=None
  with self.assertRaises(ValueError):c.video_already_ingested('clip',6)
  c._post_sql.return_value=Mock(text='0');self.assertFalse(c.video_already_ingested('clip',6))
  c._post_sql.return_value=Mock(text='3');self.assertTrue(c.video_already_ingested('clip',6))
if __name__=='__main__':unittest.main()
