"""Queued work must still belong to an active admitted generation."""
import sqlite3,tempfile,unittest
from pathlib import Path
from services.job_control import job_attempt_is_active

class JobExecutionTests(unittest.TestCase):
 def setUp(self):
  self.folder=tempfile.TemporaryDirectory();self.addCleanup(self.folder.cleanup)
  self.path=Path(self.folder.name)/'jobs with spaces.sqlite3'
  with sqlite3.connect(self.path) as c:
   c.execute('CREATE TABLE jobs(id TEXT PRIMARY KEY, attempt INTEGER, status TEXT)')
   c.execute("INSERT INTO jobs VALUES ('job',2,'queued')")
 def test_only_active_current_generation_is_eligible(self):
  for status in ('queued','processing','cancelling','done','failed','rejected','cancelled'):
   with self.subTest(status=status):
    with sqlite3.connect(self.path) as c:c.execute('UPDATE jobs SET status=?',(status,))
    self.assertEqual(job_attempt_is_active(self.path,'job',2),status in ('queued','processing','cancelling'))
    self.assertFalse(job_attempt_is_active(self.path,'job',1))
    self.assertFalse(job_attempt_is_active(self.path,'job',3))
 def test_deleted_job_is_not_eligible(self):
  self.assertFalse(job_attempt_is_active(self.path,'missing',2))
 def test_read_does_not_modify_database(self):
  before=self.path.read_bytes()
  self.assertTrue(job_attempt_is_active(self.path,'job',2))
  self.assertEqual(self.path.read_bytes(),before)
 def test_missing_or_invalid_database_fails_without_creating_state(self):
  missing=self.path.parent/'missing.sqlite3'
  with self.assertRaises(sqlite3.Error):job_attempt_is_active(missing,'job',2)
  self.assertFalse(missing.exists())
  bad=self.path.parent/'bad.sqlite3';bad.write_bytes(b'not sqlite')
  with self.assertRaises(sqlite3.Error):job_attempt_is_active(bad,'job',2)
 def test_identifier_and_generation_must_be_valid(self):
  for identifier,attempt in [('../escape',2),('job',True),('job',0),('job','2'),('job',2**63)]:
   with self.assertRaises(ValueError):job_attempt_is_active(self.path,identifier,attempt)

if __name__=='__main__':unittest.main()
