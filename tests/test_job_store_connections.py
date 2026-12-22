import sqlite3,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from services import jobs_store as store

class JobStoreConnectionTests(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory();self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        p=patch.object(store,'DB_PATH',self.root/'jobs.sqlite3');p.start();self.addCleanup(p.stop)
        self.connections=[]
        original=sqlite3.connect
        def connect(*args,**kwargs):
            connection=original(*args,**kwargs)
            self.connections.append(connection)
            return connection
        p=patch.object(store.sqlite3,'connect',side_effect=connect);p.start();self.addCleanup(p.stop)
        self.addCleanup(self.close_connections)
    def close_connections(self):
        for connection in self.connections:connection.close()
    def assert_closed(self):
        for connection in self.connections:
            with self.assertRaises(sqlite3.ProgrammingError):
                connection.execute('SELECT 1')
    def test_initialization_closes_connection(self):
        store.initialize();self.assert_closed()
    def test_reads_writes_and_early_returns_close_connections(self):
        store.initialize()
        store.create_job('job','video.mp4',str(self.root/'video.mp4'),'6',content_sha256='abc',approach_id='East_Bound')
        self.assertIsNotNone(store.get_job('job'))
        self.assertEqual(len(store.list_jobs()),1)
        self.assertIsNotNone(store.find_duplicate_job('abc','6','East_Bound'))
        self.assertEqual(store.status_counts()['queued'],1)
        self.assertIsNone(store.retry_job('job'))
        self.assertFalse(store.delete_job('job',expected_attempt=1))
        self.assertTrue(store.update_job('job','failed','failed'))
        self.assertEqual(store.retry_job('job')['attempt'],2)
        self.assertTrue(store.apply_event(dict(job_id='job',attempt=2,status='done')))
        self.assertTrue(store.delete_job('job',expected_attempt=2))
        self.assertIsNone(store.get_job('job'));self.assert_closed()
    def test_duplicate_rejection_closes_connection(self):
        store.initialize()
        store.create_job('job','video.mp4','/video.mp4','6',content_sha256='abc',approach_id='East_Bound')
        with self.assertRaises(store.DuplicateJob):
            store.create_job('other','video.mp4','/other.mp4','6',content_sha256='abc',approach_id='East_Bound')
        self.assertEqual(len(store.list_jobs()),1);self.assert_closed()
    def test_exception_rolls_back_before_closing(self):
        store.initialize()
        store.create_job('job','video.mp4','/video.mp4','6')
        with self.assertRaisesRegex(RuntimeError,'rollback'):
            with store.connect() as connection:
                connection.execute("UPDATE jobs SET status = 'done' WHERE id = 'job'")
                raise RuntimeError('rollback')
        self.assertEqual(store.get_job('job')['status'],'queued');self.assert_closed()

if __name__=='__main__':unittest.main()
