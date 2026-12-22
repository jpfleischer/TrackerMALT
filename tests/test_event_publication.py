import tempfile
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch
from braking.detect import BrakingEvent
from braking.writeback import replace_braking_events


def example_event(video="video"):
    return BrakingEvent("6", "East_Bound", video, 1, "2", 2., 3., 10., 8., 3., 0., 3.,
                        -3., 3., "moderate", 8., 0., 500., 500., 100.)


class PublicationTests(unittest.TestCase):
    def test_staging_failures_and_cancellation_never_delete_live_rows(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", JOB_CONTROL_DIR=directory):
            for failure in ("copy", "insert", "cancel", "exchange", None):
                with self.subTest(failure=failure):
                    ch = Mock(db="test")
                    statements = []
                    def execute(sql, **kwargs):
                        statements.append(sql)
                        if ((failure == "copy" and " SELECT * FROM " in sql) or
                            (failure == "insert" and "FORMAT JSONEachRow" in sql) or
                            (failure == "exchange" and sql.startswith("EXCHANGE"))):
                            raise RuntimeError("injected failure")
                    ch._post_sql.side_effect = execute
                    checks = 0
                    def cancel():
                        nonlocal checks
                        checks += 1
                        if failure == "cancel" and checks == 2:
                            raise RuntimeError("cancelled")
                    def run():
                        replace_braking_events(ch, [example_event()], intersection_id="6",
                                               approach_id="East_Bound", video="video", should_cancel=cancel)
                    if failure:
                        with self.assertRaises(RuntimeError):
                            run()
                    else:
                        run()
                    self.assertFalse(any("DELETE" in sql for sql in statements))
                    self.assertTrue(statements[-1].startswith("DROP TABLE IF EXISTS"))
                    self.assertEqual(sum(sql.startswith("EXCHANGE") for sql in statements), int(failure in (None, "exchange")))

    def test_invalid_results_fail_before_database_changes(self):
        for event in (replace(example_event(), dv=float("nan")), example_event("wrong_video")):
            ch = Mock(db="test")
            with self.assertRaises(ValueError):
                replace_braking_events(ch, [event], intersection_id="6", approach_id="East_Bound", video="video")
            ch._post_sql.assert_not_called()
