"""Event pages must use a stable order when different vehicles share a timestamp."""
import unittest
from unittest.mock import Mock, patch
from routers import tracksviewer


class EventPaginationTests(unittest.TestCase):
    def test_event_order_breaks_timestamp_ties_with_event_identity(self):
        with patch.object(tracksviewer,'ch_query',return_value=Mock(ok=True,text='')) as query, patch.object(tracksviewer,'mark_calibration_staleness'):
            page=tracksviewer.list_braking_events('6','East_Bound',None,limit=1,offset=1)
        order=query.call_args.args[0].rsplit('ORDER BY',1)[1].split('LIMIT',1)[0]
        for field in ('approach_id','video','track_id','t_start','t_end','severity'):
            self.assertIn('e.'+field,order,'Tied timestamps need deterministic pagination')
        self.assertEqual(page,{'events':[],'has_more':False,'offset':1})


if __name__=='__main__':unittest.main()
