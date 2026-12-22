import asyncio,gzip,json,unittest
from unittest.mock import Mock,patch
from fastapi import HTTPException
from routers import tracksviewer
from services.trajectory_compression import TrajectoryGZipMiddleware
class TrajectoryPerformanceTests(unittest.TestCase):
 def test_compact_reader_preserves_all_viewer_fields_and_precision(self):
  rows=[[7,'2','clip', '1739436587000',423789.123456789,2717551.987654321,100.25,200.75,960.125,540.625],[7,'2','clip','1739436587067',423789.12,2717551.98,None,None,None,None]]
  with patch.object(tracksviewer,'ch_query',return_value=Mock(ok=True,text='\n'.join(json.dumps(r) for r in rows))) as query:
   response=tracksviewer.query_tracks('6','East','clip','2025-02-13T08:49:47','2025-02-13T08:49:48',None)
  self.assertIn('FORMAT JSONCompactEachRow',query.call_args.args[0]);body=json.loads(response.body);self.assertEqual(body['track_count'],1);self.assertEqual(body['t0_ms'],1739436587000.)
  self.assertEqual(body['tracks'][0],{'track_id':7,'class':'2','video':'clip','points':[{'t':float(r[3]),'x':r[4],'y':r[5],'px_x':r[6],'px_y':r[7],'cam_x':r[8],'cam_y':r[9]} for r in rows]})
  with patch.object(tracksviewer,'MAX_TRACK_ROWS',1),patch.object(tracksviewer,'ch_query',return_value=Mock(ok=True,text='\n'.join(json.dumps(r) for r in rows))):
   with self.assertRaises(HTTPException) as error:tracksviewer.query_tracks('6','East','clip','2025-02-13T08:49:47','2025-02-13T08:49:48',None)
   self.assertEqual(error.exception.status_code,413)
 def test_compression_is_negotiated_only_for_trajectory_json(self):
  body=b'{"points":['+b'[1,2,3], '*2000+b'null]}';messages=[]
  async def app(scope,receive,send):
   media=b'application/json' if scope['path'].endswith('/query') else b'video/mp4'
   await send({'type':'http.response.start','status':206 if media==b'video/mp4' else 200,'headers':[(b'content-type',media),(b'content-length',str(len(body)).encode()),(b'content-range',b'bytes 0-15999/20000')]})
   await send({'type':'http.response.body','body':body})
  async def receive():return {'type':'http.request','body':b''}
  async def send(message):messages.append(message)
  middleware=TrajectoryGZipMiddleware(app,minimum_size=1000,compresslevel=1)
  for path,encoding,compressed in [('/api/tracksviewer/query','gzip',True),('/api/tracksviewer/query','identity',False),('/api/tracksviewer/video/clip','gzip',False)]:
   messages.clear();asyncio.run(middleware({'type':'http','path':path,'headers':[(b'accept-encoding',encoding.encode())]},receive,send));headers=dict(messages[0]['headers']);encoded=b''.join(m.get('body',b'') for m in messages[1:])
   if compressed:self.assertEqual(headers[b'content-encoding'],b'gzip');self.assertEqual(gzip.decompress(encoded),body);self.assertLess(len(encoded),len(body))
   else:self.assertNotIn(b'content-encoding',headers);self.assertEqual(encoded,body)
   if '/video/' in path:self.assertEqual(messages[0]['status'],206);self.assertEqual(headers[b'content-range'],b'bytes 0-15999/20000')
if __name__=='__main__':unittest.main()
