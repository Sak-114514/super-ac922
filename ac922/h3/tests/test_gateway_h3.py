import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
try:
 from fastapi import FastAPI
 from fastapi.testclient import TestClient
 from service import gateway_h3
except ImportError:
 FastAPI=None

@unittest.skipIf(FastAPI is None,'tested in the existing server gateway environment')
class GatewayTests(unittest.TestCase):
 def test_auth_json_forwarding_and_complete_artifact(self):
  class Reply:
   status_code=200
   headers={'content-type':'application/json'}
   content=b'{"ok":true}'
   def json(self):return {'stage':'done','artifact':str(artifact)}
  class Client:
   calls=[]
   def __init__(self,*a,**kw):pass
   async def __aenter__(self):return self
   async def __aexit__(self,*args):pass
   async def request(self,method,url,**kw):self.calls.append((method,url,kw));return Reply()
   async def get(self,url,**kw):return Reply()
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);token=root/'token';token.write_text('internal-test')
   artifact=root/'job1/post/test.mp4';artifact.parent.mkdir(parents=True);artifact.write_bytes(b'mp4-test'*100000)
   app=FastAPI();gateway_h3.install_h3_routes(app,lambda:{'external-test':'admin'})
   with patch.object(gateway_h3,'TOKEN_FILE',token),patch.object(gateway_h3,'JOBS',root),patch.object(gateway_h3.httpx,'AsyncClient',Client):
    client=TestClient(app);headers={'Authorization':'Bearer external-test','Idempotency-Key':'once'}
    self.assertEqual(client.get('/h3/healthz').status_code,401)
    result=client.post('/h3/v1/jobs',json={'profile':'larry-t2v544'},headers=headers)
    self.assertEqual(result.status_code,200);self.assertTrue(result.json()['ok'])
    method,url,kw=Client.calls[-1];self.assertEqual(url,'http://127.0.0.1:8765/v1/jobs')
    self.assertEqual(kw['headers']['X-API-Token'],'internal-test');self.assertEqual(kw['headers']['idempotency-key'],'once')
    video=client.get('/h3/v1/jobs/job1/artifact',headers=headers)
    self.assertEqual(video.content,artifact.read_bytes());self.assertEqual(int(video.headers['content-length']),artifact.stat().st_size)
    ranged=client.get('/h3/v1/jobs/job1/artifact',headers={**headers,'Range':'bytes=0-15'})
    self.assertEqual(ranged.status_code,206);self.assertEqual(ranged.content,artifact.read_bytes()[:16])
