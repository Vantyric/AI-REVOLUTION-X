import server as s
from train import *
import http.client,threading,re,json
def check():
 s.load()
 assert s.params==1001440
 service=s.ThreadingHTTPServer(('127.0.0.1',0),s.Handler)
 threading.Thread(target=service.serve_forever,daemon=True).start()
 def call(mode,q,auth=True):
    con=http.client.HTTPConnection(*service.server_address,timeout=30)
    headers={'Host':'localhost:8742','Origin':'http://localhost:8742'}
    if auth:headers['X-Local']=s.nonce
    con.request('POST','/run',json.dumps(dict(mode=mode,q=q)),headers)
    res=con.getresponse();z=res.read();con.close()
    if not auth:assert res.status==403;return
    events=[json.loads(v)for v in z.splitlines()]
    assert res.status==200 and events[-1]['parameters']>0
    return ''.join(v.get('delta','')for v in events)
 call('Independent','Hello',False)
 for q in ['Hello','شلونك؟','مرحبا']:
    ans=call('Independent',q);print(q,ans);assert ans==reply(s.model,s.abc,[q],s.L,112)[0] and ans
 assert call('Tools','81 + 9')=='90'
 print('Local HTTP checks OK');service.shutdown();service.server_close()
if __name__=='__main__':check()
