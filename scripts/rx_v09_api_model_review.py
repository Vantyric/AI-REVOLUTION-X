"""Installed v0.9 wheel over real loopback HTTP with separate model/tool smoke cases."""
import json
import os
from pathlib import Path
import threading
from time import perf_counter
import urllib.request
import urllib.error
from wsgiref.simple_server import make_server, WSGIRequestHandler
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
from revolution_x.serving import application,load_backend
from revolution_x.research import file_sha256,write_json
from revolution_x.resources import snapshot
from rx_v09_eval import grade
from rx_v09_public_code import score as os_code_score

class Quiet(WSGIRequestHandler):
    def log_message(self,*args):pass

def main():
    import mlx.core as mx
    import revolution_x
    output=Path('reports/v09/wheel-real-model-http.json')
    if output.exists():raise FileExistsError(output)
    assert 'v09/wheel-review/' in str(Path(revolution_x.__file__).resolve())
    assert revolution_x.__version__=='0.9.0'
    initial=snapshot()
    if initial['host_available_bytes']<6*2**30:raise RuntimeError('Insufficient reclaimable memory')
    mx.set_memory_limit(12*2**30);mx.set_cache_limit(2*2**30)
    base=json.loads(Path('runtime/v08/paths.json').read_text())['base']
    tick=perf_counter();inference=load_backend('mlx',base,1024);load_seconds=perf_counter()-tick
    server=make_server('127.0.0.1',0,application('mlx',inference,max_requests_per_minute=4),handler_class=Quiet)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    origin='http://127.0.0.1:'+str(server.server_port)
    def post(prompt,tools=False):
        request=urllib.request.Request(origin+'/v1/answer',data=json.dumps({'prompt':prompt,'use_tools':tools}).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=120) as response:return response.status,json.loads(response.read())
    cases=[
        {'id':'math','question':'أجب بالعدد فقط: كان لدي 17 قلماً، اشتريت 8 ثم أعطيت 6. كم بقي؟','answer':'19','scorer':'number'},
        {'id':'arabic','question':'ما معنى العبارة العراقية «دزلي الملف»؟ أجب بجملة عربية قصيرة.','scorer':'human'},
        {'id':'code','question':'Write only a Python function triple(n) that returns n multiplied by three.','answer':'triple','scorer':'code','tests':['assert triple(4)==12','assert triple(-7)==-21','assert triple(0)==0']},
    ];results=[];checks={}
    try:
        with urllib.request.urlopen(origin+'/healthz') as response:
            health=json.loads(response.read());checks['health_version']=health['version'];assert health['version']=='0.9.0'
        for asset in ('/','/app.js','/app.css'):
            with urllib.request.urlopen(origin+asset) as response:
                checks[asset]=response.status;assert response.status==200 and response.read()
        for case in cases:
            tick=perf_counter();status,response=post(case['question'])
            assert status==200 and response['backend']=='mlx' and response['source'].startswith('model')
            correct=None if case['scorer']=='human' else (os_code_score(response['answer'],case['answer'],case['tests']) if case['scorer']=='code' else grade(case,response['answer']))
            results.append({'id':case['id'],'question':case['question'],'response':response,'status':status,'machine_correct':correct,'request_seconds':perf_counter()-tick})
        status,response=post('17 + 8 - 6',True)
        assert status==200 and response['source']=='verified-arithmetic-tool' and response['answer']=='19'
        checks['explicit_tool_response']=response
        try:post('1 + 1',True)
        except urllib.error.HTTPError as error:
            assert error.code==429 and int(error.headers['Retry-After'])>=1
            checks['rate_limit_status']=error.code
        else:raise AssertionError('Rate limit missing')
    finally:
        server.shutdown();server.server_close();thread.join(timeout=5)
    assert not thread.is_alive()
    write_json(output,{'wheel_sha256':file_sha256('runtime/v09/wheel/ai_revolution_x-0.9.0-py3-none-any.whl'),
        'version':revolution_x.__version__,'installed_module':str(Path(revolution_x.__file__).resolve()),
        'model_revision':Path(base).name,'adapter':None,'load_seconds':load_seconds,'max_new_tokens':1024,
        'checks':checks,'cases':results,'closed_server':True,'peak_mlx_bytes':mx.get_peak_memory(),
        'resources_initial':initial,'resources_final':snapshot(),
        'scope':'Three real model smoke requests and one explicit calculator request; no benchmark improvement claim. Iraqi gloss needs human review.'})
    print('Installed wheel HTTP checks passed; machine cases:',[(r['id'],r['machine_correct']) for r in results],flush=True)

if __name__=='__main__':
    import fcntl
    with Path('runtime/v08/metal.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);main()
