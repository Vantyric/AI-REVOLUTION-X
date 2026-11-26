"""Exercise the installed wheel and real local MLX model through loopback HTTP."""
import json
import os
from pathlib import Path
import threading
from time import perf_counter
import urllib.request
from wsgiref.simple_server import make_server, WSGIRequestHandler
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')

from revolution_x.serving import application, load_backend
from revolution_x.research import file_sha256, write_json
from revolution_x.resources import snapshot
from rx_v08_eval import grade


class Quiet(WSGIRequestHandler):
    def log_message(self, *args):
        pass


def main():
    import mlx.core as mx
    import revolution_x
    output=Path('reports/v08/wheel-real-model-http.json')
    if output.exists():raise FileExistsError(output)
    assert 'wheel-review' in str(Path(revolution_x.__file__).resolve()), 'Use the installed review wheel'
    initial=snapshot()
    if initial['host_available_bytes']<6*2**30:raise RuntimeError('Insufficient reclaimable memory')
    mx.set_memory_limit(12*2**30);mx.set_cache_limit(2*2**30)
    base=json.loads(Path('runtime/v08/paths.json').read_text())['base']
    tick=perf_counter()
    inference=load_backend('mlx',base,1024)
    load_seconds=perf_counter()-tick
    app=application('mlx',inference)
    server=make_server('127.0.0.1',0,app,handler_class=Quiet)
    worker=threading.Thread(target=server.serve_forever,daemon=True)
    worker.start()
    cases=[
        {'id':'math','question':'أجب بالعدد فقط: كان لدي 17 قلماً، اشتريت 8 ثم أعطيت 6. كم بقي؟','answer':'19','scorer':'number'},
        {'id':'arabic','question':'ما معنى العبارة العراقية «دزلي الملف»؟ أجب بجملة عربية قصيرة.','answer':'manual-review-required','scorer':'human'},
        {'id':'code','question':'Write only a Python function triple(n) that returns n multiplied by three.','answer':'triple','scorer':'code',
         'entry_point':'triple','tests':['assert triple(4) == 12','assert triple(-7) == -21','assert triple(0) == 0']},
    ]
    results=[]
    try:
        for case in cases:
            payload=json.dumps({'prompt':case['question'],'use_tools':False}).encode()
            request=urllib.request.Request('http://127.0.0.1:'+str(server.server_port)+'/v1/answer',
                data=payload,headers={'Content-Type':'application/json'})
            tick=perf_counter()
            with urllib.request.urlopen(request,timeout=120) as response:
                status=response.status
                answer=json.loads(response.read())
            assert status==200 and answer['backend']=='mlx' and answer['source'].startswith('model')
            results.append({'id':case['id'],'question':case['question'],'status':status,'response':answer,
                'request_seconds':perf_counter()-tick,
                'machine_correct':None if case['scorer']=='human' else grade(case,answer['answer'])})
            print(case['id'],status,results[-1]['machine_correct'],flush=True)
    finally:
        server.shutdown();server.server_close();worker.join(timeout=5)
    assert not worker.is_alive()
    write_json(output,{'model_revision':Path(base).name,'adapter':None,'output_budget':1024,
        'wheel_sha256':file_sha256(Path('runtime/v08/wheel-final/ai_revolution_x-0.8.0-py3-none-any.whl')),
        'load_seconds':load_seconds,'cases':results,'closed_server':True,
        'peak_mlx_bytes':mx.get_peak_memory(),'resources_initial':initial,'resources_final':snapshot(),
        'purpose':'Installed-wheel real-model HTTP interoperability; three authored smoke requests, not a capability benchmark.'})


if __name__=='__main__':
    import fcntl
    with Path('runtime/v08/metal.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
