"""Secondary exposed code/retention and inference probes. No sealed sets."""
import os, sys, fcntl, json, time, statistics, shutil, resource
from copy import deepcopy
from pathlib import Path as P
from revolution_x.research import write_json
from rx_v11_cycle import model, ev, root, snapshot
from rx_v09_train import check_resources
from rx_v09_public_code import score
from rx_v08_cache_diagnose import generate,cache_hash
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
import mlx.core as mx

def code(work,arm):
    import argparse
    # Complete development functions ordered in pairs, evaluated under the same budget.
    rows=[]
    for version,rel in [('v10','data/development.json'),('v09','development-pilot.json')]:
        for row in json.loads(P(f'runtime/{version}/{rel}').read_text()):
            if row['scorer']=='code': rows.append(row)
    assert len(rows)==28
    path=work/'code.json'
    if not path.exists(): write_json(path,rows)
    assert json.loads(path.read_text())==rows
    ev.grade=lambda r,t:score(t,r['answer'],r['tests'])
    ck=None if arm=='base' else work/arm/'step-000040.safetensors'
    ev.evaluate(argparse.Namespace(model=model,data=path,output=work/f'code-{arm}.json',checkpoint=ck,batch=2,max_tokens=384,selection=None))

def cache(work):
    initial=snapshot()
    assert initial['host_available_bytes']>=6*2**30
    mx.set_memory_limit(12*2**30)
    mx.set_cache_limit(2*2**30)
    tick=time.perf_counter()
    m,tok=load(str(model))
    m.eval()
    mx.eval(m.parameters())
    load_time=time.perf_counter()-tick
    rows=[]
    setup=[]
    for n in [12,48,96]:
        sysmsg={'role':'system','content':'Use this catalog. Return the requested integer alone.\n'+'\n'.join(f'K{i} = {i*37+201}.' for i in range(n))}
        pre=tok.apply_chat_template([sysmsg],tokenize=True,return_dict=False)
        c=make_prompt_cache(m)
        tick=time.perf_counter()
        m(mx.array([pre]),cache=c)
        mx.eval([layer.state for layer in c])
        setup.append(dict(prefix=len(pre),seconds=time.perf_counter()-tick))
        digest=cache_hash(c)
        for j in range(12):
            i=(j*5+3)%n
            prompt=['Value of K{}?','ما رقم K{}؟','Look up K{}.','شكد قيمة K{}؟'][j%4].format(i)
            ids=tok.apply_chat_template([sysmsg,{'role':'user','content':prompt}],tokenize=True,return_dict=False,add_generation_prompt=True)
            assert ids[:len(pre)]==pre
            row=dict(n=n,j=j,prefix=len(pre),expected=str(i*37+201))
            for mode in (['full','reuse'] if j%2==0 else ['reuse','full']):
                tick=time.perf_counter()
                copy=deepcopy(c) if mode=='reuse' else None
                cost=time.perf_counter()-tick
                a=generate(m,tok,ids[len(pre):] if copy else ids,copy)
                for k in ['first_seconds','full_seconds']: a[k]+=cost
                row[mode]=a
            row.update(unchanged=cache_hash(c)==digest,parity=row['full']['tokens']==row['reuse']['tokens'],resources=check_resources(initial))
            rows.append(row)
        print(n,'done',flush=True)
    report=dict(rows=rows,setup=setup,load_s=load_time,peak=mx.get_peak_memory(),cpu_s=time.process_time(),
                parity=sum(r['parity'] for r in rows),stable=all(r['unchanged'] for r in rows))
    for mode in ['full','reuse']:
        report[mode]={key:statistics.median(r[mode][key] for r in rows) for key in ['first_seconds','full_seconds','decode_tps']}
        report[mode].update(correct=sum(r[mode]['text']==r['expected'] for r in rows),
            rps=len(rows)/sum(r[mode]['full_seconds'] for r in rows),first_request=rows[0][mode]['full_seconds'])
    write_json(work/'cache.json',report)

if __name__=='__main__':
    work=P(sys.argv[1])
    assert shutil.disk_usage('.').free>5*2**30
    with P('runtime/v08/metal.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if sys.argv[2]=='cache': cache(work)
        else:
            assert sys.argv[2] in ('base','all-1111','attention-1111')
            code(work,sys.argv[2])
