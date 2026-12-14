"""Offline counterfactual routing traces with observable log probabilities."""
from rx_v12_data import *
import os,time,subprocess,fcntl,shutil,sys
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
from rx_v09_train import mx,load,check_resources,snapshot,git_commit,linear_to_lora_layers,tree_flatten
from mlx_lm import batch_generate
G=2**30
def health():
    v=check_resources(initial)
    v['disk']=shutil.disk_usage('.').free
    v['thermal']=subprocess.check_output(['pmset','-g','therm'],text=True,timeout=5)
    v['pressure']=subprocess.check_output(['memory_pressure','-Q'],text=True,timeout=5).strip()[-65:]
    v['peak']=mx.get_peak_memory()
    if v['disk']<20*G or v['peak']>12*G or time.monotonic()-start>3600 or re.search(r'(?:Speed_Limit|Scheduler_Limit)\s*=\s*(?!100\b)\d+|(?:Thermal_Level|Performance_Level)\s*=\s*[1-9]',v['thermal']):raise RuntimeError(v)
    return v
def setup():
    global initial,lock,start
    start=time.monotonic()
    lock=open('runtime/v08/metal.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    initial=snapshot()
    if initial['host_available_bytes']<6*G:raise RuntimeError('headroom')
    mx.set_memory_limit(12*G);mx.set_cache_limit(2*G)
    print(health(),flush=True)
    path=read('runtime/v11/model-paths.json')['base']
    assert Path(path).name==read('configs/v10/foundation-mlx.json')['revision']
    return load(path)
def generate(model,tok,rows,route,out,cap=64):
    model.eval()
    journal=out.with_suffix('.jsonl')
    if out.exists():raise FileExistsError(out)
    traces=[json.loads(l) for l in journal.read_text().splitlines()] if journal.exists() else []
    assert [r['id'] for r in traces]==[r['id'] for r in rows[:len(traces)]]
    observations=[health()]
    for i in range(len(traces),len(rows),4):
        batch=rows[i:i+4]
        inputs=[tok.apply_chat_template(messages(r,route),tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False) for r in batch]
        t=time.monotonic()
        resp=batch_generate(model,tok,inputs,max_tokens=cap,completion_batch_size=4,prefill_batch_size=4,return_token_ids=True,return_logprobs=True)
        duration=time.monotonic()-t
        with journal.open('a') as f:
            for r,x,y,ids,lp in zip(batch,inputs,resp.texts,resp.token_ids,resp.logprobs,strict=True):
                rec=dict(id=r['id'],text=y,tokens=ids,logp=lp,n_in=len(x),n=len(ids),seconds=duration/len(batch))
                f.write(json.dumps(rec,ensure_ascii=False)+'\n');traces.append(rec)
        if i%32==0:observations.append(health())
    grades=[dict(id=r['id'],domain=r['domain'],family=r['family'],**judge(r,t['text'],route)) for r,t in zip(rows,traces,strict=True)]
    save(out,dict(cap=cap,git=git_commit(),source=sha(__file__),evaluator=sha('scripts/rx_v12_data.py'),data=hashlib.sha256(json.dumps(rows).encode()).hexdigest(),raw=sha(journal),route=route,grades=grades,resources=observations+[health()]))
    print(out.name,sum(g['primary'] for g in grades),len(grades),round(sum(t['seconds'] for t in traces),2),flush=True)
if __name__=='__main__':
    model,tok=setup()
    for a in sys.argv[1:]:
        split,route=a.split('-')
        generate(model,tok,read(P/(split+'.json')),route,P/('base-'+a+'.json'))
