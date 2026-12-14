"""Exploratory C after two A code failures with trailing Final.
Predict Result suffix transfer if the label itself is learned. Recovery requires
28/28 raw. Preserve all normal eligibility gates. One 40-update run only."""
import json,sys,shutil,fcntl,subprocess,re
from pathlib import Path as P
from rx_v11_cycle import model,read_jsonl,write_json,encode_chat,snapshot
from rx_v09_public_code import score

def prep(w):
    import mlx.core as mx
    from mlx_lm import load
    assert snapshot()['host_available_bytes']>=6*2**30 and shutil.disk_usage('.').free>5*2**30
    mx.set_memory_limit(12*2**30)
    mx.set_cache_limit(2*2**30)
    _,tok=load(str(model),lazy=True)
    data=w/'data-1111'
    dest=w/'marker/data-1111'
    rows=read_jsonl(data/'train.jsonl')
    changed=0
    for r in rows:
        for m in r['messages']:
            m['content']=m['content'].replace('Final:','Result:')
        changed+=int('Result:' in r['messages'][-1]['content'])
        ids,start=encode_chat(tok,r['messages'])
        r.update(seq=len(ids),target=len(ids)-start)
    assert changed==16
    dest.mkdir(parents=True,exist_ok=False)
    (dest/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    shutil.copyfile(data/'valid.jsonl',dest/'valid.jsonl')
    write_json(dest/'visits.json',[{k:r[k] for k in ('id','source_domain','seq','target')} for r in rows])
    for stem in ('base','code-base'):
        for suffix in ('.json','.progress.jsonl'):
            shutil.copyfile(w/(stem+suffix),dest.parent/(stem+suffix))
    print('C tokens',sum(r['seq'] for r in rows),sum(r['target'] for r in rows),flush=True)

def audit(w):
    out={}
    for name in ['code-base','code-all-1111','code-attention-1111','marker/code-all-1111']:
        rows=json.loads((w/(name+'.json')).read_text())['items']
        cases=json.loads((w/'code.json').read_text())
        fixes=[]
        for r,c in zip(rows,cases,strict=True):
            assert r['id']==c['id']
            if not r['correct']:
                split=re.split(r'(?m)^(Final|Result):',r['prediction'],maxsplit=1)
                fixes.append(dict(id=r['id'],suffix=split[1] if len(split)>1 else None,
                    recovered=bool(len(split)>1 and score(split[0],c['answer'],c['tests']))))
        out[name]=fixes
    write_json(w/'format-audit.json',out)
    print(out)
if __name__=='__main__':
    w=P(sys.argv[1])
    with P('runtime/v08/metal.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        prep(w)
    for script in ['cycle','probe']:
        subprocess.run([sys.executable,'-u',f'scripts/rx_v11_{script}.py',str(w/'marker'),
                        'all' if script=='cycle' else 'all-1111'],check=True)
    audit(w)
