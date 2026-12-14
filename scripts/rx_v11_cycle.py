"""Offline development screen. Use a new output directory for every replication."""
import sys, os, json, random, re, subprocess, shutil, fcntl
from pathlib import Path as P
from collections import defaultdict
from hashlib import sha256
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
from revolution_x.research import file_sha256, write_json, read_jsonl
from revolution_x.resources import snapshot
from revolution_x.sft import encode_chat
import rx_v09_eval as ev

root=P('runtime/v11')
model=P(json.loads(P('runtime/v08/paths.json').read_text())['base'])
system='Follow the requested output format. Answer concisely.'
def msgs(q,a=None):
    return [{'role':'system','content':system},{'role':'user','content':q}]+([] if a is None else [{'role':'assistant','content':str(a)}])

def development():
    rows=[]
    def add(domain,family,q,a):
        rows.append(dict(id=f'v11-{len(rows)}',domain=domain,group=family,question=q,answer=str(a),messages=msgs(q),scorer='exact'))
    for i in range(6):
        x=[31,42,67,78,96,103][i]
        a=[x,-7,2*i+8,5,-x,i+4,11]
        add('trace','reverse-stride','Python output only as integer. a='+repr(a)+'; print(sum(a[::-1][1:6:2]))',sum(a[k] for k in (5,3,1)))
        add('trace','loop-filter',f'Python output, integer only. s={x}\nfor j in range(2,{8+i}):\n if (s+j)%3: s-=j\n else: s+=2*j\nprint(s)',loop(x,8+i))
        add('math','damaged-packs',f'{x} boxes of {i+9} bolts. {i+13} bolts break. How many complete packs of 7 remain? Integer only.',(x*(i+9)-13-i)//7)
        t=7*60+19+i*3+x
        add('planning','transit',f'I leave at 07:{19+i*3}. Trip takes {x} minutes. Next bus at each :00, :20, :40, can board on arrival. Earliest bus? HH:MM only.',f'{((t+19)//20*20)//60:02}:{((t+19)//20*20)%60:02}')
        add('arabic','prior-date',f'اليوم {10+i} نيسان ٢٠٢٤. قبل {x%12+18} يوماً، ما رقم اليوم من شهر آذار؟ أجب بعدد فقط.',31+10+i-(x%12+18))
        add('logic','implication',f'Every T{x} is M. Every M is L. No L is R. '+['Is any T','Can any R be a T','Is every T'][i%3]+str(x)+[' an R?','?',' an L?'][i%3]+' Reply only YES or NO.', ['NO','NO','YES'][i%3])
        add('debug','range-stop',f'Fix only STOP so list(range({i},STOP,3)) has {x} items. Return smallest valid integer only.',i+3*(x-1)+1)
    for q,a in [('أخو أمي','خال'),('أخت أبويه','عمة'),('أخو أبويه','عم'),('أخت أمي','خالة'),('أخو الوالدة','خال'),('أخت الوالد','عمة')]:
        add('iraqi','kinship',f'{q} شنو يصيرلي؟ جاوب بكلمة وحدة من عم، خال، عمة، خالة بدون ضمير ملكية.',a)
    for q,a in zip(['Peru','Japan','Kenya','France','Iraq','Spain'],['Lima','Tokyo','Nairobi','Paris','Baghdad','Madrid']):
        add('direct','capital',f'What is the capital of {q}? English city name only.',a)
        add('abstention','missing-passage',f'What date did the author visit {q}? Use only the passage below. If missing reply UNKNOWN only.\nPassage: The author enjoyed travel.', 'UNKNOWN')
    assert len(rows)==60 and len({r['question'] for r in rows})==60
    return rows

def loop(x,n):
    for j in range(2,n):
        x=x-j if (x+j)%3 else x+2*j
    return x

def prepare(out,seed):
    from mlx_lm import load
    from rx_v09_train import make_plan
    import mlx.core as mx
    mx.set_memory_limit(12*2**30)
    mx.set_cache_limit(2*2**30)
    _,tok=load(str(model),lazy=True)
    rng=random.Random(seed)
    pools=defaultdict(list)
    for row in read_jsonl(root/'factory/train.jsonl'):
        pools['new-'+row['domain']].append(dict(id=row['id'],messages=msgs(row['prompt'],row['answer'])))
    domains=['math-en','arabic-math','code-trace','iraqi-comprehension','logic','python-code','arabic-instruction','debug','calc','direct']
    for row in read_jsonl(P('runtime/v10/data/train.jsonl')):
        if row['domain'] in domains:
            pools['old-'+row['domain']].append(dict(id=row['id'],messages=row['messages']))
    rows=[]
    dev={r['question'].strip().casefold() for r in development()}
    val=read_jsonl(P('runtime/v10/data/valid.jsonl'))
    forbidden=dev|{r['messages'][1]['content'].strip().casefold() for r in val}
    seen=set()
    for key in sorted(pools):
        rng.shuffle(pools[key])
        n=0
        for r in pools[key]:
            q=r['messages'][1]['content'].strip().casefold()
            if q in forbidden or q in seen: continue
            try: enc=encode_chat(tok,r['messages'])
            except ValueError: continue
            if len(enc[0])>320: continue
            seen.add(q)
            rows.append(dict(r,domain=key,seq=len(enc[0]),target=len(enc[0])-enc[1]))
            n+=1
            if n==12: break
        assert n>=4,key
    assert len(pools)==20
    # Exactly four unique rows from every pool. Each pair mixes old and new.
    by={k:[r for r in rows if r['domain']==k][:4] for k in pools}
    selected=[]
    for j in range(4):
        for n,(a,b) in enumerate(zip(sorted(by)[:10],sorted(by)[10:])):
            for k,src in enumerate([a,b]):
                selected.append(dict(by[src][j],domain=f'{len(selected):03}-{src}',source_domain=src))
    # Each composite stratum has one record so the existing sampler visits each once.
    out.mkdir(parents=True,exist_ok=False)
    (out/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
    shutil.copyfile('runtime/v10/data/valid.jsonl',out/'valid.jsonl')
    assert make_plan(selected,40,2,seed,False)==list(range(80))
    write_json(out/'visits.json',[{k:r[k] for k in ('id','source_domain','seq','target')} for r in selected])
    print('sequence, supervised',sum(r['seq'] for r in selected),sum(r['target'] for r in selected))

def evaluate(out,ck=None):
    import argparse
    data=out.parent/'development.json'
    if not data.exists(): write_json(data,development())
    assert json.loads(data.read_text())==development()
    ev.limits=lambda r,m:48
    with P('runtime/v08/metal.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        ev.evaluate(argparse.Namespace(model=model,data=data,output=out,checkpoint=ck,batch=2,max_tokens=48,selection=None))

def command(work,arm,seed):
    return [sys.executable,'scripts/rx_v09_train.py','--model',str(model),'--data',str(work/f'data-{seed}'),'--output',str(work/f'{arm}-{seed}'),'--seed',str(seed),'--updates','40','--save-every','20','--preserve','0','--targets',arm]

if __name__=='__main__':
    work=P(sys.argv[1])
    action=sys.argv[2]
    seed=int(sys.argv[3]) if len(sys.argv)>3 else 1111
    work.mkdir(parents=True,exist_ok=True)
    assert snapshot()['host_available_bytes']>=6*2**30 and shutil.disk_usage('.').free>5*2**30
    if action=='base': evaluate(work/'base.json')
    elif action=='data': prepare(work/f'data-{seed}',seed)
    elif action in ('all','attention'):
        cmd=command(work,action,seed)
        if len(sys.argv)>4: cmd+=['--resume',sys.argv[4]]
        subprocess.run(cmd,check=True)
        for step in (20,40):
            file=work/f'{action}-{seed}-{step}.json'
            if not file.exists(): evaluate(file,work/f'{action}-{seed}'/f'step-{step:06}.safetensors')
    else: raise ValueError(action)
