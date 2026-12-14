"""Small model-only diagnostic probes and explicit replicates. No acceptance here."""
from rx_v12_train import *
def causal_cases():
    rows=[];rng=random.Random(12041)
    for i in range(6):
        a,b=rng.sample(range(11,89),2);h=rng.randint(3,8)
        for name,f in [
            ('math',lambda x,n:(f'{n} has {x} and gets {b} more. Total?',x+b,sum([x,b]))),
            ('trace',lambda x,n:(f'Python output. {n}={x}; print({n}*2-{h})',2*x-h,x+x-h)),
            ('logic',lambda x,n:(f'For case {n}, is {x} odd? 1 if yes, 0 if no.',x%2,int(bool(x&1)))),
            ('relation',lambda x,n:(f'{n} is {x} years older than Jo. Jo is {b}. Age of {n}?',b+x,sum([x,b]))),
            ('arabic',lambda x,n:(f'لدى {n} عدد من الكتب يساوي {x}، تبرع منها بـ {h}. كم بقي؟',x-h,sum([x,-h]))),
            ('iraqi',lambda x,n:(f'ويا {n} {x} قلم، انطوه بعد {h}، شكد صار عنده؟',x+h,sum([x,h]))),
            ('planning',lambda x,n:(f'Job {n} starts at minute {x}. Duration {b}. Finish minute?',x+b,sum([x,b]))),
            ('symbol',lambda x,n:(f'For symbol {n}, T(z)=3z. T({x})?',x*3,x+x+x))]:
            for j in range(3):
                x=a+int(j==2)
                alias=(['سالم','علي'] if name in ['arabic','iraqi'] else ['Sam','Ali'])[int(j==1)]
                p,y,v=f(x,alias)
                assert y==v
                rows.append(dict(id=f'pair-{name}-{i}-{j}',domain=name,family=name,prompt=p+' Integer only. Do not explain.',answer=str(y)))
            assert rows[-1]['answer']!=rows[-2]['answer']==rows[-3]['answer']
    return rows
def load_step(m,p):
    st=read(p);file=p.parent/st['weights']
    assert sha(file)==st['weights_sha256']
    values=mx.load(str(file));assert set(values)==set(param(m))
    setp(m,values)
def contract(tok):
    rows=read(P/'dev.json')[:80]
    return [dict(r,prompt=r['prompt']+(' Return the expression only, no explanation.' if r['domain']=='code' else ' Write one integer only. No explanation.')) for r in rows]
if __name__=='__main__':
    m,tok=setup();m.freeze()
    for what in sys.argv[1:]:
        mx.reset_peak_memory()
        if what=='base':
            probes=causal_cases();save(P/'interventions.json',probes)
            generate(m,tok,probes,'direct',P/'qwen-pairs.json')
            generate(m,tok,contract(tok),'direct',P/'inline.json')
        elif what=='attach':
            mx.random.seed(1212)
            linear_to_lora_layers(m,4,dict(rank=8,scale=8.,dropout=0.))
        elif what in ('v11','replay'):
            path=Path('runtime/v11/screen/all-1111/step-000040.state.json') if what=='v11' else P/'replay-1212/step-000024.state.json'
            load_step(m,path)
            generate(m,tok,read(P/'dev.json'),'direct',P/f'{what}-full.json')
        elif what.isdigit():
            # Fresh draw of LoRA factors via the same constructor and a fresh model.
            del m;mx.clear_cache()
            m,tok=load(read('runtime/v11/model-paths.json')['base']);m.freeze();mx.random.seed(int(what))
            linear_to_lora_layers(m,4,dict(rank=8,scale=8.,dropout=0.))
            init=param(m);mx.eval(init)
            run(m,tok,'replay',int(what),init)
        else:raise ValueError(what)
