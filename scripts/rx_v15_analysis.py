"""Read-only analysis of local generations. No locked evaluation access."""
from rx_v15_common import *
from rx_v15_core import route,Router
from rx_v15_bank import grade
def outputs(key):
    z=records(P/key/'output.jsonl');assert len(z)==len(set(a['id'] for a in z))
    assert len(z)==read(P/key/'result.json')['n']
    return {r['id']:r for r in z}
def compare():
    from rx_v14_runtime import OmegaChat
    bot=OmegaChat();bot.scratch()
    rows=[];route_details=[]
    for bank in ('dev','more','extra','pilot'):
        a=read(P/f'{bank}.json')
        for model in (['4'] if bank=='pilot' else ['4','9']):
            out=outputs(model+'-'+bank)
            assert set(out)=={r['id'] for r in a}
            for r in a:
                v=out[r['id']];domain=r['domain'];f=r['family']
                if domain=='open':continue
                def store(mode,text,t=0.,changed=False):
                    hit,semantic=grade(r,text)
                    rows.append(dict(bank=bank,style=r['style'],domain=domain,family=f,id=r['id'],model=model if mode!='independent' else 'genesis',
                       mode=mode,correct=hit,extracted=semantic,via_tool=int(changed),route_s=t,base_tokens=v['n'] if mode!='independent' else '',
                       base_finish=v['finish'] if mode!='independent' else '',base_ttft=v['ttft'] if mode!='independent' else '',base_done=v['done'] if mode!='independent' else ''))
                store('base',v['text'])
                for k,t in list(v['prefix'].items())+[('1s',v['second'])]:store('prefix-'+k,t)
                if bank not in ('dev','pilot'):continue
                for method in ('fixed','learned','hybrid'):
                    t=clock()
                    if method=='hybrid':z=route(r['text'])
                    else:z=bot.router.answer(r['text'],method=='learned',(1,))
                    store(method,z['text'] if z else v['text'],clock()-t,bool(z))
                if model=='4':
                    t=clock();raw=bot.raw(r['text'])
                    store('independent',raw or '',clock()-t,bool(raw))
    return rows
def bound(rows,mode,model='4',bank='dev',metric='correct',against=None):
    grouped=collections.defaultdict(list);other={}
    for r in rows:
        if r['bank']==bank and r['model']==(against or model) and r['mode']=='base':other[r['id']]=r[metric]
    for r in rows:
        if r['bank']==bank and r['model']==model and r['mode']==mode:grouped[r['family']].append(r[metric]-other[r['id']])
    delta=np.array(list(grouped.values()));n=delta.size;k=delta.shape[1];mu=delta.mean()
    rng=np.random.default_rng(1501)
    boot=rng.choice(delta.mean(1),(10000,len(delta)),replace=True).mean(1)
    var=delta.mean(1).var(ddof=1)
    return dict(n=n,k=k,families=len(grouped),wins=int((delta>0).sum()),losses=int((delta<0).sum()),delta=100*mu,
                ci=(100*np.quantile(boot,[.025,.975])).tolist(),planning_families=math.ceil(2.802**2*var/.05**2))
def summary(rows):
    keys=sorted(set((r['bank'],r['style'],r['model'],r['mode']) for r in rows));res=[]
    for key in keys:
        v=[r for r in rows if (r['bank'],r['style'],r['model'],r['mode'])==key]
        n=len(v);hits=sum(r['correct'] for r in v)
        res.append(dict(zip(('bank','style','model','mode'),key),n=n,correct=hits,percent=100*hits/n,extracted=sum(r['extracted'] for r in v),
             intervened=sum(r['via_tool'] for r in v),routing_s=sum(r['route_s'] for r in v)))
    return res
def reproduce():
    from rx_v12_data import expr
    a=[];b=[]
    for j in range(192):
        x=17+j;y=13+(j*11)%49;z=(j*17)%53
        e=[f'({x}*{y}+{z})%10',f'({x}*{y}-{z})%10',f'({x}+{y}*{z})%10'][j%3]
        v=expr(e,0)
        a.append([f'Claim: {e} is {(v+1+j%8)%10}. Correct it. Return the true remainder.',v,e])
    for j in range(32):
        x=31+3*j;y=j+11
        b.append([f'Find the units digit of the sum of the squares of {x} and {y}.',(x*x+y*y)%10])
    for key,data in [('teach',a),('transfer',b)]:
        f=P/(key+'.json')
        if f.exists():assert data==read(f)
        else:save(f,data)
    if not (P/'9-teach/result.json').exists():return
    u,v=outputs('4-teach'),outputs('9-teach')
    pos=[r for i,r in enumerate(a) if v[str(i)]['text'].strip()==str(r[1]) and u[str(i)]['text'].strip()!=str(r[1])]
    assert len(pos)>0
    f=P/'verified.json'
    if f.exists():assert read(f)==(pos*96)[:96]
    else:save(f,(pos*96)[:96])
if __name__=='__main__':
    reproduce()
    if 'data' not in sys.argv:
        rows=compare();save(P/'scored.json',rows)
        res=summary(rows);save(P/'summary.json',res)
        intervals={m+'-'+mth+'-'+field:bound(rows,mth,m,metric=field) for m in ['4','9'] for mth in ['hybrid','fixed','learned'] for field in ['correct','extracted']}
        intervals['9v4']=bound(rows,'base','9',against='4')
        intervals['pilot']=bound(rows,'hybrid','4','pilot')
        save(P/'paired.json',intervals)
        for v in res:
            if v['mode'] in ['base','hybrid','independent']:print(v['bank'],v['style'],v['model'],v['mode'],v['n'],v['correct'],v['extracted'])
