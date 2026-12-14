"""Recount raw journals, component controls and checkpoints into a portable registry."""
from rx_v12_route import *
import csv,sys,subprocess,statistics as st,importlib.metadata as meta
D=P/'HANDOVER'
rows=[];episodes={};diagnostic={}
def score(tag,metric,v,ref=None,groups=None):
    a=np.array(v,int);assert set(a)<=set([0,1])
    n=len(v);p=a.mean();z=1.96
    hw=z*math.sqrt(p*(1-p)/n+z*z/4/n**2)
    lo,hi=[100*(p+z*z/2/n+s*hw)/(1+z*z/n) for s in [-1,1]]
    ci=bounds(ref,a,groups) if ref is not None and groups is not None else None
    rows.append(dict(run=tag,metric=metric,correct=int(a.sum()),n=n,percent=100*p,wilson_iid_only_lo=lo,wilson_iid_only_hi=hi,
        delta_pp=100*(p-np.mean(ref)) if ref is not None else '',family_lo=ci[0] if ci else '',family_hi=ci[1] if ci else ''))
def journal(p):return [json.loads(x) for x in p.read_text().splitlines()]
def pilots(path,label,split='dev'):
    out=read(path);g=out['grades'];raw=journal(path.with_suffix('.jsonl'))
    assert sha(path.with_suffix('.jsonl'))==out['raw']
    items=read(P/(split+'.json'))[:len(g)]
    if label=='inline':
        for r in items:r['prompt']+=(' Return the expression only, no explanation.' if r['domain']=='code' else ' Write one integer only. No explanation.')
    assert out['data']==hashlib.sha256(json.dumps(items).encode()).hexdigest()
    for row,v,t in zip(items,g,raw,strict=True):
        assert t['id']==row['id']==v['id'] and t['n']==len(t['tokens'])
        assert all(v[k]==x for k,x in judge(row,t['text'],out['route']).items())
    x=[r['primary'] for r in g]
    a=read(P/'base-dev-direct.json')['grades'][:len(g)] if split=='dev' else g
    ref=[r['primary'] for r in a];gr=[r['family'] for r in g]
    score(label,'primary',x,ref,gr)
    for k in ('semantic','format'):score(label,k,[r[k] for r in g])
    domain={}
    for k in sorted(set(r['domain'] for r in g)):
        v=[r['primary'] for r in g if r['domain']==k]
        domain[k]=sum(v);score(label,k,v)
    lost=[r['id'] for r,b in zip(g,a) if b['primary'] and not r['primary']]
    ci=bounds(ref,x,gr)
    first=[judge(r,t['text'].strip().split('\n')[0])['primary'] for r,t in zip(items,raw)]
    p=np.array([math.exp(t['logp'][0]) if t['logp'] else 0 for t in raw])
    return dict(source=str(path),data=out['data'],git=out['git'],route=out['route'],n=len(x),primary=sum(x),semantic=sum(r['semantic'] for r in g),
        format=sum(r['format'] for r in g),domains=domain,losses=lost,firstline_posthoc=sum(first),truncated=sum(r['n']==out.get('cap',64) for r in raw),
        brier_first_token_proxy=float(np.mean((p-x)**2)),gain=100*(sum(x)-sum(ref))/len(x),ci=ci,tokens=sum(t['n'] for t in raw),
        seconds=sum(r['seconds'] for r in raw),peak=max(r['peak'] for r in out['resources']))
def qwen():
    for split,arms in [('mine',['direct']),('cal',['direct','short','long']),('dev',['direct','short','long'])]:
        for arm in arms:
            tag=f'base-{split}-{arm}';episodes[tag]=pilots(P/(tag+'.json'),tag,split)
    for label in ['v11-full','replay-full','inline','qwen-pairs']:
        episodes[label]=pilots(P/(label+'.json'),label,'interventions' if label=='qwen-pairs' else 'dev')
    for tag in ['placed-direct','matched-direct','budget-direct','budget-short']:
        split,route=tag.split('-')
        a=pilots(P/(tag+'.json'),tag,split)
        grades=read(P/(tag+'.json'))['grades']
        if split=='matched':
            diagnostic['matched']={d:sum(r['primary'] for r in grades if r['family']==d) for d in {r['family'] for r in grades}}
        else:
            ref=[r for r in read(P/f'base-dev-{route}.json')['grades'] if r['id'] in {g['id'] for g in grades}]
            assert [r['id'] for r in ref]==[r['id'] for r in grades]
            a['losses']=[v['id'] for v,b in zip(grades,ref) if b['primary'] and not v['primary']]
            a['ci']=bounds([r['primary'] for r in ref],[r['primary'] for r in grades],[r['family'] for r in grades])
            a['gain']=100*(a['primary']-sum(r['primary'] for r in ref))/len(grades)
            score(tag,'paired_control',[r['primary'] for r in grades],[r['primary'] for r in ref],[r['family'] for r in grades])
        episodes[tag]=a
    g=read(P/'qwen-pairs.json')['grades'];triples={}
    for i in range(0,len(g),3):
        a,b,c=g[i:i+3];d=a['domain']
        triples.setdefault(d,[0,0,0,0])
        for j,success in enumerate([a['primary'] and b['primary'],a['primary'] and c['primary'],all(x['primary'] for x in (a,b,c)),True]):
            triples[d][j]+=int(success)
    diagnostic['interventions']=triples
    for out in sorted(P.glob('*-12*/pilot.json')):
        root=out.parent;tag=root.name
        a=pilots(out,tag);res=read(root/'result.json');cfg=read(root/'recipe.json');events=journal(root/'log.jsonl')
        assert len(events)==cfg['steps'] and len(cfg['plan'])==2*len(events)
        assert all(sha(P/(k+'.json'))==h for k,h in cfg['data'].items())
        assert sum(cfg['targets'])==res['targets']
        for f in root.glob('*.state.json'):
            state=read(f)
            for m in ['weights','random','optimizer']:assert sha(root/state[m])==state[m+'_sha256']
        a['training']=dict(**res,recipe=cfg,unique=len(set(cfg['plan'])),loss_first=events[0]['loss'],loss_last=events[-1]['loss'],
            grad_mean=st.mean(t['grad'] for t in events),micro_cos=st.mean(t['micro_cos'] for t in events),
            descent=st.mean(t['descent'] for t in events),scale=st.mean(t['scale'] for t in events),uphill=sum((t['retention_cos'] or 0)>0 for t in events),
            min_available=min(t['host_available_bytes'] for t in events),swap=max(t['host_swap_used_bytes'] for t in events),step_l2=st.mean(t['update'] for t in events))
        episodes[tag]=a
    for k,v in read(P/'routing.json')['actions'].items():
        score('policy-'+k,'primary',v['correct'],read(P/'routing.json')['actions']['direct']['correct'],[r['family'] for r in read(P/'dev.json')])
    for f in P.glob('endpoint-*.json'):
        diagnostic[f.stem]={k:st.mean(t[k] for t in read(f)) for k in ['eos','newline','final','explain']}
    diagnostic['suffix']={k:[st.mean(r['raw']['eos'] for r in v),st.mean(r['prefix']['final'] for r in v)] for k,v in read(P/'suffix.json').items()}
    diagnostic['sensitivity']={k:[st.mean(v['layers'][str(i)] for v in read(P/'sensitivity-corrected.json') if v['domain']==k) for i in range(32,36)] for k in episodes['base-dev-direct']['domains']}
    diagnostic['gradient_cos']=read(P/'plain-1212/map.json')['cosine']
    diagnostic['fingerprint']=collections.Counter(v['confirmed'] for v in read(P/'fingerprint.json'))
    diagnostic['routing']=read(P/'routing.json')['arms']
    for k,v in episodes.items():
        if 'primary' not in v:continue
        print(k,v['primary'],v['n'],v['semantic'],v['gain'],v['ci'],len(v['losses']))

def cpu():
    for path in sorted(P.glob('*/result.json')):
        tag=path.parent.name
        r=read(path)
        if 'params' not in r:continue
        base=path.parent;episodes[tag]=r
        raw=read(base/('policies.json' if tag.startswith('elastic') else 'scores.json'))
        assert r['params']>0 and r['peak']<2**31
        if tag.startswith('lang'):
            for k,v in raw.items():
                assert sum(v)==r['correct'][k]
                score(tag,k,v)
        elif tag.startswith('elastic'):
            for k,v in raw['actions'].items():
                assert st.mean(v['success'])==r['policies'][k]['accuracy']
                score(tag,'depth-'+k,v['success'])
        elif tag.startswith('fusion'):
            for k,v in raw.items():
                assert math.isclose(st.mean(v),r['scores'][k],abs_tol=1e-6)
                score(tag,k,v)
        elif tag.startswith('causal'):
            x,y=[np.array(raw[u])==raw[v] for u,v in [('u','y'),('v','z')]]
            j=x&y
            assert np.mean(j)==r['scores']['joint']
            score(tag,'joint',j);score(tag,'stable',j[::2]);score(tag,'changed',j[1::2])
        elif 'dual' in tag:
            for i,t in enumerate(raw):
                for k,v in enumerate(t['raw']):
                    assert st.mean(v)==r['matrix'][i][k]
                    score(tag,f'phase{i+1}-task{k+1}',v)
        elif tag.startswith('core'):
            for k,v in raw.items():
                assert abs(st.mean(v)-r['scores'][k]['acc'])<1e-7
                score(tag,'halt-'+k,v)
        else:raise ValueError(tag)
    diagnostic['timing']={str(k):{a:dict(median=v['median'],success=v['success']) for a,v in read(P/f'timing-{k}.json').items()} for k in [1207,1219]}
    diagnostic['padding']={str(k):read(P/f'pad-{k}.json') for k in [1277,1289,1291]}
    # Conditional uncertainty under a fixed synthetic generator. Pairs reuse all draws within seed.
    def conditional_ci(label,model,control):
        diff=np.array(model,float)-np.array(control,float)
        vals,cnt=np.unique(diff,return_counts=True)
        prec=(np.random.default_rng(1200).multinomial(len(diff),cnt/len(diff),10000)@vals)/len(diff)
        diagnostic.setdefault('paired_conditional',{})[label]=dict(n=len(diff),gain=100*float(diff.mean()),ci=(np.quantile(prec,[.025,.975])*100).tolist() if len(vals)>1 else None)
    for seed in [1207,1219,1241]:
        for arm in ['unified','aux','unsupervised']:
            conditional_ci('fusion-'+arm+'-'+str(seed),read(P/f'fusion-routed-{seed}/scores.json')['16'],read(P/f'fusion-{arm}-{seed}/scores.json')['16'])
        for arm in ['replay','routed','dual']:
            a,b=[read(P/f'dual-{k}-{seed}/scores.json')[-1]['raw'] for k in [arm,'sequential']]
            if arm!='dual':conditional_ci('dual-'+arm+'-'+str(seed),sum(a,[]),sum(b,[]))
    for seed in [1277,1289,1291]:
        a=read(P/f'core-11-{seed}/scores.json')['0']
        for q in ['01','10','00']:conditional_ci('core-'+q+'-'+str(seed),a,read(P/f'core-{q}-{seed}/scores.json')['0'])
    print('CPU training and controls',sum('params' in r for r in episodes.values()))
def artifacts():
    files=[p for p in P.rglob('*') if p.is_file() and not {'HANDOVER','render'}.intersection(p.parts) and p.suffix!='.zip']
    files+=[p for p in (P/'render').iterdir() if p.suffix in ['.py','.mjs']]
    files+=list(Path('scripts').glob('rx_v12*'))+list(Path('docs').glob('RX_CORE*'))+[Path('tests/test_v12_core.py')]
    return {str(f):sha(f) for f in sorted(files)}
def main():
    cpu();qwen()
    diagnostic['budget_sensitivity']={k:{i:j for i,j in v.items() if i!='raw'} for k,v in read(P/'budget-sensitivity.json').items()}
    diagnostic['continuation']=read(P/'resume-mlx-1212.json')
    diagnostic['cpu_continuation']=read(P/'continuation.json')
    summaries=read('docs/RX_CORE_ARMS.json')
    for k,e in episodes.items():
        names=[t for t in summaries if k.startswith(t)]
        assert names,k
        e['design']=max(names,key=len)
    git=lambda *args:subprocess.check_output(['git',*args],text=True).strip()
    registry=dict(head=git('rev-parse','HEAD'),branch=git('branch','--show-current'),parent=git('rev-parse','safety/pre-v12-20261214'),
        versions={x:meta.version(x) for x in ['mlx','mlx-lm','torch','numpy','transformers']},python=sys.version.split()[0],
        qwen=read('configs/v10/foundation-mlx.json'),v11=read(P/'audit.json'),diagnostic=diagnostic,
        designs=summaries,runs=episodes,files=artifacts(),
        notes=['Paths relative to the private restored checkout. No public promotion. CPU and MLX use distinct units.',
          'Unavailable metrics are inapplicable or unmeasured, never implied zeros. Frozen control has no optimizer updates.',
          'First map layer blocks were invalid and superseded by sensitivity-corrected. Original cosine matrices are valid.',
          'Loss and gradient events remain in the indexed files. Qwen DPO target count includes chosen only, sequence totals include both.',
          'Human reasoning not graded. Wilson columns are conditional iid references only. No inference of equivalence.'])
    save(D/'RX-CORE-EXPERIMENT-REGISTRY.json',registry)
    with (D/'RX-CORE-BENCHMARK-RESULTS.csv').open('x') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    print('research runs',len(episodes),'benchmarks',len(rows),'hashes',len(registry['files']))
if __name__=='__main__':main()
