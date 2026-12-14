"""Re-grade the synthetic study and index the artifacts without exporting raw inputs."""
import csv,zlib,importlib.metadata,platform
from rx_v13_common import *
from rx_v12_data import judge
D=P/'HANDOVER'
def collect():
    runs={p.parent.name:read(p) for p in sorted(P.glob('*/result.json'))}
    rows=[];q=[];checked=0
    def add(run,metric,hit,n,bits=None):
        nonlocal checked
        if bits is not None:
            assert len(bits)==n and set(bits)<={0,1} and sum(bits)==hit,(run,metric)
            checked+=1
        assert 0<=hit<=n
        rows.append(dict(run=run,metric=metric,correct=int(hit),n=n,percent=round(100*hit/n,6)))
    for name,r in runs.items():
        d=P/name;k=name.split('-')[0]
        assert r['name']==name
        if r['track']=='weights':continue
        assert r['source']==sha(r['file'])
        raw=read(d/'scores.json') if (d/'scores.json').is_file() else None
        for filename in ['events.jsonl','train.jsonl','steps.jsonl']:
            if (d/filename).exists():
                ev=records(d/filename)
                assert len(ev)==r['settings']['steps'] and all(math.isfinite(e['loss']) for e in ev)
                r['loss_history']=[ev[i]['loss'] for i in [0,len(ev)//2,-1]]
        if k in ('cell','posterior'):
            for a,v in raw.items():
                assert (r['exact'][a] if k=='cell' else r['soft' if a=='soft' else 'hard'])==v['exact']
                add(name,a,v['exact'],256,v['bits'])
            if k=='posterior':add(name,'compiled',r['compiled'],256)
        elif k in ('words','bridge','reader','order','active','orbit','align'):
            for a,v in r['scores'].items():
                if k=='orbit':bits=read(d/f'{a}.json')['bits']
                elif k=='align':bits=read(d/f'{a}.json')
                elif k=='active':bits=read(d/f'check-{a}.json')
                else:bits=raw[a]['bits']
                add(name,a,v.get('hits',v.get('exact')),v['n'],bits)
        elif k in ('cross','surface','transfer','factor','scale'):
            bits=read(d/'bits.json')
            for a,v in r['scores'].items():add(name,a,v['hits'],v['n'],bits[a])
        elif k in ('cause','errors'):add(name,'joint' if k=='cause' else 'class',r['hits'],r['n'],raw)
        elif k=='dual':
            for i,a in enumerate(read(d/'outcomes.json')):
                assert r['matrix'][i]==[mean(u) for u in a]
                bits=sum(a,[]);add(name,'stage-'+str(i+1),sum(bits),len(bits),bits)
        elif k=='alloc':
            data=read(d/'outcomes.json')
            for a,v in r['metrics'].items():add(name,a,v['hits'],v['n'],data[a]['correct'])
        elif k=='discovery':
            for length,z in r['scores'].items():
                for a in ('exact','naive','flip'):add(name,a+'-'+length,z[a],z['n'])
        elif k=='ops':
            files=read(P/f"ops-induced-{r['seed']}"/'scores.json')
            arm=name.split('-')[1]
            for mode,values in (r['scores'] if arm=='induced' else {arm:r['scores']}).items():
                for a,v in values.items():add(name,mode+'-'+a,v['hits'],v['n'],files[a][mode])
        elif k in ('relation','rebind'):
            for a,v in r['stats'].items():
                if k=='relation':
                    with np.load(d/f'{a}.npz') as f:
                        add(name,a,v['hits'],768,f['correct'].tolist())
                        add(name,a+'-counter',v['counter'],768,f['counter'].tolist())
                else:add(name,a,v['hits'],384,raw[a])
        elif k in ('geo','frontier'):
            for i,f in enumerate(r['scores']):
                assert f*1024==int(f*1024);add(name,'skill-'+str(i),round(f*1024),1024)
        elif k=='undo':
            a,b=[(d/(x+'.pt')).read_bytes() for x in ('before','after')]
            rec=zlib.decompress((d/'xor.z').read_bytes())
            assert bytes(x^y for x,y in zip(b.ljust(len(rec),b'\0'),rec))[:len(a)]==a
            assert r['full_exact'] and not r['weights_only_exact']
            for key in ('late_scores','omission_scores'):
                for i,v in enumerate(r[key]):add(name,key+str(i),round(v*512),512)
        else:raise ValueError(k)
    for f in P.glob('*/step-*.state.json'):
        state=read(f)
        for key in ['weights','random','optimizer']:assert sha(f.parent/state[key])==state[key+'_sha256']
    datasets={k:read(P/f'{k}.json') for k in ['train','extra','monitor','cal','mine','dev','review']}
    allrows=sum(datasets.values(),[])
    assert len({r['prompt'] for r in allrows})==len(allrows)
    assert all(judge(r,r['answer'])['primary'] for r in allrows)
    def score(path,group,info):
        raw=records(path);bank=datasets[group]
        assert len(bank)==len(raw)==info['n']
        for x,y in zip(bank,raw):
            assert x['id']==y['id'] and x['family']==y['family'] and x['domain']==y['domain']
            assert all(y[key]==v for key,v in judge(x,y['text']).items())
        assert sum(y['n'] for y in raw)==info['tokens'] and sum(not y['format'] for y in raw)==info['bad']
        assert sum(y['semantic'] for y in raw)==info['semantic']
        add(path.parent.name,path.stem,info['correct'],len(bank),[int(y['primary']) for y in raw])
        for domain,hits in info['domains'].items():
            ids=[int(y['primary']) for y in raw if y['domain']==domain]
            add(path.parent.name,path.stem+'-'+domain,hits,len(ids),ids)
        return raw
    base=score(P/'q-base/dev.jsonl','dev',runs['q-base']['dev'])
    score(P/'q-base/monitor.jsonl','monitor',runs['q-base']['monitor'])
    ledger={x['tag']:x for x in records(P/'posthoc/ledger.jsonl')}
    for arm in ['trace','brief']:
        total=0;ids=set()
        for tag in [f'q-{arm}-1313']+(['extension'] if arm=='brief' else []):
            run=runs[tag];folder=P/tag
            steps=records(folder/'steps.jsonl')
            for step in steps:
                total+=1
                assert total==step['step'] and math.isfinite(step['loss']+step['norm'])
                assert not ids.intersection(step['ids']) and len(set(step['ids']))==6
                ids.update(step['ids'])
            run.update(loss_first=steps[0]['loss'],loss_last=steps[-1]['loss'],clipped=sum(t['norm']>1 for t in steps))
            for i,c in enumerate(run['curves']):
                assert next(e for e in steps if e['step']==c['steps'])['tokens']==c['tokens']
                score(folder/f"monitor-{c['target']}.jsonl",'monitor',c['monitor'])
                lab=arm+'-'+str(c['tokens'])
                if i==len(run['curves'])-1:
                    path=folder/'dev.jsonl';info=run['dev']
                else:
                    path=P/f'posthoc/{lab}.jsonl';info=ledger[lab]
                    assert sha(folder/f"step-{c['steps']:06}.safetensors")==info['hash']
                now=score(path,'dev',info)
                diff=np.array([int(b['primary'])-int(a['primary']) for a,b in zip(base,now)])
                intervals={}
                for group,fn in [('family',lambda a:a['family']),('block',lambda a:a['id'].split('-')[-1])]:
                    means=[mean([float(v) for a,v in zip(base,diff) if fn(a)==k]) for k in sorted(set(map(fn,base)))]
                    avg=np.random.default_rng(1531).choice(means,(20000,len(means))).mean(1)*100
                    intervals[group]=np.quantile(avg,[.025,.975]).round(3).tolist()
                q.append(dict(arm=arm,step=c['steps'],targets=c['tokens'],nll=c['nll'],change_pp=100*float(diff.mean()),
                    wins=int(sum(diff>0)),losses=int(sum(diff<0)),direct_lost=sum(t['domain']=='direct' and v<0 for t,v in zip(base,diff)).item(),
                    intervals=intervals,**{k:info[k] for k in ['correct','semantic','bad','tokens','domains','generate_s','judge_s','elapsed']}))
    def paired(a,b):
        diff=np.array([int(y['primary'])-int(x['primary']) for x,y in zip(a,b,strict=True)])
        intervals={}
        for label,fn in [('family',lambda t:t['family']),('block',lambda t:t['id'].split('-')[-1])]:
            means=[mean([float(v) for x,v in zip(a,diff) if fn(x)==k]) for k in sorted(set(map(fn,a)))]
            avg=np.random.default_rng(1531).choice(means,(20000,len(means))).mean(1)*100
            intervals[label]=np.quantile(avg,[.025,.975]).round(3).tolist()
        return dict(wins=int(sum(diff>0)),losses=int(sum(diff<0)),intervals=intervals,change_pp=float(diff.mean()*100))
    repeat=runs['q-trace-1663'];d=P/repeat['name'];ev=records(d/'steps.jsonl')
    assert len(ev)==repeat['curves'][-1]['steps']
    repeat.update(loss_first=ev[0]['loss'],loss_last=ev[-1]['loss'],clipped=sum(t['norm']>1 for t in ev))
    for z in repeat['curves']:score(d/f"monitor-{z['target']}.jsonl",'monitor',z['monitor'])
    repeat['paired']=paired(base,score(d/'dev.jsonl','dev',repeat['dev']))
    contract={};graded={}
    for arm in ('base','trace','repeat','base96','trace96'):
        path=P/'contract'/(arm+'.json')
        if arm=='repeat' and not path.exists() and repeat['curves'][-1]['stop']:continue
        obs=read(path);lines=records(path.with_suffix('.jsonl'))
        assert obs['raw']==sha(path.with_suffix('.jsonl')) and obs['route']=='short'
        values=[]
        for t,u,v in zip(datasets['dev'],lines,obs['grades'],strict=True):
            assert t['id']==u['id']==v['id']
            result=judge(t,u['text'],'short')
            assert all(v[k]==g for k,g in result.items())
            values.append(v)
        graded[arm]=values
        z=dict(cap=obs['cap'],correct=sum(v['primary'] for v in values),semantic=sum(v['semantic'] for v in values),
            bad=sum(not v['format'] for v in values),tokens=sum(u['n'] for u in lines),at_cap=sum(u['n']==obs['cap'] for u in lines),
            seconds=sum(u['seconds'] for u in lines),peak=max(u['peak'] for u in obs['resources']),domains={})
        add('short-'+arm,'all',z['correct'],len(values),[int(v['primary']) for v in values])
        for domain in runs['q-base']['dev']['domains']:
            bits=[int(v['primary']) for v in values if v['domain']==domain];z['domains'][domain]=sum(bits)
            add('short-'+arm,domain,sum(bits),len(bits),bits)
        z.update(paired(graded['base96' if arm.endswith('96') else 'base'],values))
        contract[arm]=z
    jobs={};spent=collections.Counter();samples=[]
    for path in sorted(P.glob('job-*.jsonl')):
        a=records(path);samples+=a
        jobs[path.stem]=dict(command=a[0]['command'],git=a[0]['git'],seconds=a[-1]['elapsed'],rc=a[-1]['rc'])
        k=path.stem.split('-')[1]
        if k=='mixed':
            for name in ('core','odl'):spent[name]+=a[-1]['elapsed']/2
        else:spent[k]+=a[-1]['elapsed']
    assert all(v['rc']==0 or k=='job-odl-posterior' for k,v in jobs.items())
    foundation=read('configs/v10/foundation-mlx.json')
    basepath=Path(read('runtime/v11/model-paths.json')['base'])
    assert basepath.name==foundation['revision']
    for f,t in foundation['files'].items():
        assert sha(basepath/f)==t['sha256']
    files=sorted(f for f in P.rglob('*') if f.is_file() and not any(u in f.parts for u in ('HANDOVER','render')) and f.suffix!='.zip')
    files+=sorted(Path('scripts').glob('rx_v13_*.py'))+list(Path('tests').glob('test_v13*.py'))+[Path('docs/RX_GENESIS_PROTOCOL.md'),Path('configs/v10/foundation-mlx.json')]
    peak=max([r['peak'] for r in runs.values() if r['track']=='weights']+[v['peak'] for v in ledger.values()]+[v['peak'] for v in contract.values()])
    res=dict(seconds=dict(spent),total=sum(spent.values()),odl_fraction=spent['odl']/sum(spent.values()),mlx_peak=peak,
        cpu_rss=max(r['peak'] for r in runs.values() if r['track']!='weights'),disk_min=min(v['disk'] for v in samples),
        swap_max=max(v['host_swap_used_bytes'] for v in samples),available_min=min(v['host_available_bytes'] for v in samples),
        readings=len(samples),thermal=list(set(v['thermal'] for v in samples)))
    meta=dict(contract=contract,replayed=read(P/'replay.json'),foundation=foundation,head=git(),parent=read(P/'parent.json'),branch='research/v13-rx-genesis',safety='safety/pre-v13-20261214',
        approved=False,confirmation=False,python=platform.python_version(),packages={k:importlib.metadata.version(k) for k in ['mlx','mlx-lm','torch','numpy','pytest']},
        bank={k:len(v) for k,v in datasets.items()},jobs=jobs,resource=res,runs=runs,qwen=q,
        equivalence=read(P/'equivalence.json'),rows=len(rows),rows_recounted=checked,files={str(f):sha(f) for f in files})
    return meta,rows
if __name__=='__main__':
    m,rows=collect()
    print(len(m['runs']),len(m['files']),len(rows),m['rows_recounted'],m['resource'])
    if '--write' in sys.argv:
        save(D/'RX-CORE-EXPERIMENT-REGISTRY.json',m)
        with (D/'RX-BENCHMARK-RESULTS.csv').open('x') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
