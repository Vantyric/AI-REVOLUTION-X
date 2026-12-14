"""Recompute counters on open development logs. Do not export natural-language input or generated text."""
from rx_v14_arena import suite,gate_rows,clean
from rx_v14_bank import judge
from rx_v14_common import *
import csv,platform,importlib.metadata,zlib
D=P/'HANDOVER'
def paired(a,b,family):
    # Resample groups, preserving paired decisions and relative group sizes.
    x=np.array(a,int);y=np.array(b,int)
    labels=list(dict.fromkeys(family))
    v=np.array([[sum((y-x)[np.array(family)==k]),family.count(k)] for k in labels])
    draws=np.random.default_rng(2801).integers(len(v),size=(10000,len(v)))
    w=v[draws].sum(1);ci=np.quantile(100*w[:,0]/w[:,1],[.025,.975])
    return dict(n=len(a),groups=len(v),a=int(x.sum()),b=int(y.sum()),win=int(sum(y>x)),loss=int(sum(y<x)),delta_pp=float(100*(y-x).mean()),ci=ci.tolist())
def collect():
    runs={p.parent.name:read(p) for p in sorted(P.glob('*/result.json'))}
    rows=[];timing=[];compare={};scores={};checks=0
    def add(run,metric,h,n,bits=None):
        nonlocal checks
        if bits is not None:
            assert len(bits)==n and sum(bits)==h and set(bits)<={0,1},(run,metric)
            checks+=1
        assert 0<=h<=n and n>0
        rows.append(dict(run=run,metric=metric,correct=int(h),n=n,percent=round(100*h/n,6)))
    def rate(run,name,z,bits=None):add(run,name,z['hits'],z['n'],bits)
    def perf(key,a,size=1):
        def avg(k):
            b=[v[k] for v in a if v.get(k) is not None];return mean(b) if b else ''
        lat=[v['seconds'] for v in a];s=sum(lat)
        timing.append(dict(run=key,batch=size,n=len(a),seconds=s,p50=np.median(lat),p95=np.quantile(lat,.95),
           tasks_s=len(a)/s,mean_ttft_s=avg('ttft'),mean_first_correct_prefix_when_seen_s=avg('first_correct_prefix'),
           mean_in_tps=avg('in_tps'),mean_out_tps=avg('out_tps'),mean_prep_s=avg('prep'),mean_dispatch_s=avg('dispatch_s'),
           mean_verify_s=avg('verify_s'),mean_retrieval_s=avg('retrieval_s'),peak_bytes=max((round(v['peak']*1e9) for v in a if 'peak'in v),default='')))
    def check(z,rows0,role='direct'):
        assert len(z)==len(rows0)
        for u,x in zip(z,rows0):
            assert x['id']==u['id']
            for k,v in judge(x,u['text'],role).items():assert u[k]==v,(u['id'],k)
        return sum(u['primary'] for u in z)
    dev=read(P/'dev.json');mapped={v['id']:v for v in dev}
    assert all(len(z)==len(set(z)) for z in [[r['prompt'] for k in ['anchors2/bank','train','dev','validation','teach'] for r in read(P/(k+'.json'))]])
    for name,r in runs.items():
        d=P/name;k=name.split('-')[0]
        if 'source' in r:
            assert r['name']==name
            if sha(r['file'])!=r['source']:
                original=subprocess.check_output(['git','show',r['git']+':'+r['file']])
                assert hashlib.sha256(original).hexdigest()==r['source']
        if (d/'steps.jsonl').exists():
            steps=records(d/'steps.jsonl')
            assert len(steps)==(24 if k=='lora' else r['settings']['steps']) and all(math.isfinite(v['loss']) for v in steps)
            r['loss_start_mid_last']=[steps[j]['loss'] for j in [0,len(steps)//2,-1]]
        if k in ['gen','span','anchor','state','witness']:
            raw=read(d/'scores.json') if k!='state' else {}
            for a,z in r['scores'].items():rate(name,a,z,raw.get(a,{}).get('bits'))
            if k=='witness':
                add(name,'edges',r['edges'],r['n'])
                for z in r['costs']:rate(name,z['mode']+str(z['length']),z)
        elif k in ['power','odd']:
            for z in r['trials']:rate(name,z['world']+'-'+z['method']+'-'+str(z['length']),z)
        elif k in ['causal','pixel','transfer']:
            rate(name,'exact',r,read(d/'bits.json') if k!='pixel' else None)
            if k=='causal':add(name,'ambiguous',r['missing'],r['missing_n'])
        elif k in ['evolve','local']:
            raw=read(d/'bits.json')
            for a,z in r['arms'].items():
                for i,h in enumerate(z['hits']):add(name,a+'-'+['old','new'][i],h,z['n'],raw[a][i])
            if k=='evolve':
                s=r['arms']['utility']['rollback'];a=(d/'after.pt').read_bytes()
                assert len(zlib.decompress((d/'history.z').read_bytes()))==len(a)==s['post'] and s['exact']
        elif k=='laws':
            for a,v in read(d/'acquisition.json').items():
                for j,h in enumerate(r['inquiry'][a]['hits']):
                    assert h==sum(b['curve'][j][1] for b in v['rows'])
                    add(name,a+str(j+1),h,320)
            for z in r['order']:add(name,'order'+str(z['n']),z['hits'],z['n']**2)
            for z in r['dual']['scores']:rate(name,z['method'],z)
            for v in r['state']:
                for length,g in v['compose'].items():
                    for t in g:add(name,str(v['states'])+'-'+t['mode']+'-'+length,t['hits'],512)
        elif k=='sharing':
            for v in r['factors']:
                for a,z in v['results'].items():rate(name,v['kind']+'-'+a,z)
            for z in r['programs']:rate(name,z['mode']+str(z['repeat']),z)
        elif k=='world':
            for z in r['elastic']['scores']:rate(name,z['mode']+str(z['noise']),z)
            for z in r['model']['learned']:add(name,z['mode']+str(z['observed']),z['success'],z['n'])
            for l,g in r['model']['checkpoints'].items():
                for z in g:rate(name,l+'-'+str(z['period']),z)
            a=r['grid']['cases']
            for m in a[0]:add(name,m+'-shortest',sum(z[m]['path']==z['bfs']['path'] for z in a),len(a))
            for b,z in r['grid']['batches'].items():rate(name,'front'+b,z)
        elif k=='memory':
            for v in r['memory']:
                for m,z in v['query'].items():rate(name,m+str(v['n']),z)
            for file in ['cases','truth']:
                g=collections.defaultdict(list)
                for x in read(d/(file+'.json')):g[x['method']+str(x.get('n',''))].append(x)
                r[file+'_summary']={}
                for a,z in g.items():
                    hits=sum(v['correct'] for v in z);add(name,a,hits,len(z))
                    r[file+'_summary'][a]=dict(hits=hits,n=len(z),seconds=sum(v['seconds'] for v in z),median=statistics.median(v['seconds'] for v in z))
                    perf(name+'-'+a,z)
        elif k=='routing':
            for a,z in r.items():rate(name,a,z)
        elif k in ['anchors','anchors2']:
            assert r['hits']==check(records(d/'guard.jsonl'),read(P/('guard.json' if k=='anchors' else 'anchors2/bank.json')))
            rate(name,'guard',r)
        elif k=='lora':
            assert sum(x['clipped'] for x in steps)==r['clipped']
            assert not r['approved'] and steps[-1]['n']==r['curve'][-1]['targets']
            for c in r['curve']:
                step=c['steps'];state=read(d/f'step-{step:06d}.state.json')
                for t in ('weights','optimizer','random'):assert sha(d/state[t])==state[t+'_sha256']
                guard=records(d/f'guard-{step}.jsonl')
                assert c['monitor']['hits']==check(guard,read(P/'anchors2/bank.json'))
                assert not any(x['primary'] and not y['primary'] for x,y in zip(records(P/'anchors2/guard.jsonl'),guard))
                rate(name,'guard'+str(step),c['monitor'])
            raw=records(d/'dev.jsonl')
            assert r['dev']['hits']==check(raw,dev)
            rate(name,'development',r['dev'])
            compare[name]=paired([u['primary'] for u in records(P/'control/base.jsonl')],[u['primary'] for u in raw],[x['family'] for x in raw])
            r['distinct']=len(set(r['order']))
            del r['order']
        else:raise ValueError(name)

    for p in sorted((P/'frozen').glob('*.jsonl')):
        a=records(p);perf(p.stem,a)
        for cap in a[0]['marks']:
            key=p.stem+'-'+cap
            for z in a:
                n=sum(t<=1 for t in z['times']) if cap=='1s' else int(cap)
                assert z['marks'][cap]==judge(mapped[z['id']],''.join(z['chunks'][:n]),z['role'])
            batch=[z['marks'][cap] for z in a]
            total={k:sum(x[k] for x in batch) for k in ['primary','semantic','format']}
            scores[key]=total
            for k,h in total.items():add(key,k,h,len(a))
            ref=records(P/'frozen'/('base-'+a[0]['role']+'.jsonl'))
            assert [x['id'] for x in ref]==[x['id'] for x in a]
            compare[key]=paired([x['marks'][cap]['primary'] for x in ref],[x['primary'] for x in batch],[x['family'] for x in a])
    for p in sorted((P/'control').glob('*.jsonl')):
        a=records(p)
        k='short' if '-96' in p.stem else 'direct'
        h=check(a,dev,k);add('control',p.stem,h,len(a))
        scores['control-'+p.stem]=h
        ref=records(P/'control'/('base-96.jsonl' if k=='short' else 'base.jsonl'))
        compare['control-'+p.stem]=paired([x['primary'] for x in ref],[x['primary'] for x in a],[x['family'] for x in a])
    for n in ['base','nine']:
        r=read(P/f'teachers/{n}.json');h=check(records(P/f'teachers/{n}.jsonl'),read(P/'teach.json'))
        assert r['hits']==h;rate('teacher',n,r);scores['teacher-'+n]=r
    teaching=read(P/'teachers/verified.json')
    assert len({x['id'] for x in teaching})==len(teaching)
    for x in teaching:assert any(z['id']==x['id'] and z['primary'] and z['text'].strip()==x['answer'] for z in records(P/f"teachers/{x['teacher']}.jsonl"))
    arena={};values={};bank=suite()
    for name in ['base','hybrid','independent','fixed','gate-base','gate-tools']:
        a=records(P/f'arena/{name}.jsonl');key='chat-'+name;perf(key,a)
        items=gate_rows() if name.startswith('gate') else bank
        assert len({z['id'] for z in a})==len(a)
        if name!='fixed':assert len(a)==len(items)
        for v in a:
            label=items[v['id']]['y']
            assert v['correct']==(clean(v['text'])==clean(label))
            # A diagnostic only. Last complete isolated integer, even after extra prose.
            m=re.search(r'(?<![\d.,])(-?[0-9]+)\s*[.]?\s*$',v['text'])
            v['suffix']=v['correct'] or (m is not None and m[1]==label)
        values[name]=a;groups={}
        for t in ['all']+sorted({v['topic'] for v in a}):
            z=[v for v in a if t=='all' or v['topic']==t]
            h=sum(v['correct'] for v in z);n=len(z)
            groups[t]=dict(n=n,strict=h,suffix=sum(v['suffix'] for v in z))
            add(key,t,h,n)
        arena[name]=groups
    for mode in ['hybrid','independent']:
        for measure in ['correct','suffix']:
            a=values['base'];b=values[mode]
            assert [v['id'] for v in a]==[v['id'] for v in b]
            for scope in ['all','no-record','local','GSM8K']:
                ids=[i for i,v in enumerate(a) if scope=='all' or (scope=='no-record' and v['topic']!='retrieval') or v['source']==scope]
                compare['chat-'+scope+'-'+mode+'-'+measure]=paired([a[i][measure] for i in ids],[b[i][measure] for i in ids],[a[i]['topic'].split('-')[0] for i in ids])
    batches={}
    for name in ['cpu','metal']:
        batches[name]={}
        for z in records(P/name/'bench.jsonl'):
            n=z['n'];size=z['size'];trials=z['trials']
            if name=='metal':
                assert all(t['hits']==sum(v.strip()==str(6329+7*i) for i,v in enumerate(t['responses']))==n for t in trials)
                lat=[t for v in trials for t in v['latency']]
                p50=float(np.median(lat));p95=float(np.quantile(lat,.95))
            else:
                assert all(t['disagreements']==0 for t in trials)
                p50,p95=[statistics.median(t[k] for t in trials) for k in ('p50','p95')]
            sec=statistics.median(t['seconds'] for t in trials)
            assert len({v['hits'] for v in trials})==1
            add(name,'batch'+str(size),trials[0]['hits'],n)
            info=dict(run=name,batch=size,n=n,seconds=sec,p50=p50,p95=p95,tasks_s=n/sec,peak_bytes=max(v['peak'] for v in trials))
            batches[name][str(size)]=dict(info,hits=trials[0]['hits'],repeats=len(trials));timing.append(info)
    # CPU model evaluations include batch execution. peak is process high-water, not tensor allocation.
    for name,v in runs.items():
        if name.startswith(('gen-','span-','anchor-','witness-')):
            for key,score in v['scores'].items():
                t=score['seconds']+score.get('prep',0)
                timing.append(dict(run=name+'-'+key,n=score['n'],seconds=t,tasks_s=score['n']/t,peak_bytes=v['peak']))
    for s in (2203,2207,2213):
        name=f'gen-compact-48-{s}'
        for alt in ['dense-48','gru-48','transformer-36']:
            a,b=[read(P/p/'scores.json')['both']['bits'] for p in [f'gen-{alt}-{s}',name]]
            compare[name+'-'+alt]=paired(a,b,[i%3 for i in range(len(a))])
    live=records(P/'live/demo.jsonl')
    assert all(z['passed'] for z in live)
    jobs={}
    for p in sorted(P.glob('job*.jsonl')):
        z=records(p)
        assert z[-1]['rc']==int(p.stem=='job-paired')
        jobs[p.stem]=dict(command=z[0]['command'],head=z[0]['git'],seconds=z[-1]['elapsed'],rc=z[-1]['rc'],samples=len(z),
            min_available=min(v['host_available_bytes'] for v in z),max_swap=max(v['host_swap_used_bytes'] for v in z),min_disk=min(v['disk'] for v in z))
    total=sum(v['seconds'] for v in jobs.values());assert total<21600
    cfg=read('configs/v10/foundation-mlx.json')
    root=Path(read('runtime/v11/model-paths.json')['base'])
    for k,v in cfg['files'].items():assert sha(root/k)==v['sha256']
    external=read('runtime/v11/screen/reference-9.json')
    for f,h in external['shard_sha256'].items():assert sha(Path(external['path'])/f)==h
    assert sha(read(P/'student.json')['file'])==read(P/'student.json')['sha256']
    for s,h in read(P/'parents.json').items():assert sha(P/f'evolve-{s}/parent.pt')==h
    files={str(f):sha(f) for f in sorted(P.rglob('*')) if f.is_file() and f.relative_to(P).parts[0] not in ['render','HANDOVER'] and f.suffix not in ['.zip','.lock'] and f.name!='.DS_Store'}
    for f in [*Path('scripts').glob('rx_v14_*.py'),Path('tests/test_v14_omega.py'),Path('docs/RX_OMEGA_PROTOCOL.md'),Path('RX-OMEGA.command')]:files[str(f)]=sha(f)
    pkg={n:importlib.metadata.version(n) for n in ['numpy','torch','mlx','mlx-lm','transformers','pytest']}
    reg=dict(head=git(),parent='105c2a0e24d08584cd58f32e4326ef9ac871032d',date='2026-12-14',python=platform.python_version(),packages=pkg,
         runs=runs,comparison=compare,frozen_and_controls=scores,arena=arena,live=[{k:z[k] for k in ['action','passed','seconds']} for z in live],
         batches=batches,monitored_seconds=total,jobs=jobs,foundation=cfg,reference9={k:external[k] for k in ['revision','shard_sha256']},
         files=files,bit_checks=checks,accuracy_rows=len(rows),speed_rows=len(timing),approved=False,locked_sets_opened=False)
    for file,data in [('RX-INTELLIGENCE-BENCHMARK-RESULTS',rows),('RX-HYPERSPEED-BENCHMARKS',timing)]:
        with (D/(file+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    (D/'RX-EXPERIMENT-REGISTRY.json').write_text(json.dumps(reg,ensure_ascii=False,indent=2,allow_nan=False))
    print(len(runs),len(rows),len(timing),len(files),checks,total,compare['chat-all-hybrid-correct'])
if __name__=='__main__':collect()
