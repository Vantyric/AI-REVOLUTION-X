"""Local handover assembler. Only scores and metadata enter the deliverables."""
from rx_v15_common import *
import csv,importlib.metadata as pkg,platform
D=P/'HANDOVER'
def csvfile(k,rows):
    with (D/('RX-'+k+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)
def registry():
    from rx_v15_analysis import reproduce,summary
    reproduce()
    rows=read(P/'scored.json');s=summary(rows);assert s==read(P/'summary.json')
    runs={p.parent.name:read(p) for p in sorted(P.glob('*/result.json'))}
    for p in P.glob('learn-*/step-*.state.json'):
        x=read(p)
        for k in ('weights','optimizer','random'):assert sha(p.parent/x[k])==x[k+'_sha256']
    jobs={p.stem:records(p) for p in sorted(P.glob('job-*.jsonl'))}
    assert all('rc' in j[-1] for j in jobs.values())
    budget=sum(j[-1]['elapsed'] for j in jobs.values());assert budget<21600
    for k,r in runs.items():
        if k[0] in '49' and 'n' in r:
            a=records(P/k/'output.jsonl')
            assert r['n']==len(a)==len(set(t['id'] for t in a))
            assert sum(t['n'] for t in a)==r['tokens']
            for z in a:assert len(z['tokens'])==z['n']==len(z['at'])
        if k.startswith('learn-'):
            for t in r['curve']:
                for task in ('probe','guard'):assert sum(a['hit'] for a in t[task]['raw'])==t[task]['hits']
    csvfile('CHAT-BENCHMARKS',rows)
    models=[]
    for v in s:
        if v['mode'] not in ('base','hybrid','independent','fixed','learned'):continue
        k=v['model']+'-'+v['bank']
        x=runs.get(k,{}) if v['mode']=='base' else {}
        models.append(dict(**v,run=k,full_batch_seconds=x.get('seconds'),full_batch_tokens=x.get('tokens'),mlx_process_peak=x.get('peak'),
                        derivation='replay' if v['mode'] not in ('base','independent') else 'forward'))
    csvfile('LOCAL-MODELS-COMPARISON',models)
    parallel=[];docs=[]
    for k,v in runs.items():
        if k.startswith('4-speed-'):
            recipe=read(P/k/'recipe.json')
            for z in records(P/k/'output.jsonl'):
                parallel.append(dict(track='Metal',run=k,n=v['n'],width=recipe['width'],sort=recipe['sort'],id=z['id'],ttft=z['ttft'],done=z['done'],
                     s=v['seconds'],per_s=v['n']/v['seconds'],tokens=z['n'],prompt=z['prompt'],median=v['done'][0],p95=v['done'][1],peak=v['peak']))
        if k.startswith('timing-'):
            for r in v['rows']:
                parallel.append(dict(track='CPU',run=k,n=r['n'],width=r['k'],rep=r['rep'],s=r['s'],per_s=r['n']/r['s'],queue=json.dumps(r['wait']),completion=json.dumps(r['done']),median=np.median(r['done']),p95=np.percentile(r['done'],95)))
        if k.startswith('graph-'):
            parallel.extend(dict(track='DAG',run=k,**r) for r in v['rows'])
        if k.startswith('docs-'):docs.extend(dict(run=k,**r) for r in v['rows'])
    csvfile('PARALLEL-BENCHMARKS',parallel);csvfile('HYPERPERCEPTION-BENCHMARKS',docs)
    paths=[p for p in P.rglob('*') if p.is_file() and not any(k in p.parts for k in ('interactive','HANDOVER','render')) and p.suffix not in ('.log','.zip','.sha256')]
    paths.extend(Path(x) for x in subprocess.check_output(['git','ls-files','scripts/rx_v15*','configs/v15/*','scripts/convergence*','tests/*convergence*','RX-CONVERGENCE-WEB.command','docs/RX_CONVERGENCE_PROTOCOL.md'],text=True).splitlines())
    paths.extend([P/'pytest.log',P/'pytest-final.log',*[P/'render'/k for k in ('smoke.py','book.py','verify.py','print.mjs')]])
    assert '165 passed' in (P/'pytest-final.log').read_text()
    assert read(P/'web-check/stream.json')['reusable']
    assert all(read(P/f'web-{name}.json')['metrics']['output_tokens']>0 for name in '49')
    cfg=read('configs/v10/foundation-mlx.json');nine=read('runtime/v11/screen/reference-9.json')
    for f,obj in cfg['files'].items():assert sha(Path(read('runtime/v11/model-paths.json')['base'])/f)==obj['sha256']
    for f,h in nine['shard_sha256'].items():assert sha(Path(nine['path'])/f)==h
    out=dict(head=git(),branch='research/v15-rx-convergence',safety='safety/pre-v15-20261214',research='0ffe67f5b570eabd3132920eebef564d0b4ef38a',
           parent='d40015c23bfe3241a21d0f6251a349c0a461f274',foundation=cfg,reference={k:nine[k] for k in ('revision','shard_sha256')},versions={k:pkg.version(k) for k in ['mlx','mlx-lm','numpy','torch','transformers']},
           python=platform.python_version(),runs=runs,jobs=jobs,monitored_seconds=budget,comparison=s,paired=read(P/'paired.json'),files={str(p):sha(p) for p in sorted(paths)},
           approved=False,confirmation=False,web=read(P/'web-check/browser.json'))
    (D/'RX-EXPERIMENT-REGISTRY.json').write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=1))
    print('registry',len(runs),len(rows),len(out['files']),budget)
if __name__=='__main__':registry()
