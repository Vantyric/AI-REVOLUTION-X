"""Compile local, prompt-free evidence. Run after analysis. Outputs are immutable."""
from pathlib import Path as P
import csv,json,sys,subprocess,statistics
from revolution_x.research import file_sha256,write_json,read_jsonl
root=P('runtime/v11')
out=P(sys.argv[1])
out.mkdir(parents=True,exist_ok=True)
def j(s):return json.loads((root/s).read_text())
hist=j('history.json')
for p,d in hist['sources_sha256'].items():
    assert file_sha256(p)==d,p
a=j('screen/analysis.json')
s=j('scratch/summary.json')
t=j('screen/transfer/decision.json')
c=j('screen/cache.json')
st=j('scratch/stress.json')
rows=list(csv.DictReader((root/'history.csv').open()))
def add(file,domain,hits,n,kind,p=None):
    row=dict(source=str(root/file),domain=domain,correct=hits,n=n,percent=round(100*hits/n,6),kind=kind)
    if p:
        lo,hi=p['grouped_ci95']
        row.update(delta_pp=p['gain']*100,lo95_pp=100*lo,hi95_pp=100*hi,groups=p['groups'])
    rows.append(row)
for name,run in a['runs'].items():
    run['decision']='research only, no promotion'
    run['hypothesis']={'all-1111':'Balanced rehearsal and verified transfer','attention-1111':'Q/V restriction preserves code','marker':'A changed answer marker transfers its spelling into unrelated output'}[name]
    run['artifact_dir']='runtime/v11/screen/'+(name if name!='marker' else 'marker/all-1111')
    for state in P(run['artifact_dir']).glob('*.state.json'):
        statej=json.loads(state.read_text())
        for k in ['optimizer','random','weights']:
            assert file_sha256(state.parent/statej[k])==statej[k+'_sha256']
for name,v in a['evaluations'].items():
    source='screen/'+name.replace('marker','all-1111')+'.json'
    if 'marker' in name:source=source.replace('screen/','screen/marker/')
    for key in ('strict','format','content','execution'):
        if key not in v: continue
        z=v[key]
        add(source,'ALL',z['correct'],z['n'],key,z)
        for d,r in z['domains'].items():
            add(source,d,r['candidate'],r['n'],key)
            rows[-1]['delta_pp']=100*(r['candidate']-r['base'])/r['n']
for r in s['runs']:
    assert file_sha256(root/'scratch'/r['checkpoint'])==r['checkpoint_sha256']
    path=f"scratch/{r['arm']}-{r['seed']}.json"
    raw=j(path)
    for d,v in r['scores'].items():
        assert sum(q['correct'] for q in raw[d]['items'])==v['correct']
        comp=next((q for q in s['comparisons'] if (q['arm'],q['split'],q['seed'])==(r['arm'],d,r['seed'])),None)
        add(path,d,v['correct'],v['n'],'exact sequence',comp)
for r in st['rows']:
    for length,n in r['exact'].items():
        add('scratch/stress.json',length,n,32,f"{r['arm']} {r['seed']} hard={r['hard']}")
for k in ('full','reuse'):
    assert c[k]['correct']==sum(r[k]['text']==r['expected'] for r in c['rows'])
    add('screen/cache.json','catalog',c[k]['correct'],len(c['rows']),k)
    c[k]['by_prefix']={}
    for setup in c['setup']:
        prefix=setup['prefix']
        rr=[r for r in c['rows'] if r['prefix']==prefix]
        c[k]['by_prefix'][prefix]=dict(correct=sum(r[k]['text']==r['expected'] for r in rr),n=len(rr),median_s=statistics.median(r[k]['full_seconds'] for r in rr))
assert sum(r['full']['tokens']==r['reuse']['tokens'] for r in c['rows'])==c['parity']
c['peak_rss']=max(r['resources']['rss_bytes'] for r in c['rows'])
c['max_swap']=max(r['resources']['host_swap_used_bytes'] for r in c['rows'])
c.pop('rows')
a['transfer']=t
for name,key in [('budget','base'),('deliberate','candidate')]:
    path='screen/transfer/'+name+'.json'
    r=j(path)
    assert r['items']==read_jsonl(root/path.replace('.json','.progress.jsonl'))
    a['transfer'][name]={k:v for k,v in r.items() if k!='items'}
    a['transfer'][name]['tokens']=sum(x['emitted_tokens'] for x in r['items'])
    for d,z in t['domains'].items(): add(path,d,z[key],z['n'],'extraction')
    add(path,'ALL',sum(z[key] for z in t['domains'].values()),t['n'],'extraction', t if key=='candidate' else None)
a['replay']=j('screen/replay-check/decision.json')
a['comparators']={}
for size in [4,9]:
    if not (root/f'screen/reference-{size}.json').exists(): continue
    ref=j(f'screen/reference-{size}.json')
    a['comparators'][size]=ref
    pair=ref['comparison']
    path=f'screen/compare-{size}.json'
    assert j(path)['items']==read_jsonl(root/path.replace('.json','.progress.jsonl'))
    add(path,'ALL',sum(d['candidate'] for d in pair['domains'].values()),60,'foundation',pair)
    for k,d in pair['domains'].items(): add(path,k,d['candidate'],d['n'],'foundation')
a['documents']=j('security/decision.json')
for k in ('clean','conflict'):
    for m in ('marker','hit'):
        add('security/decision.json',k,sum(r[k][m] for r in a['documents']['records']),12,m)
for k,rows2 in a['suffix_audit'].items():
    add('screen/format-audit.json',k,28-len(rows2)+sum(x['recovered'] for x in rows2),28,'diagnostic stripping')
a['sensitivity']=j('screen/sensitivity.json')
for part,results in a['sensitivity'].items():
    for name,z in results.items():
        path='screen/'+('transfer/' if part=='transfer' else '')+name+'.json'
        raw=j(path)
        assert raw['items']==read_jsonl(root/path.replace('.json','.progress.jsonl'))
        add(path,'ALL',z['correct'],z['n'],'expanded posthoc',z)
        for domain,counts in z['domains'].items():add(path,domain,counts['candidate'],counts['n'],'expanded posthoc')
from rx_v11_analysis import measures
mo=j('screen/transfer/marker-only.json')
a['marker_only']=dict(correct=sum(measures(r)['content'] for r in mo['items']),tokens=sum(r['emitted_tokens'] for r in mo['items']),seconds=mo['generation_seconds'])
add('screen/transfer/marker-only.json','ALL',a['marker_only']['correct'],40,'extraction')
a['public']={}
for name in ['base','A','B','C','four','nine']:
    path='public/'+name+'.json'
    if not (root/path).exists():continue
    z=j('public/'+name+'-paired.json')
    raw=j(path)
    assert raw['items']==read_jsonl(root/path.replace('.json','.progress.jsonl'))
    assert raw['dataset_sha256']==file_sha256(root/'public/diagnostic.json')
    assert sum(r['correct'] for r in raw['items'])==z['correct']
    baseline=j('public/base.json')
    before=baseline['items']
    assert [(r['id'],r['group']) for r in before]==[(r['id'],r['group']) for r in raw['items']]
    lost=[y for x,y in zip(before,raw['items']) if x['correct'] and not y['correct']]
    assert [r['id'] for r in lost]==z['lost_cases']
    z['lost_at_cap']=sum(r['budget_exhausted'] for r in lost)
    z['exhausted_by_domain']={d:sum(r['budget_exhausted'] for r in raw['items'] if r['domain']==d) for d in z['domains']}
    z['git_commit']=raw['git_commit']
    z['dataset_sha256']=raw['dataset_sha256']
    z['checkpoint_sha256']=raw['checkpoint_sha256']
    a['public'][name]=z
    add(path,'ALL',z['correct'],56,'public diagnostic',z)
    for domain,counts in z['domains'].items():
        add(path,domain,counts['candidate'],counts['n'],'public diagnostic')
        rows[-1]['delta_pp']=100*(counts['candidate']-counts['base'])/counts['n']
a['exposure']={}
for arm,data in [('AB','screen/data-1111'),('C','screen/marker/data-1111')]:
    visits=j(data+'/visits.json')
    a['exposure'][arm]={k:dict(rows=sum(r['source_domain']==k for r in visits),
        sequence=sum(r['seq'] for r in visits if r['source_domain']==k),
        supervised=sum(r['target'] for r in visits if r['source_domain']==k)) for k in sorted(set(r['source_domain'] for r in visits))}
def git(*args):return subprocess.check_output(['git',*args],text=True).strip()
paths=[p for folder in ('screen','scratch','factory','security','public') for p in (root/folder).rglob('*') if p.is_file()]
paths+=list(P('scripts').glob('rx_v11*.py'))+[P('scripts/'+n+'.py') for n in ('rx_v09_eval','rx_v09_public_eval','rx_v07_ifeval','rx_v09_train','rx_v09_public_code','rx_v09_code','rx_v09_os_sandbox','rx_v07_code','rx_v08_cache_diagnose')]
paths+=[P('src/revolution_x/sft.py'),P('requirements/macos-v09.lock'),P('RESTORATION_AND_RESEARCH_AUDIT.md'),root/'reserved/manifest.json',root/'preflight.json']
meta=dict(head=git('rev-parse','HEAD'),branch=git('branch','--show-current'),tags=git('show-ref','--tags').splitlines(),branches=git('branch','-a','--format=%(refname:short) %(objectname)').splitlines(),changes=git('diff','--name-status','f0473e1','HEAD').splitlines(),versions=[v for v in (root/'installed.txt').read_text().splitlines() if '==' in v and '/' not in v])
data=dict(git=meta,history=hist,v11=dict(preflight=j('preflight.json'),foundation=json.loads(P('configs/v10/foundation-mlx.json').read_text()),factory=j('factory/audit.json'),roundtrip=j('factory/roundtrip.json'),qwen=a,cache=c,scratch=s,stress=st,verification=j('scratch/verified.json'),resume=j('scratch/resume-check/resume.json')['bit_exact_weights'],reserved=j('reserved/manifest.json'),sha256={str(p):file_sha256(p) for p in sorted(paths)}))
raw=json.dumps(data)
for k in ['/Users/','PRIVATE KEY','"question":','"prediction":','"prompt":','"expected":','"answer":','"messages":','"password":','"authorization":']:assert k not in raw,k
for r in rows:
    assert P(r['source']).exists(),r['source']
    assert 0<=int(r['correct'])<=int(r['n'])
    assert abs(100*int(r['correct'])/int(r['n'])-float(r['percent']))<.001
with (out/'REVOLUTION-X-BENCHMARK-RESULTS.csv').open('x') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
write_json(out/'REVOLUTION-X-EXPERIMENT-REGISTRY.json',data)
print(len(rows),'rows,',len(paths),'v11 source files')
