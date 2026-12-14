from pathlib import Path as P
import json,re,hashlib,csv,statistics
import sys
out=P(sys.argv[1])
out.mkdir(parents=True,exist_ok=False)
sources={}
def sha(p):
 p=P(p)
 if str(p) not in sources:
  with p.open('rb') as f:sources[str(p)]=hashlib.file_digest(f,'sha256').hexdigest()
 return sources[str(p)]
def read(p):
 sha(p);return P(p).read_text()
def j(p):return json.loads(read(p))
def sub(x,names):return {k:x[k] for k in names.split() if k in x}
def scalar(x):return {k:v for k,v in x.items() if isinstance(v,(int,float,bool,str)) and not str(v).startswith('/') and len(str(v))<160}
registry=dict(scope="Archived measurements v0.1 through v1.0. No new generation. Absent or null means unreported or not extracted. Rows by source, not independent trials. Sequence tokens, trained tokens and padded positions use their original counter definitions.",sources_sha256=sources)
runs=registry['adapter_directories']={}
for d in sorted(P('runtime/adapters').iterdir()):
 if not d.is_dir() or not re.match('qwen|v0[5-9]|v10',d.name):continue
 a=runs[d.name]={'path':str(d),'decision':'not promoted'}
 if (d/'failed_attempt.json').exists():a.update(j(d/'failed_attempt.json'));continue
 a['files_sha256']={str(q.relative_to(d)):sha(q) for q in sorted(d.rglob('*.safetensors'))}
 for q in sorted(d.rglob('adapter_config.json')):
  c=j(q)
  a['adapter']=sub(c,'fine_tune_type num_layers lora_parameters batch_size learning_rate iters seed max_seq_length mask_prompt grad_checkpoint grad_accumulation_steps optimizer_updates schedule optimizer optimizer_config')
 for q in d.rglob('run-config.json'):
  c=j(q);a['config']=scalar(c)
  if 'model' in c:a['model_snapshot']=P(c['model']).name
 for q in d.rglob('derivation.json'):a['derivation']=scalar(j(q)); a['kind']='derived, no updates'
 for q in sorted(d.rglob('experiment*.json')):
  e=j(q);a.setdefault('records',[]).append(dict(source=str(q),**scalar(e),**{k:e[k] for k in ('resource_peaks','resources','versions') if k in e and type(e[k])==dict}))
 for q in d.rglob('*.state.json'):
  c=j(q)
  for k in ['random','optimizer','weights']:
   if k in c:assert sha(q.parent/c[k])==c[k+'_sha256']
  a.setdefault('states',[]).append(scalar(c))
 for q in sorted(d.rglob('events*.jsonl')):
  lines=[json.loads(l) for l in read(q).splitlines() if l.strip()]
  train=[x for x in lines if any(k in x for k in ['loss','new_loss','train_loss'])]
  if train:
   a.setdefault('training',[]).append(dict(source=str(q),logged_points=len(train),first=scalar(train[0]),last=scalar(train[-1]),gradient_norm_median=statistics.median(x['gradient_norm'] for x in train) if all('gradient_norm' in x for x in train) else None))
for p in sorted(P('reports').glob('*.log')):
 if not re.match('(lora-|v0[234]-train-)',p.name):continue
 s=re.sub(r'\x1b\[[0-9;]*m','',read(p))
 a=next(x for k,x in runs.items() if p.stem.split('-')[-1] in k)
 a['legacy_console_rounded']={'source':str(p),'validation':re.findall(r'\b(\d+)\s+val\s+(\d+\.\d+)',s),'training':re.findall(r'\b(\d+)\s+(\d+\.\d+)\s+[▲▼]',s)}
rows=[]
def score(p,domain,c,n,kind='generation',**meta):
 assert 0<=c<=n and n>0
 rows.append(dict(source=str(p),domain=domain,correct=c,n=n,percent=round(100*c/n,5),kind=kind,**meta))
cis={}
for v in ['v08','v09']:
 doc=j('reports/'+v+'/selection.json')
 for r in doc.get('comparisons',doc.get('all_candidates',[])):
  cis[r['report']]=r.get('primary',r)
  if 'regression' in r:cis[r['report'].replace('development.json','regression.json')]=r['regression']
for k,v in j('reports/v10/gradient-decision.json')['scores'].items():cis['reports/v10/'+k+'-development.json']=v['comparison']
for p in ['reports/v07/decision.json','reports/v071/decision.json']:cis[p.replace('decision','tuned-test')]=j(p)
for p in ['reports/v06/decision.json','reports/v06/decision-lr-ablation.json']:
 c=j(p)['paired'];cis[p.split('decision')[0]+('lr-' if '-lr-' in p else '')+'final-tuned/final.json']=dict(gain=c['delta'],grouped_ci95=c['paired_group_bootstrap_95'],groups=c['groups'])
from revolution_x.research import paired_comparison
for version,suite,reference in [('v10','*-development.json','v10/base-development'),('v10','*-retention-v09.json','v09/base-development-scored'),('v10','*-retention-v08.json','v08/base-development'),('v09','*-development.json','v09/base-development-scored'),('v09','*-regression.json','v08/base-development'),('v08','*-development.json','v08/base-development')]:
 base=j('reports/'+reference+'.json')
 for path in (P('reports')/version).glob(suite):
  if version=='v09' and path.name=='base-development.json':continue
  old=cis.get(str(path),{})
  res=paired_comparison(base,j(path),seed=old.get('bootstrap_seed',1010),resamples=old.get('bootstrap_resamples',10000))
  if old:
   assert abs(old['gain']-res['gain'])<1e-9 and old['grouped_ci95']==res['grouped_ci95'],path
  cis[str(path)]={**res,'paired_base':reference,'lost_count':len(res['lost_cases']),'gained_count':len(res['gained_cases']),'interval_recomputed':True,'interval_preexisting_in_decision':bool(old)}
evals=registry['generations']={}
for p in sorted(P('reports').rglob('*.json')):
 if any(z in str(p) for z in ['v11','locked','sealed','confirmation','private','preservation','manifest','config.json','preflight','provenance','inventory']):continue
 if p.parts[1] in ['v08','v09','v10'] and not re.search('development|regression|public-|retention-v|qualification',p.name):continue
 d=json.loads(p.read_text())
 if type(d)!=dict or not d.get('items') or not all(isinstance(r,dict) and 'correct' in r for r in d['items']):continue
 items=d['items']
 c=sum(int(x['correct']) for x in items);n=len(items)
 if 'accuracy' in d:assert abs(c/n-d['accuracy'])<.001,p
 if 'n' in d:assert n==d['n'],p
 e=evals[str(p)]={**sub(d,'model_revision checkpoint_sha256 dataset_sha256 prompt_sha256 max_new_tokens batch greedy git_commit generation_seconds wall_seconds seconds peak_mlx_bytes budget_exhausted script_sha256 code_scorer_sha256'), 'correct':c,'n':n}
 sha(p)
 ci=cis.get(str(p),{})
 meta={}
 if ci:
  lo,hi=ci['grouped_ci95']
  e['paired']=sub(ci,'gain grouped_ci95 groups bootstrap_seed bootstrap_resamples paired_base lost_count gained_count interval_recomputed interval_preexisting_in_decision')
  meta=dict(delta_pp=100*ci['gain'],lo95_pp=100*lo,hi95_pp=100*hi,groups=ci['groups'])
 score(p,'ALL',c,n,**meta)
 if 'domains' in d:
  for name,reported in d['domains'].items():
   rr=[r for r in items if r['domain']==name]
   assert sum(x['correct'] for x in rr)==reported['correct'] and len(rr)==reported['n'],(p,name)
   score(p,name,reported['correct'],len(rr))
  e['domains']=d['domains']

scratch=registry['scratch']={}
for p in ['docs/measured_scratch_cpu_2026-11-23.json','reports/v05-scratch-step30.json','reports/v05-scratch-resume-step40.json','reports/v06-scratch-layers-1.json','reports/v06-scratch-layers-2.json']:
 d=j(p);scratch[p]=[{**scalar(d),'config':scalar(d['config'])}]
for p in ['docs/measurements/v07-scratch.json','reports/v08/architecture-lab.json','reports/v08/scratch-capability.json','reports/v09/scratch.json','reports/v09/scratch-full-test.json','reports/v09/scratch-scale.json','runtime/v10/scratch/decision.json','runtime/v10/scratch-copy/decision.json','runtime/v10/scratch-boundary/decision.json']:
 d=j(p); rs=d['runs'] if type(d)==dict else d
 scratch[p]=[]
 for key,r in (rs.items() if type(rs)==dict else enumerate(rs)):
  a=scalar(r)
  if type(key)==str:a['run']=key
  if 'events' in r:a['events']=[scalar(x) for x in r['events']]
  scratch[p].append(a)
  name=str(r.get('architecture',r.get('checkpoint',r.get('width',key))))+'-'+str(r.get('seed',''))
  for k in ['test','confirmation','exposed_test','baseline','candidate','all']:
   t=r if k=='all' else r.get(k,{})
   if not isinstance(t,dict) or not ('correct' in t and 'n' in t):continue
   if 'items' in t:
    assert len(t['items'])==t['n']
    assert sum(bool(x['correct']) for x in t['items'])==t['correct']
   score(p,name+'/'+k,t['correct'],t['n'],'scratch')
   if k!='all':a[k]=scalar(t)
  if 'scores' in r:
   a['scores']=r['scores']
   for k,(c,n) in r['scores'].items():score(p,name+'/'+k,c,n,'scratch')
  if 'paired' in r:a['paired']=sub(r['paired'],'n groups gain grouped_ci95 bootstrap_seed bootstrap_resamples')
registry['scratch_comparisons']={p:[sub(x,'seed candidate base n groups gain grouped_ci95 bootstrap_seed bootstrap_resamples') for x in j(p)['comparisons']] for p in ['reports/v09/scratch-scale-paired.json','reports/v09/scratch-full-test.json']}
system=registry['inference_and_tools']={}
for p in ['reports/v06-eff-qwen.json','reports/v06-eff-small-retry.json','reports/v07/cache.json','reports/v08/cache-independent-acceptance.json','reports/v08/inference-code-search.json','reports/v09/native-float32.json','reports/v09/precision-throughput.json','reports/v10/native-batch.json','reports/v10/native-batch-aligned.json','reports/v10/native-batch-bucketed.json','reports/v10/native-batch-confirm.json','reports/v10/retrieval-eval.json']:
 d=j(p);system[p]=a=scalar(d)
 if 'groups' in d:a['groups']=[scalar(x) for x in d['groups']] if type(d['groups'])==list else {k:scalar(v) for k,v in d['groups'].items()}
 if 'modes' in d:a['modes']=[scalar(x) for x in d['modes']] if type(d['modes'])==list else {k:scalar(v) for k,v in d['modes'].items()}
 if 'v07/cache' in p:
  score(p,'prefix token equivalence',sum(x['identical'] for x in d['groups']),sum(len(x['rows']) for x in d['groups']),'parity')
  score(p,'KV4 equivalence',sum(x['kv4_identical'] for x in d['groups']),32,'parity')
 if 'v08/cache' in p:score(p,'FP32 prefix equivalence',sum(x['token_matches'] for x in d['groups']),d['n'],'parity')
 for k in ['plain_correct','retrieval_correct','greedy_hidden','selected_hidden','first_sample_hidden','oracle_any_hidden','native_float32_token_matches','float32_cache_token_matches','aligned_token_matches','raw_token_matches','matches']:
  if k in d and 'n' in d:score(p,k,d[k],d['n'],'parity' if 'matches' in k else 'system')
registry['diagnostics']={p:j(p) for p in ['reports/v09/engineering-failures.json','reports/v08/cache-first-attempt-error.json','reports/v08/cache-second-attempt-error.json']}
for p in sorted(P('docs').glob('v*measured*.md'))+sorted(P('docs').glob('v*research_report_en.md')):sha(p)
for p in ['reports/v10/base-development.json','reports/v10/mean-development.json','reports/v10/project-development.json']:
 d=j(p)
 evals[p]['exhaustion_by_domain']={k:sum(int(r['budget_exhausted']) for r in d['items'] if r['domain']==k) for k in d['domains']}
registry['recount']=dict(adapter_directories=len(runs),generation_reports=len(evals),benchmark_rows=len(rows),scratch_records=sum(len(t) for t in scratch.values()),source_digests=len(sources))
print(registry['recount'])
s=json.dumps(registry,ensure_ascii=False,indent=2,allow_nan=False)
assert not any(x in s for x in ['/Users/','PRIVATE KEY','"question":','"prediction":','"prompt":','"expected":','"answer":'])
(out/'history.json').write_text(s+'\n')
with (out/'history.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames='source domain correct n percent kind delta_pp lo95_pp hi95_pp groups'.split())
 w.writeheader();w.writerows(rows)
