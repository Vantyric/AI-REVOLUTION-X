"""Post-selection public replay. 8 fixed items per suite, seed 1114, no acceptance use."""
from rx_v11_cycle import P,os,sys,model,root,write_json,file_sha256,json,fcntl,random,shutil,snapshot
from revolution_x.research import read_jsonl,paired_comparison
from collections import defaultdict
import rx_v09_public_eval as evaluator
import argparse

def build():
    rng=random.Random(1114)
    domains=defaultdict(list)
    for name,expected in [('runtime/v08/public-fair.json','3dc404dc94ce2e455212ed456573411eeed8fdcc9fbd42956f8543c1542d6948'),('runtime/v09/public-suite.json','b3496cc54d539a652132973ab8dcb57d86c0f6fc1841b650c85489a8b1bee671')]:
        assert file_sha256(name)==expected
        for row in json.loads(P(name).read_text()):
            if row['domain']=='mbpp-pure':row['scorer']='code'
            domains[row['domain']].append(row)
    rows=[]
    for domain in sorted(domains):
        for r in rng.sample(domains[domain],8):
            r['group']=domain
            rows.append(r)
    assert len({r['id'] for r in rows})==len(rows)==56
    train={r['messages'][1]['content'].strip().casefold() for r in read_jsonl(root/'screen/data-1111/train.jsonl')}
    assert not train.intersection(r['messages'][1]['content'].strip().casefold() for r in rows)
    return rows

if __name__=='__main__':
    work=P(sys.argv[1])
    work.mkdir(exist_ok=True,parents=True)
    data=work/'diagnostic.json'
    if not data.exists(): write_json(data,build())
    assert json.loads(data.read_text())==build()
    name=sys.argv[2]
    assert name in ('base','A','B','C','four','nine')
    folders=dict(A='all-1111',B='attention-1111',C='marker/all-1111')
    chk=root/'screen'/folders[name]/'step-000040.safetensors' if name in folders else None
    if name in ('four','nine'):
        size=4 if name=='four' else 9
        ref=json.loads((root/f'screen/reference-{size}.json').read_text())
        model=P(ref['path'])
        for filename,h in ref['shard_sha256'].items():assert file_sha256(model/filename)==h
    out=work/(name+'.json')
    with P('runtime/v08/metal.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert snapshot()['host_available_bytes']>=(8 if name=='nine' else 6)*2**30
        assert shutil.disk_usage('.').free>=5*2**30
        evaluator.evaluate(argparse.Namespace(model=model,data=data,output=out,checkpoint=chk,batch=2,max_tokens=256,selection=None))
    raw=json.loads(out.read_text())
    assert raw['items']==read_jsonl(out.with_suffix('.progress.jsonl'))
    paired=paired_comparison(json.loads((work/'base.json').read_text()),raw,seed=1114)
    write_json(work/(name+'-paired.json'),dict(paired,tokens=sum(r['emitted_tokens'] for r in raw['items']),
        correct=sum(int(r['correct']) for r in raw['items']),elapsed=raw['generation_seconds'],
        exhausted=raw['budget_exhausted'],peak=raw['peak_mlx_bytes'],grouping='seven suites, not independent problem families'))
