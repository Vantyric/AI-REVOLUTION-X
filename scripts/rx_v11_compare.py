"""Immutable local comparison map with checked weight shards, no legacy map edits."""
import sys,fcntl,json,argparse,shutil
from pathlib import Path as P
from rx_v11_cycle import ev,root,snapshot,write_json,file_sha256,development
from revolution_x.research import paired_comparison
if __name__=='__main__':
    work=P(sys.argv[1])
    size=sys.argv[2]
    assert size in ('4','9')
    name=f'Qwen3.5-{size}B-4bit'
    path=P('runtime/restoration-models')/name
    metadata=json.loads(P('runtime/v07-model-snapshots.json').read_text())[name]
    for key,digest in metadata['shard_sha256'].items():
        assert file_sha256(path/key)==digest
    assert json.loads((work/'development.json').read_text())==development()
    assert shutil.disk_usage('.').free>5*2**30
    ev.limits=lambda r,m:48
    out=work/f'compare-{size}.json'
    with P('runtime/v08/metal.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert snapshot()['host_available_bytes']>=(8 if size=='9' else 6)*2**30
        ev.evaluate(argparse.Namespace(model=path,data=work/'development.json',output=out,checkpoint=None,batch=2,max_tokens=48,selection=None))
    a=json.loads((work/'base.json').read_text())
    b=json.loads(out.read_text())
    comp=paired_comparison(a,b,seed=1111)
    write_json(work/f'reference-{size}.json',dict(metadata,path=str(path),comparison=comp,
        seconds=b['generation_seconds'],peak=b['peak_mlx_bytes'],tokens=sum(r['emitted_tokens'] for r in b['items']),
        exhausted=b['budget_exhausted'],scope='Native non-thinking templates, different tokenizers. No selection.'))
