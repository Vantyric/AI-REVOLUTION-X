"""Verified local responses only. Two isolated loads."""
from rx_v14_weights import *
if __name__=='__main__':
    import rx_v12_infer as api
    from rx_v09_train import load,snapshot
    import fcntl
    root=P/'teachers';root.mkdir(exist_ok=True)
    name=sys.argv[1];rows=read(P/'teach.json')
    if name=='base':m,tok=setup()
    elif name=='nine':
        api.start=clock();api.lock=open('runtime/v08/metal.lock','a')
        fcntl.flock(api.lock,fcntl.LOCK_EX|fcntl.LOCK_NB);api.initial=snapshot()
        assert api.initial['host_available_bytes']>=8*G
        mx.set_memory_limit(12*G);mx.set_cache_limit(2*G)
        info=read('runtime/v11/screen/reference-9.json')
        for f,h in info['shard_sha256'].items():assert sha(Path(info['path'])/f)==h
        health();m,tok=load(info['path'])
    else:raise ValueError(name)
    out=root/(name+'.jsonl');assert not out.exists()
    result=evaluate(m,tok,rows,out,40)
    save(root/(name+'.json'),dict(**result,**health()))
    if name=='nine':
        pools={n:records(root/(n+'.jsonl')) for n in ['base','nine']}
        selected=[]
        for i,r in enumerate(rows):
            for source in ['nine','base']:
                v=pools[source][i]
                assert v['id']==r['id']
                if not v['primary']:continue
                # Exact label matching avoids false positives from finite expression probes.
                if v['text'].strip()!=r['answer']:continue
                selected.append(dict(r,answer=v['text'].strip(),teacher=source));break
        save(root/'verified.json',selected)
        print(len(selected),collections.Counter(v['teacher'] for v in selected))
