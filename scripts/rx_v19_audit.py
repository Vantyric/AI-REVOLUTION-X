from rx_v19_common import *
import zipfile
def main():
    job=Run('audit','prior releases',0)
    results={}
    for i in range(11,19):
        d=P.parent/f'v{i}/HANDOVER';table={}
        for line in (d/'SHA256SUMS.txt').read_text().splitlines():
            if line.strip():
                h,path=line.split(maxsplit=1);table[str(d/path.strip('*'))]=h
        checks=read(next(d.glob('*EXPERIMENT-REGISTRY.json'))).get('files',{})
        if isinstance(checks,dict):table.update({k:h for k,h in checks.items() if isinstance(h,str)and len(h)==64})
        fail=[k for k,h in table.items()if not Path(k).is_file()or sha(k)!=h]
        archives={}
        for p in d.parent.glob('*.zip'):
            with zipfile.ZipFile(p)as z:assert z.testzip()is None
            archives[p.name]=sha(p)
        print(i,len(table),len(fail),fail[:3])
        results[i]=dict(checked=len(table),fail=fail,zips=archives)
    assert not results[17]['fail'] and not results[16]['fail']
    assert (S/'bundle.sha256').read_text().strip()in results[17]['zips'].values()
    import torch
    cs={}
    for path in [D/'1024.pt',D/'2560.pt',S/'lm-2560-reset-1701/512.pt',S/'tier2-1701/2048.pt']:
        r=torch.load(path,map_location='cpu',weights_only=True)
        assert r['tokenizer']==sha(V/'corpus/tok.json') and r['opt']['state'] and r['rng'].numel()>0
        assert all(torch.isfinite(w).all()for w in r['weights'].values())
        cs[str(path)]=dict(sha=sha(path),keys=sorted(r.keys()),tokenizer=r['tokenizer'],params=sum(x.numel()for x in r['weights'].values()))
    job.finish(results=results,states=cs)
if __name__=='__main__':main()
