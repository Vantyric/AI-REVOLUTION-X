"""Read-only reopening of fitted states. Load only owned, hash-checked local artifacts."""
from rx_v13_orbit import *
from rx_v13_discovery import infer
import argparse
def check():
    out={}
    def mark(key,n):out[key]=out.get(key,0)+n
    for d in sorted(P.glob('orbit-*/')):
        info=read(d/'result.json');s=info['settings']
        test=data(info['seed'],768,[5,6],True,s['unstructured'])
        for arm in info['scores']:
            record=read(d/(arm+'.json'))
            model=({int(k):v for k,v in record['keys'].items()},set(record['labels']),
                {(x,tuple(map(tuple,y))):z for (x,y),z in record['table']},
                {tuple(k):tuple(v) for k,v in record['forms']})
            assert record['bits']==[int(predict(model,x,'rank')==y) for x,y in test]
            mark('orbit',len(test))
    from rx_v13_neural import make
    for d in sorted(P.glob('posterior-*/')):
        r=read(d/'result.json')
        b=int(d.name.split('-')[1]);x,y,_=make(b,'sum',256,128,r['seed']+678)
        deploy=torch.load(d/'compiled.pt',map_location='cpu',weights_only=True)
        idx=((x[:,:,0]*b+x[:,:,1])*b+x[:,:,2]).numpy().T
        correct=(infer(deploy['table'].numpy(),idx).T==y.numpy()).all(1)
        assert int(correct.sum())==r['compiled'];mark('posterior',len(correct))
    for d in sorted(P.glob('discovery-*/')):
        from rx_v13_compile import prove
        r=prove(d);assert r['violations']==0;mark('transition',r['transitions'])
    return out
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--record',action='store_true')
    args=ap.parse_args()
    if not args.record:
        manifest=read(P/'HANDOVER/RX-CORE-EXPERIMENT-REGISTRY.json')
        for f,h in manifest['files'].items():assert sha(f)==h,f
    outcomes=check()
    print(outcomes)
    if args.record:save(P/'replay.json',outcomes)
