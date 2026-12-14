"""Test the hypothesis T(b)=T(1)^b with an intentionally indistinguishable negative world."""
from rx_v14_witness import *
def power(dense):
    ans=dense.copy()
    proven=0
    for lang in LANG:
        for verb in lang[1:3]:
            r=ix[verb];p=np.arange(8)
            for b in range(1,8):
                p=dense[r,1,p]
                if b<4:
                    if not np.array_equal(p,dense[r,b]):raise ValueError('composition unsupported')
                    proven+=8
                else:ans[r,b]=p
    return ans,proven
def test_operator(s):
    tok=syntax(s)
    # Only known ranges in human-facing mode. Never deploy extrapolation by default.
    r=operator(s)
    j=next(i for i,l in enumerate(LANG) if l[0]==tok[0])
    v=int(tok[1])
    for w,b in zip(tok[2::2],tok[3::2]):
        v=[0,v+int(b),v-int(b),2*v][LANG[j].index(w)]%8
    if r['language']!=j or r['value']!=v:raise ValueError('unsupported result')
    r['verified']=True
    return r
def evaluate(seed,odd=False):
    run=Run((f'odd-{seed}' if odd else f'power-{seed}'),'H5+H6',seed,checkpoint=sha(P/f'anchor-latent-{seed}/512.pt'))
    net=load_model(seed);dense,*_=compile_model(net)
    t=clock();pred,checks=power(dense);prep=clock()-t
    trials=[];g=np.random.default_rng(seed+300)
    mapping=np.array([[ix[t] for t in l[:3]] for l in LANG])
    for length in ((31,127) if odd else (1,32,128)):
        n=768;x=g.integers(8,size=n);ops=g.integers(1,3,(length,n));num=g.integers(4,8,size=(length,n));addr=mapping[np.arange(n)%3,ops]
        for world in ('stationary','shift4','shift6'):
            # Identical transitions on observed examples. Two possible change points.
            def env(x,q,b):
                shift=0 if world=='stationary' else (b>=int(world[-1])).astype(int)
                return (x+np.where(q==1,b,-b)+shift)%8
            gold=x.copy()
            for q,b in zip(ops,num):gold=env(gold,q,b)
            for method in ['raw','power','audit4','audit46']:
                start=clock();y=x.copy();threshold=8
                if method in ('audit4','audit46'):
                    for b in ([4] if method=='audit4' else [4,6]):
                        if env(0,1,np.array(b))!=pred[mapping[0,1],b,0]:
                            threshold=b;break
                table=dense if method=='raw' else pred
                for a,b in zip(addr,num):
                    y=table[a,b,y]
                    if threshold<8:y=(y+(b>=threshold))%8
                trials.append(dict(world=world,length=length,method=method,n=n,hits=int((y==gold).sum()),seconds=clock()-start,
                    queries=0 if method in ['raw','power'] else 1 if method=='audit4' or threshold==4 else 2))
    run.finish(trials=trials,checks=checks,prep=prep)
    print(seed,[(r['world'],r['method'],r['hits']) for r in trials if r['length']==(127 if odd else 128)])
if __name__=='__main__':
    for s in [2609,2617,2621]:evaluate(s,'odd' in sys.argv)
