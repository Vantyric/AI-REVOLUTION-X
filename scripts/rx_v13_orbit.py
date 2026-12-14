"""Learn a shared ordering from incomplete observed functions up to rotation and reflection.
No coordinates, labels for operations, or word boundaries at inference.
"""
from rx_v13_align import *
from rx_v13_bridge import LETTERS
def complete(m,search):
    keys,labels,tab,forms=m
    if len(labels)!=8:return m,0
    a,*others=sorted(labels)
    cycles=np.array([[a,*t] for t in itertools.permutations(others) if t[0]<t[-1]]) if search else np.array([sorted(labels)])
    inv=np.zeros((len(cycles),len(VOC)),int)
    inv[np.arange(len(inv))[:,None],cycles]=np.arange(8)
    constraints=collections.defaultdict(list)
    for (s,key),out in tab.items():constraints[key].append((s,out))
    keep=np.ones(len(cycles),bool)
    for cases in constraints.values():
        x,y=np.array(cases).T
        diff=inv[:,None,y]-np.array([1,-1])[None,:,None]*inv[:,None,x]
        keep&=np.any(np.all((diff-diff[:,:,:1])%8==0,2),1)
    if not keep.any():return m,0
    result=tab.copy()
    for key,cases in constraints.items():
        completions=set()
        for cycle,lookup in zip(cycles[keep],inv[keep]):
            for sign in (1,-1):
                offsets={(lookup[y]-sign*lookup[x])%8 for x,y in cases}
                if len(offsets)==1:
                    completions.add(tuple(int(cycle[(sign*lookup[x]+next(iter(offsets)))%8]) for x in sorted(labels)))
        if len(completions)==1:
            for x,y in zip(sorted(labels),next(iter(completions))):result[x,key]=y
    return (keys,labels,result,forms),int(keep.sum())
def data(seed,n,depth,shift,random_world):
    rg=random.Random(seed);cipher=dict(zip(LETTERS,rg.sample(LETTERS,8)))
    functions={k:rg.sample(LETTERS,8) for k in range(-4,5)}
    x,l,y,meta,_=corpus(n,seed+(300 if shift else 0),depth,shift)
    pairs=[]
    for row,size,ans,(_,start,*moves) in zip(x.tolist(),l.tolist(),y.tolist(),meta):
        p=start
        for d in moves:
            p=LETTERS.index(functions[d][p]) if random_world else ((-p if d<0 else p)+d)%8
        pairs.append((tuple(cipher.get(u,u) for u in row[:size]),(*ans[:2],cipher[LETTERS[p]])))
    return list(dict.fromkeys(pairs))
def run(seed,random_world):
    raw=data(seed,4000,[1],False,random_world);assert len(raw)==192
    random.Random(seed+2).shuffle(raw)
    test=data(seed,768,[5,6],True,random_world)
    for n in (72,96,120,144,192):
        exp=Run(f'orbit-{int(random_world)}-{n}-{seed}','ODL',seed,examples=n,unstructured=random_world,
            train=hashlib.sha256(repr(raw[:n]).encode()).hexdigest(),dev=hashlib.sha256(repr(test).encode()).hexdigest())
        start=clock();m=fit(raw[:n]);fit_s=clock()-start;stats={}
        for arm in ['raw','alphabet','search']:
            tic=clock()
            model,k=(m,None) if arm=='raw' else complete(m,arm=='search')
            t=clock()-tic
            assert all(model[2][key]==a for key,a in m[2].items())
            tic=clock();out=[predict(model,x,'rank') for x,y in test];elapsed=clock()-tic
            bits=[int(a==y) for a,(_,y) in zip(out,test)]
            save(exp.path/(arm+'.json'),dict(bits=bits,table=list(model[2].items()),keys=model[0],labels=sorted(model[1]),forms=list(model[3].items())))
            stats[arm]=dict(hits=sum(bits),n=len(bits),reject=out.count(None),cycles=k,seconds=elapsed,search_s=t,entries=len(model[2]))
        exp.finish(fit_s=fit_s,scores=stats)
        print(exp.path.name,[v['hits'] for v in stats.values()],k)
if __name__=='__main__':
    for seed in [1493,1499,1511]:
        for rw in [False,True]:run(seed,rw)
