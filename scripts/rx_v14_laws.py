"""Finite laws, unknown non-cyclic operators, active experiments and safe composition."""
from rx_v14_common import *
def experiments(seed):
    rg=np.random.default_rng(seed)
    labels=np.arange(17);families=[];tables=[]
    for name,fn in [('affine',lambda x,a,b:(a*x+b)%17),('quad',lambda x,a,b:(x*x+a*x+b)%17),('hinge',lambda x,a,b:np.minimum((x+a)%17,b)),('xor',lambda x,a,b:((x^a)+b)%17)]:
        for a in [1,3,5,7]:
            for b in [3,6,9,14]:families.append(name);tables.append(fn(labels,a,b))
    M=np.stack(tables);candidates=rg.permutation(len(M));out={}
    for arm in ['random','rare','unresolved','gain','poly']:
        rows=[];t=clock()
        for k in candidates:
            possible=np.ones(len(M),bool);unused=list(range(12));seen=[];curve=[];start=clock()
            for step in range(8):
                votes=[np.bincount(M[possible,i],minlength=17) for i in unused]
                if arm in ['random','poly']:idx=int(rg.integers(len(unused)))
                elif arm=='rare':idx=int(np.argmin([np.bincount(M[:,i],minlength=17).max() for i in unused]))
                elif arm=='unresolved':idx=next((i for i,v in enumerate(votes) if np.count_nonzero(v)>1),0)
                else:idx=int(np.argmin([v@v for v in votes]))
                x=unused.pop(idx);obs=M[k,x];possible&=M[:,x]==obs;seen.append(x)
                if arm=='poly':
                    # A smaller symbolic family with no hinge or XOR.
                    p=np.arange(32);err=(M[p][:,seen]!=M[k,seen]).sum(1);p=p[err==err.min()]
                else:p=np.flatnonzero(possible)
                pred=np.array([np.bincount(column).argmax() for column in M[p,12:].T])
                curve.append([len(p),int(sum(pred==M[k,12:])),int(np.any(np.ptp(M[p,12:],axis=0)>0))])
            rows.append(dict(k=int(k),family=families[k],seen=seen,curve=curve,seconds=clock()-start))
        out[arm]=dict(rows=rows,seconds=clock()-t)
    return out
def hidden(seed,n):
    # Each observed edge is an unknown permutation constrained by differences in latent coordinates.
    rg=np.random.default_rng(seed+n);p=rg.permutation(n);rev=p.argsort()
    table=rev[(p[:,None]+np.arange(n))%n]
    # One complete anchor cycle, other arrows observed only once. No search over n! orders.
    start=clock();order=[0]
    for _ in range(n-1):order.append(int(table[order[-1],1]))
    assert len(set(order))==n
    coords=np.argsort(order)
    pred=np.array(order)[(coords[:,None]+coords[table[0]])%n]
    return dict(n=n,queries=2*n-1,hits=int((pred==table).sum()),seconds=clock()-start)
def transducer(seed,n):
    # Noninvertible, noncommuting maps. The hidden oracle is never called by the learned executor.
    rg=np.random.default_rng(seed+n);states=np.arange(n)
    rules=np.stack([rg.integers(0,n,n) for _ in range(10)])
    rules[0]=states;rules[-1]=rules[1];rules[-2]=np.zeros(n,int)
    emit=rg.integers(0,3,n);emit[:3]=[0,1,2]
    def signatures(q):return np.c_[emit,q[rules].T]
    q=emit;history=[]
    while True:
        _,inv=np.unique(signatures(q),axis=0,return_inverse=True)
        history.append(int(len(np.unique(inv))))
        if len(np.unique(inv))==len(np.unique(q)):break
        q=inv
    # Fit transition tables from complete shuffled input/output pairs.
    pairs=rg.permutation(10*n);learn=np.zeros_like(rules)
    for z in pairs:learn[z//n,z%n]=rules[z//n,z%n]
    uniq,idx=np.unique(learn,axis=0,return_inverse=True)
    results={}
    for length in [16,64,256]:
        keys=rg.integers(10,size=(length,512));v=rg.integers(n,size=512)
        def product(a):
            while len(a)>1:a=np.take_along_axis(a[1::2],a[::2],axis=2)
            return a[0,np.arange(len(v)),v]
        spans=[];truth=None
        for mode in ['serial','tree','factored','approx']:
            times=[]
            for _ in range(4):
                tic=clock()
                if mode=='serial':
                    z=v
                    for col in keys:z=learn[col,z]
                else:
                    inp=learn[keys] if mode=='tree' else uniq[idx[keys]] if mode=='factored' else learn[keys%8]
                    z=product(inp)
                times.append(clock()-tic)
            if truth is None:truth=z
            spans.append(dict(mode=mode,hits=int((z==truth).sum()),seconds=statistics.median(times[1:])))
        results[str(length)]=spans
    # Joint behavior shared across non-additive products on three variables. Include address cost.
    packed={}
    for kind in ['nonlinear','random']:
        x,y,z=np.indices((n,n,n));f=((x*y)^z)%n if kind=='nonlinear' else rg.integers(0,n,(n,n,n))
        raw=np.stack([learn[1][f],learn[2][f],learn[3][f]],-1).astype('uint8')
        # Compress first two dimensions if all continuations agree.
        reps,ix=np.unique(raw.reshape(n*n,-1),axis=0,return_inverse=True)
        ids=ix.astype('uint8' if len(reps)<=256 else 'uint16').reshape(n,n);small=reps.reshape(-1,n,3)
        a,b,c=rg.integers(n,size=(3,65536));times=[[],[]]
        for j in range(10):
            for k in [j%2,1-j%2]:
                start=clock();u=raw[a,b,c] if k==0 else small[ids[a,b],c]
                times[k].append(clock()-start)
        assert np.array_equal(raw,small[ids])
        packed[kind]=dict(raw=raw.nbytes,packed=small.nbytes+ids.nbytes,ms=[1000*statistics.median(t) for t in times],pairs=len(reps))
    return dict(states=n,initial=3,history=history,unique_ops=len(uniq),aliases=10-len(uniq),compose=results,pack=packed)
def consolidate(seed):
    # 32-task operator bank with indistinguishable pairs. Ask for the minimal missing context.
    rg=np.random.default_rng(seed);tab=rg.integers(0,16,(32,16),dtype=np.int16)
    tab[::7]=tab[1];bank,index=np.unique(tab,axis=0,return_inverse=True)
    task=rg.integers(0,32,4096);key=task//2;slot=rg.integers(0,16,len(task));truth=tab[task,slot]
    rows=[]
    for method in ['none','always','on-disagreement']:
        tic=clock();u=bank[index[2*key],slot];v=bank[index[2*key+1],slot]
        ask=(u!=v) if method=='on-disagreement' else np.full(len(u),method=='always')
        ans=np.where(ask&(task%2==1),v,u)
        rows.append(dict(method=method,hits=int(sum(ans==truth)),n=len(u),asked=int(sum(ask)),seconds=clock()-tic))
    return dict(cost=bank.nbytes+index.nbytes,units=len(bank),scores=rows)
if __name__=='__main__':
    for seed in [2401,2423,2437]:
        exp=Run(f'laws-{seed}','ODL',seed,dimensions=[8,12,16],queries=8)
        items=experiments(seed);save(exp.path/'acquisition.json',items)
        out={k:dict(hits=[sum(r['curve'][j][1] for r in v['rows']) for j in range(8)],unresolved=sum(r['curve'][-1][-1] for r in v['rows']),seconds=v['seconds']) for k,v in items.items()}
        r=exp.finish(inquiry=out,order=[hidden(seed,n) for n in (8,12,16)],state=[transducer(seed,n) for n in (8,12,16)],dual=consolidate(seed))
        print(seed,[v['hits'][2] for v in out.values()],r['dual']['units'])
