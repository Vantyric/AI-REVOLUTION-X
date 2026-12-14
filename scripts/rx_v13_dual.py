"""Fast local associative updates. Test selective routing under partial information."""
from rx_v13_operations import *
def environment(seed):
    rng=np.random.default_rng(seed)
    keys=rng.normal(size=(8,12))
    M,A,B=world(seed)
    M=M.copy()
    # Two aliases share a function. For some other tasks the first cue is identical in distribution.
    packs=[]
    for n in [128,128,256]:
        idx=np.arange(n)%D
        views=keys[np.arange(K)//2,None,None]+rng.normal(0,.65,(K,n,4,12))
        context=(np.arange(K)%2)[:,None,None]*2-1+rng.normal(0,.54,(K,n,4))
        packs.append((idx,views,context,M[:,idx]))
    return packs,M
def cue(pack,v,ctx):
    z=pack[1][:,:,:v].mean(2)
    if ctx:z=np.concatenate([z,pack[2][:,:,:v].mean(2)[:,:,None]*1.4],2)
    return z
def adapt(seed,views,context,mode):
    (tr,va,te),oracle=environment(seed)
    X,A,B=[cue(k,views,context) for k in [tr,va,te]]
    exp=Run(f'dual-{mode}-{int(context)}-{views}-{seed}','core',seed,data=digest(*tr,*va,*te),mode=mode,views=views,context=context)
    keys=[];memory=[];pointer=[];decisions=[]
    def predict(x,q,ideal=False):
        if not len(keys):return np.zeros((len(x),len(q)),int)
        codes=np.arange(len(x))[:,None] if ideal else nearest(x,np.array(keys))
        return np.asarray(memory)[np.asarray(pointer)[codes],q[None,:]]
    hist=[];hard=[];sizes=[];runtimes=[];active=[]
    for i in range(K):
        tab=np.zeros((D,D),int)
        np.add.at(tab,(tr[0],tr[3][i]),1)
        fn=tab.argmax(1)
        existing=next((j for j,f in enumerate(memory) if (f==fn).all()),None)
        prev=predict(A[:i],va[0])
        keys.append(X[i].mean(0))
        if existing is None:memory.append(fn)
        pointer.append(existing if existing is not None else len(memory)-1)
        accepted=True;delta=0.
        if mode=='guard' and i:
            cand=predict(A[:i+1],va[0])
            delta=float(np.min((cand[:i]==va[3][:i]).mean(1)-(prev==va[3][:i]).mean(1)))
            if delta<0 or np.mean(cand[i]==va[3][i])<.95:
                accepted=False;keys.pop();pointer.pop()
                if existing is None:memory.pop()
        decisions.append('reject' if not accepted else 'merge' if existing is not None else 'add')
        tic=clock()
        pred=predict(B[:i+1],te[0],mode=='oracle')
        runtimes.append(clock()-tic)
        v=pred==te[3][:i+1]
        hist.append(v.mean(1).tolist());hard.append(v.astype(int).tolist())
        sizes.append(sum(np.asarray(a).nbytes for a in [keys,memory,pointer]))
        active.append(len(memory))
        np.savez(exp.path/f'{i+1}.npz',keys=keys,bank=memory,index=pointer)
    # If context is withheld, a best possible task-pair choice is bounded even with perfect pair identity.
    ceiling=.5+.5*float(np.mean(oracle[::2]==oracle[1::2]))
    forgotten=mean(max(t[i] for t in hist[i:])-hist[-1][i] for i in range(15))
    save(exp.path/'outcomes.json',hard)
    e=exp.finish(matrix=hist,scores=[mean(hist[n-1]) for n in [4,8,16]],actions=decisions,units=active,
                 bytes=sizes,forget=forgotten,seconds_by_stage=runtimes,single_bound=ceiling)
    print(exp.path.name,[round(x,3) for x in e['scores']],decisions.count('reject'),sizes[-1],round(ceiling,3))
if __name__=='__main__':
    for seed in seeds:
        for context in [False,True]:
            for views in [1,4]:
                for mode in ['bank','guard']:adapt(seed,views,context,mode)
        adapt(seed,1,True,'oracle')
