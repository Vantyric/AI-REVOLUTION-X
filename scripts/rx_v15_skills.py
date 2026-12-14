"""Bounded, head-only learning in a supplied basis. No prompt ingestion."""
from rx_v15_common import *
skills=['product','square-gap','parity','distance']
def features(x):
    a,b=x.T
    return np.stack([a*b,a*a,b*b,abs(a-b),a%2,b%2,(a%2)*(b%2),a,b,np.ones(len(x))],1)
def truth(i,x):
    a,b=x.T
    return [a*b,(a-b)**2,(a+b)%2,abs(a-b)][i]
def apply(candidate,k,a,b):
    assert k in skills and 0<=a<=31 and 0<=b<=31
    i=skills.index(k);x=np.array([[a,b]])
    z=int(np.rint((features(x)@candidate[i])[0]))
    if z!=int(truth(i,x)[0]):raise ValueError()
    return z
def sample(seed):
    rng=np.random.default_rng(seed);pool=np.indices((16,16)).reshape(2,-1).T
    return [rng.permutation(pool)[:64] for _ in skills],np.indices((16,16)).reshape(2,-1).T+16
def fit(seed,method,p=None):
    x,test=sample(seed);t=clock();weights=np.zeros(50);pc=np.eye(50)*1e6
    v=np.zeros_like(weights);mom=v.copy();n=0;history=[];replay=[];targets=[];cost=0;when=[];budgets=[]
    def design(k,rows):
        d=np.zeros((len(rows),50));d[:,10*(k+1):10*(k+2)]=features(rows)
        if method!='isolated':d[:,:10]=features(rows)
        return d
    ref=[(design(j,test),truth(j,test)) for j in range(4)]
    def hits(w):return [int((np.rint(a@w)==y).sum()) for a,y in ref]
    base=hits(weights)
    for i,rows in enumerate(x):
        X=design(i,rows);Y=truth(i,rows)
        ts=clock();arrivals=None
        if method in ['analytic','replay','null','cost','matched']:
            A=np.vstack(replay) if replay else np.zeros((0,50));b=A@weights
            plain=np.linalg.lstsq(X,Y-X@weights,rcond=None)[0]
            B=np.eye(50)-np.linalg.pinv(A)@A
            protected=B@np.linalg.lstsq(X@B,Y-X@weights,rcond=1e-10)[0]
            full=np.linalg.lstsq(np.vstack([A,X]),np.r_[b,Y],rcond=None)[0]-weights
            options=[plain,protected,full,plain*np.linalg.norm(protected)/max(np.linalg.norm(plain),1e-12),np.zeros(50)]
            def score(u):
                new=np.mean(np.abs(X@(weights+u)-Y)<.25)
                old=np.mean(np.abs(A@u)<.25) if len(b) else 1.
                return new+2*old-1e-4*np.linalg.norm(u)-1e-5*(np.abs(u)>1e-7).sum()
            k={'analytic':0,'null':1,'replay':2,'matched':3}.get(method)
            if k is None:k=int(np.argmax([score(u) for u in options]))
            weights+=options[k];budgets.append(k);n+=1
        elif method.startswith('adam'):
            a=np.vstack([*replay,X]) if method=='adam-replay' else X
            b=np.concatenate([*targets,Y]) if method=='adam-replay' else Y
            for step in range(400):
                g=2*a.T@(a@weights-b)/len(b);n+=1
                mom=.9*mom+.1*g;v=.999*v+.001*g*g
                weights-=.05*(mom/(1-.9**n)/np.sqrt(v/(1-.999**n)+1e-8)+.01*weights)
        else:
            for idx,(a,b) in enumerate(zip(X,Y)):
                gain=pc@a/(1+a@pc@a);weights+=gain*(b-a@weights);pc-=np.outer(gain,a@pc);n+=1
                if arrivals is None and hits(weights)[i]>=244:arrivals=[idx+1,clock()-ts]
        cost+=clock()-ts;when.append(arrivals)
        replay.append(X[:20]);targets.append(Y[:20]);history.append(hits(weights))
        if p:np.savez(p/f'after-{i}.npz',w=weights,P=pc,m=mom,v=v,steps=n,X=x,Y=[truth(k,r) for k,r in enumerate(x)],seed=seed)
    W=weights[10:].reshape(4,10)+(weights[:10] if method!='isolated' else 0)
    if p:np.save(p/'heads.npy',W)
    stop=clock()
    losses=sum(max(0,history[j][j]-history[k][j]) for j in range(4) for k in range(j+1,4))
    return dict(method=method,seed=seed,baseline=base,hits=history,losses=losses,budgets=budgets,steps=n,arrivals=when,
        update_s=cost,total_s=stop-t,bytes=W.nbytes,digest=digest(W),qualified=min(history[-1])>=244 and losses==0)
if __name__=='__main__':
    for s in seeds:
        for method in ['rls','adam','adam-replay','replay','analytic','null','matched','isolated','cost']:
            job=Run(f'skill-{method}-{s}','skills',s,method=method)
            r=fit(s,method,job.path);job.finish(metrics=r)
            if s==seeds[0]:print(method,r['hits'][-1],r['losses'])
