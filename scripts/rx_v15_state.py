"""Supervision, order, data diversity, and causality ablations."""
from rx_v15_common import *
from rx_v15_voices import make
def regress(X,y,lam=.1):return np.linalg.solve(X.T@X+lam*np.eye(X.shape[1]),X.T@y)
def digits(seed):
    job=Run(f'digits-{seed}','compiler',seed)
    def vector(doc,binding):
        x=collections.Counter();words=doc.split()
        for i,w in enumerate(words):
            if w.isdigit() and (i==0 or not words[i-1].isdigit()):
                j=i
                while j<len(words) and words[j].isdigit():j+=1
                v=int(''.join(words[i:j]))
                x[words[i-1] if binding else 'num']+=v
        return x
    def dataset(s,n,d,high=False,swap=False):
        _,_,tx,z=make(s,n,d,high,swap);return tx,np.array([r[-1][-1] for r in z])
    tr,Y=dataset(seed,512,[1,2]);rows=[]
    for binding in (True,False):
        X=[vector(s,binding) for s in tr]
        names=sorted(set().union(*X));matrix=lambda a:np.array([[row[k] for k in names] for row in a])
        w=regress(matrix(X),Y,.0001)
        for shift,(d,h,swap) in enumerate([([3,5,8],False,False),([1,2],True,True),([8],True,True)]):
            tx,y=dataset(seed+shift+47,384,d,h,swap)
            for noisy in (True,False):
                t=clock();blobs=[vector(s.replace('received','collected').replace('فقدت','ضاع') if noisy else s,binding) for s in tx]
                v=matrix(blobs)@w;valid=np.array([not set(z).difference(names) for z in blobs])
                rows.append(dict(binding=binding,shift=shift,noisy=noisy,exact=int((np.rint(v)==y).sum()),accepted=int(valid.sum()),wrong_pass=int(((np.rint(v)!=y)&valid).sum()),time=clock()-t))
        if binding:save(job.path/'weights.json',dict(zip(names,w.tolist())))
    job.finish(rows=rows)
def policy(seed):
    job=Run(f'policy-{seed}','compute',seed)
    rng=np.random.default_rng(seed)
    def data(n,noise):
        y=rng.choice([-1,1],n);conf=rng.uniform(.1,1,n)
        z=y[:,None]*conf[:,None]+noise*rng.normal(size=(n,8))
        sums=z.cumsum(1);ok=(sums*y[:,None]>0)
        X=np.stack([np.ones(n),np.abs(sums[:,1]),np.abs(z[:,1]-z[:,0]),(z[:,1]*z[:,0]>0)],1)
        return X,ok,sums
    X,y,_=data(4096,.9);w=regress(X,y[:,-1].astype(float)-y[:,1])
    rows=[]
    for noise in (.5,.9,1.6):
        X,ok,z=data(4096,noise)
        for arm in ('two','all','stable','benefit','random'):
            t=clock()
            if arm=='benefit':idx=np.where(X@w>.055,7,1);ratio=(idx==7).mean()
            elif arm=='stable':idx=np.where(z[:,1]*z[:,0]>0,1,7)
            elif arm=='random':idx=np.where(rng.random(len(X))<ratio,7,1)
            else:idx=np.full(len(X),1 if arm=='two' else 7)
            rows.append(dict(noise=noise,arm=arm,cost=clock()-t,hits=int(ok[np.arange(len(X)),idx].sum()),steps=float(1+idx.mean())))
    job.finish(rows=rows)
def causal(seed):
    job=Run(f'causal-{seed}','perception',seed)
    rng=np.random.default_rng(seed);rows=[]
    # Latent sign with two spurious cues, observation noise shared across interventions.
    y=rng.choice([-1,1],(4096,3));E=rng.normal(size=y.shape)
    def x(k):return np.column_stack([y[:,0]+.65*E[:,0],k*y[:,0]+(1-abs(k))*y[:,1]+.25*E[:,1],k*y[:,0]+(1-abs(k))*y[:,2]+.23*E[:,2]])
    for diverse in (False,True):
        X=x(1)[:512];X[256:]=x(0 if diverse else 1)[256:512]
        for penalty in (0.,1.):
            diff=(x(1)-x(-1))[:512]*penalty
            w=regress(np.vstack([X,diff]),np.r_[y[:512,0],np.zeros(512)])
            rows.append(dict(diverse=diverse,relation=penalty,shift=int((np.sign(x(-1)[512:]@w)==y[512:,0]).sum()),clean=int((np.sign(x(1)[512:]@w)==y[512:,0]).sum())))
    # Noisy nonnumeric worlds. Three symbol encodings, held classes as combinations.
    n=3072;v=rng.choice([-1,1],(n,4));latent=(v>0).astype(float);target=latent[:,0]*latent[:,1]
    rnd=rng.normal(size=(4,16));images=np.sign(v@rnd)+rng.normal(0,.6,(n,16))
    symbols=np.eye(8)[np.arange(4)*2+(v>0).astype(int)].reshape(n,32)
    text=np.concatenate([symbols[:,8:],symbols[:,:8]],1)+rng.normal(0,.25,(n,32))
    ids=np.where((v[:,2]!=1)|(v[:,3]!=1))[0][:512];test=np.where((v[:,2]==1)&(v[:,3]==1))[0]
    metrics=[]
    for name,M in [('image4x4',images),('symbol',symbols),('text',text)]:
        for count in [0,32,512]:
            if count:
                W=regress(M[ids[:count]],latent[ids[:count]])
                z=M@W
                H=np.c_[z,z[:,0]*z[:,1]]
            else:H=M
            for k in (12,64):
                w=regress(H[ids[:k]],target[ids[:k]])
                metrics.append(dict(source=name,states=count,target=k,hits=int(((H[test]@w>.5)==target[test]).sum()),n=len(test)))
    job.finish(rows=rows,metrics=metrics)
def delay(seed):
    job=Run(f'delay-{seed}','curriculum',seed)
    rng=np.random.default_rng(seed);X=rng.normal(size=(4096,12));w=rng.normal(size=12)
    y=np.sign(X@w);v=np.zeros(12)
    def step(u,i):
        a=X[i];return u+.12*(y[i]-a@u)*a/(1+a@a)
    result=[]
    for method in ('random','error','delayed'):
        start=clock();u=v.copy();curve=[]
        for j in range(0,512,8):
            group=list(range(j,j+8))
            def acc(q,l=512,h=640):return float((np.sign(X[l:h]@q)==y[l:h]).mean())
            def score(i):
                q=step(u,i)
                for k in range(j+640,j+644):q=step(q,k)
                return acc(q)
            if method=='delayed':group.sort(key=score,reverse=True)
            if method=='error':group.sort(key=lambda i:y[i]*(X[i]@u))
            for i in group:u=step(u,i)
            if j%64==56:curve.append(acc(u,1200,4096))
        result.append(dict(method=method,curve=curve,seconds=clock()-start))
    job.finish(rows=result)
def branching(seed):
    job=Run(f'branch-{seed}','fusion',seed)
    rng=np.random.default_rng(seed)
    def matrix(n,long):
        X=rng.integers(1,9,(n,4));a,b,c,d=X.T
        if long:c+=10
        y=np.array([sum((i if i%2 else -i)*v for i in range(1,count+1))+u for u,v,count,_ in X])
        # Learn which aggregate matters from a finite library.
        features=np.c_[X,np.ones(n),*[b*np.array([sum(i for i in range(1,k+1) if i%p==r) for k in c]) for p in (1,2,3,4) for r in range(p)]]
        return features,y
    a,b=matrix(128,False);t,y=matrix(512,True)
    pred=[]
    for cols in (5,6,8,15):
        w=np.linalg.lstsq(a[:,:cols],b,rcond=None)[0]
        pred.append(int((np.rint(t[:,:cols]@w)==y).sum()))
    job.finish(hits=pred)
if __name__=='__main__':
    for s in seeds:
        for fn in (digits,policy,causal,delay,branching):fn(s)
