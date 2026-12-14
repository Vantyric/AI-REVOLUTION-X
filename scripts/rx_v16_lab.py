"""Companion controls for the independent learner. Small synthetic worlds only."""
from rx_v16_common import *
def fit(x,y,r=.05):return np.linalg.solve(x.T@x+r*np.eye(x.shape[1]),x.T@y)
def worlds(s):
    job=Run(f'worlds-{s}','simulation',s)
    rng=np.random.default_rng(s);rows=[]
    # A hidden actuator reverses repeatedly. Only signed improvement feedback, no state oracle.
    for i in range(72):
        target=np.array([45,105,160])+rng.integers(-6,7,3)
        changes=set(rng.choice(np.arange(10,180),5,replace=False))
        for mode in ('static','recent','estimate'):
            x=belief=0;sign=mapping=1;prev=[];best=0;bumps=0
            for step in range(256):
                if step in changes:sign*=-1
                move=mapping*(1 if belief<target[best] else -1)
                old=x;x+=move*sign;belief+=move*mapping
                good=abs(x-target[best])<abs(old-target[best])
                prev.append(good)
                if not good:
                    bumps+=1
                    if mode=='recent' or (mode=='estimate' and sum(prev[-3:])<=1):
                        mapping=-mapping
                    if mode!='static':belief-=2
                if x==target[best]:
                    best+=1
                    if best==3:break
            rows.append(dict(mode=mode,success=best==3,steps=step+1,goals=best,errors=bumps))
    # Directed unit graphs with stochastic shortcuts, unreachable endpoints.
    import heapq
    graphs=[]
    for case in range(60):
        n=100;A=np.zeros((n,n),bool)
        for i in range(n-1):A[i,i+1]=True
        A[rng.integers(0,n,125),rng.integers(0,n,125)]=True
        if case%4==0:A[:,-1]=False
        D=np.full(n,999);D[-1]=0
        for _ in range(10):
            D=np.minimum(D,np.where(A,D[None,:]+1,999).min(1))
        X=np.c_[np.ones(n),np.arange(n),A.sum(1),A[:,-1]]
        if case==0:freq=[]
        if case<10:
            if D[0]<999:freq.append((X[D<999],D[D<999]))
            continue
        w=fit(np.vstack([v[0] for v in freq]),np.concatenate([v[1]for v in freq]))
        for method in ('vector','dijkstra','bfs','astar','learned'):
            start=clock();calls=0;steps=-1
            if method=='vector':
                reach=np.zeros(n,bool);reach[0]=True;visited=reach.copy();d=0
                while reach.any():
                    if reach[-1]:steps=d;break
                    calls+=int(reach.sum());reach=A[reach].any(0)&~visited;visited|=reach;d+=1
            else:
                q=[(0,0,0)];seen={};fifo=collections.deque([(0,0,0)])
                while (fifo if method=='bfs' else q):
                    _,d,u=fifo.popleft() if method=='bfs' else heapq.heappop(q)
                    if u==99:steps=d;break
                    if seen.get(u,999)<=d:continue
                    seen[u]=d;calls+=1
                    for v in np.flatnonzero(A[u]):
                        h=float(X[v]@w)if method=='learned'else int(v!=99) if method=='astar'else 0
                        if method=='bfs':fifo.append((0,d+1,v))
                        else:heapq.heappush(q,(d+1+h,d+1,v))
            if method=='vector':expected=steps
            graphs.append(dict(mode=method,correct=steps==expected,found=steps>=0,calls=calls,time=clock()-start))
    job.finish(rows=rows,graphs=graphs)
def law(s):
    job=Run(f'laws-{s}','inquiry',s)
    rng=np.random.default_rng(s)
    domain=np.arange(1,101)
    def f(t,k,m):
        z=np.maximum(domain-t,0)
        return domain+k*[z,z*z,np.minimum(z,7),z%5][m]
    H=np.array([f(t,k,m)for t in range(9,80,5)for k in [1,3,5] for m in range(3)])
    rows=[]
    for j in range(120):
        y=f(int(rng.integers(9,76)),int(rng.integers(1,6)),j%4)
        for arm in ('uniform','random','split','cost'):
            pool=H.copy();queries=[];t0=clock()
            for k in range(5):
                allowed=np.array(sorted(set(range(10,81,2))-set(queries)))
                if arm=='uniform':q=10+16*k
                elif arm=='random':q=int(rng.choice(allowed))
                else:
                    score=[len(np.unique(pool[:,i]))/(1+i*.03 if arm=='cost'else 1)for i in allowed]
                    q=int(allowed[np.argmax(score)])
                queries.append(q);err=abs(H[:,queries]-y[queries]).sum(1)
                pool=H[err==err.min()]
            guess=pool[0];rows.append(dict(mode=arm,kind=j%4,cost=sum(1+q*.03 for q in queries),hits=int((guess[80:]==y[80:]).sum()),fit=int(err.min()==0),n=len(pool),time=clock()-t0))
    # Endpoint agreement vs intermediate checks after changing period mid-trajectory.
    alias=[]
    for length in (16,64,128):
        for stride in (1,2,4,8,16):
            hidden=np.arange(1,length+1)%8
            alias.append(dict(length=length,stride=stride,miss=bool((hidden[stride-1::stride]==0).all())))
    job.finish(rows=rows,alias=alias)
def transfer(s):
    job=Run(f'cross-{s}','causal-perception',s)
    rng=np.random.default_rng(s)
    # Actual small generated shape images. Train on filled shapes, test on line drawings.
    from PIL import Image,ImageDraw
    def draw(k,stroke):
        im=Image.new('L',(16,16));d=ImageDraw.Draw(im)
        x,y=rng.integers(0,5,2);size=int(rng.integers(7,12))
        a=[int(x),int(y),int(x+size),int(y+size)]
        if k==0:d.rectangle(a,fill=None if stroke else 255,outline=255)
        if k==1:d.ellipse(a,fill=None if stroke else 255,outline=255)
        if k==2:d.polygon([(x+size//2,y),(x,y+size),(x+size,y+size)],fill=None if stroke else 255,outline=255)
        return np.array(im).reshape(-1)/255
    Y=np.eye(3)[np.arange(900)%3];X=np.stack([draw(i%3,i>=450) for i in range(900)])
    np.savez(job.path/'shapes.npz',X=X,Y=Y)
    A=np.linalg.qr(rng.normal(size=(12,3)))[0]
    Z=Y@A.T+.03*rng.normal(size=(len(Y),12))
    source=fit(Z[:400],Y[:400])
    views=[]
    for n in [15,60,150]:
        t=slice(450,450+n);z=slice(600,900)
        for method in ('scratch','prior','symbol'):
            start=clock();M=X[:450];p=fit(M,Y[:450]) if method=='prior'else fit(M,Z[:450])@source if method=='symbol'else np.zeros((256,3))
            w=p+fit(X[t],Y[t]-X[t]@p,.5)
            views.append(dict(mode=method,n=n,hits=int((np.argmax(X[z]@w,1)==Y[z].argmax(1)).sum()),seconds=clock()-start))
    # Same noise, four confounders, three independent environments.
    y=rng.choice([-1.,1.],4096);e=rng.normal(size=(4096,5))
    def env(k):return np.c_[y+e[:,0]*.8,k*y[:,None]+.45*e[:,1:]]
    causal=[]
    for div in (False,True):
        M=env(1)[:768]
        if div:M[256:512]=env(-.2)[256:512];M[512:]=env(.1)[512:768]
        for penalty in (0,1):
            d=(env(1)-env(-1))[:768]*penalty
            w=fit(np.vstack([M,d]),np.r_[y[:768],np.zeros(768)])
            causal.append(dict(diverse=div,penalty=penalty,hits=int((np.sign(env(-1)[768:]@w)==y[768:]).sum())))
    job.finish(rows=views,causal=causal)
def reading(s):
    job=Run(f'read-{s}','retrieval',s)
    rng=random.Random(s)
    # Use supplied topic equivalents from descriptions, not field names.
    sets=[['boat','ship','vessel','sail'],['rain','shower','storm','cloud'],['برنامج','تطبيق','شفرة','كود'],['market','shop','store','price']]
    lex={w:i for i,words in enumerate(sets)for w in words}
    lang=['The {} has changed.','Update about {} today','فحص {} جديد','def {}(): return 2']
    def parse(blob):
        idx,rev,txt,answer=blob
        return [(lex[w],rev,idx,answer)for w in re.findall(r'\w+',txt)if w in lex]
    def query(rows,key):
        z=[r for r in rows if r[0]==key]
        if not z:return None
        best=max(r[1]for r in z)
        return sorted((i,a)for _,v,i,a in z if v==best)
    rows=[]
    for n in (1,10,100,1000):
        for loc in [0,n//2,n-1]:
            for conflict in (False,True)if n>1 else (False,):
                docs=[(i,1,rng.choice(lang).format(rng.choice(rng.choice(sets))),0)for i in range(n)]
                docs[loc]=(loc,9,'عندي مشكلة في التطبيق'.replace('التطبيق','تطبيق'),7)
                if conflict:docs[(loc+1)%n]=((loc+1)%n,9,'def code(): # شفرة',8)
                key=lex['برنامج'];truth=[(loc,7)]+([((loc+1)%n,8)]if conflict else [])
                for method in ['serial','index','literal','compressed']:
                    tic=clock();index=[]
                    if method=='index':index=[v for doc in docs for v in parse(doc)]
                    if method=='compressed':
                        a=[v for doc in docs for v in parse(doc)];index=[v for v in a if v[1]==max(i[1]for i in a if i[0]==v[0])] if n<100 else []
                        if n>=100:
                            best=collections.defaultdict(int)
                            for v in a:best[v[0]]=max(best[v[0]],v[1])
                            index=[v for v in a if v[1]==best[v[0]]]
                    build=clock()-tic;laps=[]
                    for _ in range(7):
                        t=clock()
                        if method=='literal':r=[(i,a)for i,v,txt,a in docs if 'برنامج' in txt]
                        else:r=query(index if method!='serial'else [z for d in docs for z in parse(d)],key)
                        laps.append(clock()-t)
                    rows.append(dict(n=n,where=loc,conflict=conflict,arm=method,build=build,first=build+laps[0],warm=statistics.median(laps[1:]),retained=len(index),correct=r==sorted(truth)))
    job.finish(rows=rows)
if __name__=='__main__':
    for seed in seeds:
        for fn in (worlds,law,transfer,reading):fn(seed)
