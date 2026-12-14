"""Mechanism probes for ODL. Explicit counterexamples, out-of-library targets and cost."""
from rx_v15_common import *
from concurrent.futures import ThreadPoolExecutor
import heapq,tracemalloc
def laws(seed):
    job=Run(f'laws-{seed}','discovery',seed)
    rng=np.random.default_rng(seed)
    x=rng.integers(-5,6,(48,2));test=rng.integers(6,51,(384,2))
    def feats(x):
        a,b=x.T
        return np.column_stack([a**i*b**j for i in range(4) for j in range(4-i)])
    def targets(x):
        a,b=x.T
        return [a+b,a-b,a*b,a*a-2*b,(a-b)**2,np.maximum(a,b),a+b+(a>8)*b,np.where(a%2==0,b,-b)]
    rows=[]
    for k,(y,Y) in enumerate(zip(targets(x),targets(test))):
        D=feats(x);T=feats(test)
        # Low-rank lookup factors on a fixed observed grid, unknown values regress to centroid.
        M=np.zeros((11,11));M[tuple((x+5).T)]=y
        u,s,v=np.linalg.svd(M);approx=(u[:,:3]*s[:3])@v[:3]
        f=lambda a:np.rint(a).astype(int)
        z=rng.standard_normal((2,128));bias=rng.standard_normal(128)
        F=lambda a:np.maximum(0,a@z+bias)
        preds={'table':np.zeros_like(Y),'factor':np.full_like(Y,round(approx.mean())),
           'decimal-linear':test@np.linalg.lstsq(x,y,rcond=None)[0],
           'raw-random-feature':F(test)@np.linalg.lstsq(F(x),y,rcond=None)[0],
           'polynomial':T@np.linalg.lstsq(D,y,rcond=None)[0]}
        # Design selection by least support + residual, not by target identity.
        for n in range(1,5):
            found=False
            for I in itertools.combinations(range(D.shape[1]),n):
                w=np.linalg.lstsq(D[:,I],y,rcond=None)[0]
                if np.max(np.abs(D[:,I]@w-y))<1e-6:found=True;break
            if found:break
        preds['sparse-or-abstain']=T[:,I]@w if found else np.full(len(test),-10**8)
        rows.append(dict(k=k,support=list(I) if found else None,correct={a:int((f(b)==Y).sum()) for a,b in preds.items()}))
    # Information gain under a deliberately incomplete change-point space.
    domain=np.arange(1,81)
    def worlds(c):return domain+np.maximum(domain-c,0)*2
    candidates=np.stack([worlds(c) for c in range(10,80,4)])
    queries=[]
    for mode in ['random','disagree','edge']:
        for shift in range(10,80):
            y=worlds(shift);a=candidates.copy();used=[];est=domain
            for _ in range(4):
                choices=np.setdiff1d(np.arange(10,64),used)
                if mode=='edge':j=choices[-1]
                elif mode=='random':j=rng.choice(choices)
                else:j=choices[np.argmax(np.std(a[:,choices],0))]
                used.append(int(j));a=a[a[:,j]==y[j]]
                if not len(a):
                    if y[j]!=domain[j]:est=worlds(int((3*domain[j]-y[j])//2))
                    break
                est=a[0]
                if len(a)==1:break
            queries.append([mode,shift,len(used),int((est[64:]==y[64:]).sum())])
    alias=[(i,int(sum((np.arange(8)+i*d)%8==np.arange(8))==8)) for i in [1,2,3,4,8,16,128] for d in [1]]
    job.finish(laws=rows,queries=queries,alias=alias)
def graph(seed):
    job=Run(f'graph-{seed}','reuse',seed)
    rng=np.random.default_rng(seed)
    W=rng.normal(0,.08,(128,128));start=rng.normal(size=128);rows=[]
    def solve(method,seq):
        store={};out=[];look=0;ops=0;payload=0
        for q in seq:
            x=start
            for i,z in enumerate(q):
                t=clock()
                key=None if method=='none' else (q[:i+1] if method=='prefix' else (x.tobytes(),z))
                hit=store.get(key);look+=clock()-t
                if hit is None:
                    x=np.tanh(W@x+z*.01);ops+=1
                    if key is not None:
                        store[key]=x;payload+=x.nbytes+sys.getsizeof(key)+(len(key[0]) if method=='discover' else 0)
                else:x=hit
            out.append(x)
        return np.stack(out),ops,look,payload
    for n in (1,2,4,8,10,16,128):
        for shared in (0,12):
            seq=[tuple([1]*shared+rng.integers(1,900,16-shared).tolist()) for _ in range(n)]
            for method in ('none','prefix','discover'):
                laps=[]
                for _ in range(7):
                    t=clock();v,ops,look,size=solve(method,seq);laps.append(clock()-t)
                if method=='none':base=v
                assert np.array_equal(base,v)
                rows.append(dict(width=n,shared=shared,arm=method,median=statistics.median(laps),lookup=look,ops=ops,bytes=size))
    job.finish(rows=rows)
def docs(seed):
    job=Run(f'docs-{seed}','reading',seed)
    rng=random.Random(seed);rows=[]
    def merge(z):
        if not z:return None
        best=max(a[0] for a in z);valid=[a for a in z if a[0]==best]
        return best,frozenset().union(*(a[1] for a in valid)),tuple(i for a in valid for i in a[2])
    def parse(x):
        i,s=x;g=re.search(r'(?:ticket|تذكرة|TICKET_ID)\s*[:=]\s*(\w+).*?rev=(\d+)',s)
        return (int(g[2]),frozenset([g[1]]),(i,)) if g else None
    with ThreadPoolExecutor(max_workers=4) as pool:
        def scan(z):return [a for a in map(parse,z) if a]
        for n in [1,10,100,1000]:
            for loc in [0,n//2,n-1]:
                for clash in ([False,True] if n>1 else [False]):
                    texts=[rng.choice(['Archive. Previous ticket: A1 rev=2','TICKET_ID = A1 # rev=2','محضر تذكرة: A1 rev=2','No applicable reference in this chapter.']) for _ in range(n)]
                    texts[loc]='تحديث تذكرة: Q9 rev=7'
                    if clash:texts[(loc+1)%n]='TICKET_ID = K7 # rev=7'
                    entries=list(enumerate(texts));chunks=[entries[j:j+32] for j in range(0,n,32)]
                    t=clock();index=scan(entries);index_s=clock()-t
                    expected=merge(index)
                    assert expected[1]==({'Q9','K7'} if clash else {'Q9'})
                    for mode in ('serial','batch','threads','tree','index','majority','first'):
                        tm=[]
                        for _ in range(9):
                            t=clock()
                            if mode=='serial':res=merge(scan(entries))
                            if mode=='batch':res=merge([v for c in chunks for v in scan(c)])
                            if mode=='threads':res=merge([v for group in pool.map(scan,chunks) for v in group])
                            if mode=='tree':res=merge([z for z in map(lambda q:merge(scan(q)),chunks) if z])
                            if mode=='index':res=merge(index)
                            if mode=='majority':
                                a=scan(entries);v=collections.Counter(x[1] for x in a).most_common(1)[0][0]
                                res=merge([z for z in a if z[1]==v])
                            if mode=='first':res=merge(scan(entries[:3]))
                            tm.append(clock()-t)
                        rows.append(dict(n=n,pos=loc,conflict=clash,arm=mode,correct=res==expected,median=statistics.median(tm),build=index_s if mode=='index' else 0,
                           bytes=len(str(texts).encode()),retained=len(str(res).encode()),index_bytes=len(str(index).encode()) if mode=='index' else 0))
    job.finish(rows=rows)
def paths(seed):
    job=Run(f'paths-{seed}','search',seed)
    rng=np.random.default_rng(seed);rows=[]
    def solve(w,arm,pos=(0,0),end=(15,15)):
        q=[(0,0,pos)];closed=set();parent={pos:None};dist={pos:0}
        while q:
            _,c,node=heapq.heappop(q)
            if node in closed:continue
            closed.add(node)
            if node==end:
                p=[]
                while node is not None:p.append(node);node=parent[node]
                return p[::-1],len(closed)
            a,b=node
            for r,s in [(a-1,b),(a+1,b),(a,b-1),(a,b+1)]:
                if not 0<=r<16 or not 0<=s<16 or not w[r,s]:continue
                cost=c+(1 if arm=='bfs' else int(w[r,s]))
                if cost>=dist.get((r,s),10**9):continue
                h=abs(r-end[0])+abs(s-end[1]) if arm=='astar' else 0
                parent[r,s]=node;dist[r,s]=cost;heapq.heappush(q,(cost+h,cost,(r,s)))
        return [],len(closed)
    for i in range(80):
        w=rng.integers(1,9,(16,16));w[rng.random(w.shape)<.21]=0
        if i%5==0:w[7,:]=0
        w[0,0]=w[-1,-1]=w[8,8]=1
        for arm in ['dijkstra','astar','bfs','parallel']:
            t=clock()
            if arm=='parallel':
                with ThreadPoolExecutor(2) as ex:
                    jobs=[ex.submit(solve,w,key) for key in ['astar','dijkstra']]
                    a,b=[z.result() for z in jobs];path,visited=a[0],a[1]+b[1]
            else:path,visited=solve(w,arm)
            cost=sum(int(w[k]) for k in path[1:]) if path else -1
            if arm=='dijkstra':best=cost
            rows.append(dict(i=i,arm=arm,seconds=clock()-t,expanded=visited,cost=cost,exact=cost==best))
        # Unknown terrain. Only failed next steps reveal blocked cells.
        for arm in ('freeze','repair','two-goal'):
            pos=(0,0);belief=np.ones_like(w);blocks=steps=0
            goals=[(8,8),(15,15)] if arm=='two-goal' else [(15,15)]
            while goals and steps<192:
                path,_=solve(belief,'astar',pos,goals[0])
                if len(path)<2:break
                steps+=1
                if not w[path[1]]:
                    blocks+=1
                    if arm=='freeze':break
                    belief[path[1]]=0
                else:pos=path[1]
                if pos==goals[0]:goals.pop(0)
            rows.append(dict(i=i,arm=arm,solved=not goals,steps=steps,blocks=blocks,possible=best!=-1))
    job.finish(rows=rows)
if __name__=='__main__':
    for s in seeds:
        for fn in (laws,graph,docs,paths):fn(s)
