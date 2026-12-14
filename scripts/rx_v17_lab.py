"""Finite, falsifiable controls. Never injected into production answers."""
from rx_v17_common import *
import heapq
def ridge(x,y,r=.08):
    return np.linalg.solve(x.T@x+r*np.eye(x.shape[1]),x.T@y)
def readlab(s):
    job=Run(f'read-{s}','retrieval',s);g=random.Random(s)
    # Aliases learned by co-occurrence in aligned examples. Query-side withheld synonyms are absent.
    pairs=[('harbor','dock','port'),('plane','aircraft','jet'),('طريق','شارع','درب'),('طبيب','دكتور','حكيم')]
    texts=['At sunset the {0} was quiet near the old hill.','My neighbors went to see the {0}.','قبل الغروب رأى صديقي {0} قرب الساحة.','بالليل شفت {0} يم بيتنا.']
    links=[(f'I visited the {a}',f'I visited the {b}') for a,b,c in pairs]
    counts=collections.Counter()
    for a,b in links:
        for w in set(a.split())-set(b.split()):
            for v in set(b.split())-set(a.split()):counts[w,v]+=1
    alias={w:v for w,v in counts}
    rows=[]
    for n in (1,10,100,1000):
        for rep in range(12):
            k=rep%4;pos=g.randrange(n);conflict=n>1 and rep%2==0
            text,seen,new=pairs[k]
            query=seen if rep<8 else new
            docs=[(i,1,texts[g.randrange(4)].format(g.choice(pairs)[0]),'x')for i in range(n)]
            docs[pos]=(pos,8,texts[rep%4].format(text),'rare')
            right=[(pos,'rare')]
            if conflict:
                j=(pos+1)%n;docs[j]=(j,8,texts[(rep+1)%4].format(text),'other');right.append((j,'other'))
            def parse(doc):
                i,v,t,b=doc
                return [(alias.get(w,w),v,i,b)for w in re.findall(r'\w+',t)]
            for mode in ('literal','serial','index','compact'):
                t=clock();index=collections.defaultdict(list)
                if mode in ('index','compact'):
                    for d in docs:
                        for w,v,i,b in parse(d):
                            old=index[w]
                            if mode=='compact' and old:
                                if old[0][0]>v:continue
                                if old[0][0]<v:old.clear()
                            old.append((v,i,b))
                build=clock()-t;times=[]
                for _ in range(6):
                    t=clock()
                    if mode=='serial':res=[(v,i,b)for doc in docs for w,v,i,b in parse(doc)if w==query]
                    elif mode=='literal':res=[(v,i,b)for i,v,txt,b in docs if query in txt.split()]
                    else:res=index.get(query,[])
                    latest=max((x[0]for x in res),default=0)
                    outcome=sorted((i,b)for v,i,b in res if v==latest)
                    times.append(clock()-t)
                rows.append(dict(n=n,rep=rep,mode=mode,novel=rep>=8,conflict=conflict,build=build,first=times[0]+build,warm=statistics.median(times[1:]),retained=sum(map(len,index.values())),answer=bool(outcome),hit=outcome==sorted(right)))
    job.finish(rows=rows,aligned=len(links))
def world(s):
    job=Run(f'world-{s}','planning',s);g=np.random.default_rng(s)
    rows=[]
    for episode in range(48):
        changes=set(g.choice(np.arange(25,230),6,replace=False).tolist())
        maps=[g.permutation(4)for _ in range(7)]
        targets=g.integers(-12,13,(12,2))
        actions=np.array([[1,0],[-1,0],[0,1],[0,-1]])
        for mode in ['static','all','local','oracle']:
            memory=[list()for _ in range(4)];x=np.zeros(2,int);phase=done=bad=0;t=clock()
            for i in range(256):
                phase+=int(i in changes)
                if done==len(targets):break
                if mode=='static':model=actions
                elif mode=='oracle':model=actions[maps[phase]]
                else:model=np.stack([np.mean(h[-2:] if mode=='local'else h,0)if h else actions[k]for k,h in enumerate(memory)])
                if mode in ('all','local')and i%8==0:k=i//8%4
                else:k=int(np.argmin(abs(x+model-targets[done]).sum(1)))
                dx=actions[maps[phase][k]]
                bad+=int(not np.allclose(dx,model[k]));memory[k].append(dx)
                x=x+dx;done+=int(np.all(x==targets[done]))
            rows.append(dict(mode=mode,goals=done,steps=i+1,errors=bad,elapsed=clock()-t))
    searches=[]
    for rep in range(18):
        n=1536;adj=g.integers(0,n,(n,6))
        a,b=map(int,g.choice(n,2,replace=False))
        def bfs(start,end,kind):
            visited=np.zeros(n,bool);visited[start]=True
            layer=[start];calls=depth=0
            while len(layer):
                if end in layer:return depth,calls
                calls+=len(layer);depth+=1
                if kind=='vector':
                    v=adj[layer].ravel();layer=np.unique(v[~visited[v]]);visited[layer]=True
                else:
                    out=[]
                    for z in layer:
                        for v in adj[z]:
                            if not visited[v]:visited[v]=True;out.append(v)
                    layer=out
            return -1,calls
        # Independent single-source Dijkstra with unit costs.
        start=clock();h=[(0,a)];seen=set();dist=-1
        while h:
            d,u=heapq.heappop(h)
            if u==b:dist=d;break
            if u in seen:continue
            seen.add(u)
            for v in adj[u]:
                if int(v)not in seen:heapq.heappush(h,(d+1,int(v)))
        searches.append(dict(mode='heap',hit=True,work=len(seen),seconds=clock()-start))
        for k in ('vector','serial'):
            t=clock();d,calls=bfs(a,b,k)
            searches.append(dict(mode=k,hit=d==dist,work=calls,seconds=clock()-t))
    job.finish(rows=rows,search=searches)
def inquiry(s):
    job=Run(f'inquiry-{s}','counterexample',s);g=np.random.default_rng(s)
    x=np.arange(96)
    H=np.array([x+a*np.maximum(x-t,0)**p for t in range(10,60,4)for a in [1,2,3]for p in (1,2)])
    rows=[];period=[]
    for j in range(120):
        t0=int(g.integers(10,57));delta=np.maximum(x-t0,0)
        y=x+[2*delta,delta**2,delta**3,delta%7,np.minimum(delta,15)][j%5]
        for mode in ('uniform','random','distinct','cost'):
            t=clock();chosen=[];pool=H
            for k in range(5):
                opts=sorted(set(range(0,72,3))-set(chosen))
                if mode=='random':q=int(g.choice(opts))
                elif mode=='uniform':q=k*15
                else:q=max(opts,key=lambda a:len(np.unique(pool[:,a]))/(1+a*.025 if mode=='cost'else 1))
                chosen.append(q)
                e=abs(H[:,chosen]-y[chosen]).sum(1)
                pool=H[e==e.min()]
            pred=pool[0]
            rows.append(dict(mode=mode,kind=j%5,queries=chosen,cost=sum(1+.025*q for q in chosen),feasible=int(e.min()==0),
               hits=int((pred[72:]==y[72:]).sum()),seconds=clock()-t))
        period0=int(g.choice([4,6,8,12]));period1=int(g.choice([3,4,5,8]))
        a=np.arange(1,193);true=np.where(a<=96,a%period0,(a-96)%period1)
        for k in ['endpoint','fixed','offset']:
            ix=[191]if k=='endpoint'else list(range(7,192,8))if k=='fixed'else list(range(int(g.integers(0,8)),192,8))
            period.append(dict(mode=k,miss=bool((true[ix]==0).all()),questions=len(ix)))
    job.finish(rows=rows,period=period)
def representations(s):
    job=Run(f'repr-{s}','causal transfer',s);g=np.random.default_rng(s)
    from PIL import Image,ImageDraw
    def draw(k):
        m=Image.new('L',(16,16),0);d=ImageDraw.Draw(m);x,y=g.integers(1,6,2).tolist()
        a=[x,y,x+8,y+8]
        if k==0:d.rectangle(a,outline=255,width=2)
        elif k==1:d.ellipse(a,outline=255,width=2)
        else:d.polygon([(x+4,y),(x,y+8),(x+8,y+8)],outline=255,width=2)
        return np.array(m).ravel()/255+g.normal(0,.06,256)
    y=g.integers(0,3,720);X=np.stack([draw(k)for k in y]);Y=np.eye(3)[y]
    # Attribute descriptions, no category ID in either input.
    desc=[['four corners','أربع زوايا'],['smooth edge','حافة ناعمة'],['three corners','ثلاث زوايا']]
    from rx_v17_lm import encode,parent
    m=parent(2560)
    def feat(t):return m.E.weight.detach()[encode(t)].mean(0).numpy()
    Z=[np.stack([feat(desc[k][j])for k in y])for j in [0,1]]
    arms=[]
    for n in [12,60,180]:
        for k in ['images','aligned','permuted']:
            t=clock()
            if k=='images':f=X
            else:
                a=Z[0][:n]if k=='aligned'else g.permutation(Z[0][:n])
                f=X@ridge(X[:n],a)
            v=f[360:]@ridge(f[200:260],Y[200:260])
            arms.append(dict(mode=k,n=n,hits=int((v.argmax(1)==y[360:]).sum()),seconds=clock()-t))
    cross=[]
    for n in [0,3,12,60]:
        src=Z[0];dst=Z[1]
        a=dst if not n else dst@ridge(dst[:n],src[:n])
        logits=a[360:]@ridge(src[100:200],Y[100:200])
        cross.append(dict(pairs=n,hits=int((logits.argmax(1)==y[360:]).sum())))
    u=g.choice([-1,1],4096);noise=g.normal(size=(4096,5))
    def env(k):return np.c_[u+.7*noise[:,0],k*u[:,None]+.5*noise[:,1:]]
    causal=[]
    for mode in ['same','diverse','shuffled','paired']:
        t=clock();A=env(1)[:960]
        if mode!='same':
            A[320:640]=env(-.5)[320:640];A[640:]=env(.3)[640:960]
        d=(env(1)-env(-1))[:960]
        if mode=='shuffled':d=env(1)[:960]-g.permutation(env(-1)[:960])
        if mode in ('diverse','same'):d*=0
        w=ridge(np.vstack([A,d]),np.r_[u[:960],np.zeros(960)])
        causal.append(dict(mode=mode,hits=int((np.sign(env(-1.3)[960:]@w)==u[960:]).sum()),seconds=clock()-t))
    job.finish(rows=arms,cross=cross,causal=causal)
if __name__=='__main__':
    for seed in seeds:
        for fn in [readlab,world,inquiry,representations]:fn(seed)
