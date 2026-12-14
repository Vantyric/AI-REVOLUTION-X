"""Bounded synthetic discovery probes. No generator scores credited for these tests."""
from rx_v18_math import *
def evidence(s):
    g=random.Random(s);rows=[]
    for n in [1,10,100,1000]:
        for mode in ['scan','index','lossy']:
            g=random.Random(s+n);hits=0;t=clock()
            for test in range(120):
                q='k0'
                doc=[(f'k{i+1}',g.randrange(10),g.randrange(50)) for i in range(n)]
                if test%4!=3:doc[0]=(q,9,15)
                if n>=10 and test%4==1:doc[-1]=(q,9,42)
                if n>=10 and test%4==2:doc[-1]=(q,10,35)
                g.shuffle(doc)
                if mode=='scan':items=[(k,v,i)for i,(a,k,v)in enumerate(doc) if a==q]
                else:
                    d=collections.defaultdict(list)
                    for i,(a,k,v) in enumerate(doc):d[a].append((k,v,i))
                    items=d[q]if mode=='index'else d[q][-1:]
                latest=max((k for k,v,i in items),default=-1)
                proof=[(v,i)for k,v,i in items if k==latest]
                value=sorted(set(v for v,i in proof))
                gold=[] if test%4==3 else [15,42] if test%4==1 and n>=10 else [35] if test%4==2 and n>=10 else [15]
                hits+=value==gold
            rows.append([n,mode,hits,clock()-t])
    return rows
def law(s):
    rng=np.random.default_rng(s);rows=[]
    for degree in [2,3,4]:
        ref=rng.normal(size=(160,degree+1));pool=np.linspace(-1,1,41)
        for k in ['random','active']:
            hits=0;err=[];t=clock()
            for w in ref:
                x=rng.choice(pool,4,False)if k=='random'else np.array([-1.,1.,0.,-.6])
                mat=np.vander(x,4)
                fit=np.linalg.lstsq(mat,np.polyval(w,x),rcond=None)[0]
                grid=np.linspace(1.05,2,11);delta=abs(np.polyval(fit,grid)-np.polyval(w,grid))
                hits+=int(max(delta)<1.e-6);err.append(float(delta.mean()))
            rows.append([degree,k,hits,mean(err),clock()-t])
    return rows
def world(s):
    g=random.Random(s);rows=[]
    for size in (11,29):
        # Fit action displacements by intervention in a ring. Detect unannounced policy changes from residuals.
        loops=[]
        for case in range(180):
            first=g.sample(range(1,size),2);second=g.sample(range(1,size),2)
            steps=[g.randrange(2)for _ in range(64)];change=g.randrange(12,49)
            initial=g.randrange(size)
            x=initial;observed=[]
            for a in steps:
                x=(x+(first if len(observed)<change else second)[a])%size;observed.append(x)
            loops.append((initial,first,observed,steps))
        for k in ('stale','feedback','undo','open'):
            end=ok=cf=0;t=clock()
            for initial,first,obs,acts in loops:
                state=initial;d=first[:];hist=[]
                for z,(truth,a)in enumerate(zip(obs,acts)):
                    guess=(state+d[a])%size
                    ok+=guess==truth
                    if k in ('feedback','undo') and guess!=truth:
                        hist.append((a,d[a]));d[a]=(truth-state)%size
                    state=guess if k=='open'else truth
                end+=guess==truth
                if k=='undo':
                    for a,v in reversed(hist):d[a]=v
                cf+=d==first
            rows.append([size,k,ok,end,cf,clock()-t])
    return rows
def routes(s):
    rng=random.Random(s);rows=[]
    def neighbors(u,g):
        for v in (u-10,u+10,u-1,u+1):
            if 0<=v<100 and abs(u//10-v//10)+abs(u%10-v%10)==1 and v not in g:yield v
    def find(x,y,g,kind):
        import heapq
        def f(i):return np.array([1,abs(i//10-y//10),abs(i%10-y%10),4-len(list(neighbors(i,g)))])
        cost={x:0};back={y:0};q=[(0,0,x)];r=[(0,0,y)];vis=0
        while q and r:
            if kind=='dual'and len(q)>len(r):q,r=r,q;cost,back=back,cost
            _,d,u=heapq.heappop(q)
            if d!=cost[u]:continue
            vis+=1
            if u in back:return d+back[u],vis
            for v in neighbors(u,g):
                if d+1>=cost.get(v,10000):continue
                cost[v]=d+1;h=float(f(v)@w)if kind=='learned'else 0
                heapq.heappush(q,(d+1+h,d+1,v))
        return -1,vis
    tasks=[]
    for i in range(380):
        a,b=rng.sample(range(100),2);g=set(rng.sample(range(100),18 if i<200 else 26))-{a,b}
        tasks.append((a,b,g))
    ds=[find(*task,'forward')[0]for task in tasks]
    mat=np.array([[1,abs(a//10-b//10),abs(a%10-b%10),4-len(list(neighbors(a,g)))]for a,b,g in tasks])
    w=np.linalg.lstsq(mat[:200],ds[:200],rcond=None)[0]
    for k in ['forward','dual','learned']:
        t=clock();a=[find(*v,k)for v in tasks[200:]]
        rows.append([k,sum(j==d for (j,_),d in zip(a,ds[200:])),sum(n for _,n in a),clock()-t])
    return dict(fit=w.tolist(),rows=rows)
def vision(s,m):
    # Original procedurally rendered seven-segment symbols paired with PRIME digit codes.
    g=random.Random(s)
    segments=['abcdef','bc','abged','abgcd','fgbc','afgcd','afgcde','abc','abcdefg','abcdfg']
    target=m.E.weight.detach()[[encode(str(i))[0]for i in range(10)]].numpy()
    def samples(n,shift):
        data=[];y=[]
        for _ in range(n):
            k=g.randrange(10);img=np.zeros((16,16))
            u=g.randint(3,5)if not shift else g.choice([1,7]);v=g.randrange(1,4)
            for c in segments[k]:
                i='abcdefg'.index(c)
                if c in 'agd':img[v+'agd'.index(c)*5,u:u+7]=1
                else:
                    h=v+5*int(c in 'ce');img[h:h+6,u+6*int(c in 'bc')]=1
            for i in range(4):img[g.randrange(16),g.randrange(16)]=1
            data.append(img.ravel());y.append(k)
        return np.stack(data),np.array(y)
    x,y=samples(1000,False);a,b=samples(500,True);u,v=samples(500,False)
    out=[]
    for k,t in [('shared',target[y]),('random',target[np.roll(y,1)]),('direct',np.eye(10)[y])]:
        w=np.linalg.solve(x.T@x+np.eye(256),x.T@t)
        def hit(z,label):
            r=z@w
            if k!='direct':r=r@target.T
            return int((r.argmax(1)==label).sum())
        out.append([k,hit(u,v),hit(a,b),w.size])
    return out
def context(m,s):
    rows=[];pos=m.pos.detach()
    with torch.inference_mode():
        for length in (256,512,1024,2048):
            m.pos=nn.Parameter(F.interpolate(pos.T[None],size=length,mode='linear',align_corners=True)[0].T)
            for placement in (0,.5,1):
                start=clock();samples=[];labels=[]
                for i in range(12):
                    v=(i+s)%10;labels.append(v)
                    fact=encode(f' The code for Ana is {v}. ')
                    end=encode(' What is her code? Only the digit.\nA:')
                    filler=(encode(f' The code for Rob is {(v+3)%10}. ')*500)[:length-1-len(fact)-len(end)]
                    off=int(len(filler)*placement)
                    samples.append([m.bos]+filler[:off]+fact+filler[off:]+end)
                y=torch.cat([m(x)[:,-1].argmax(-1)for x in torch.tensor(samples).split(2)]).tolist()
                recall=sum(m.text([p])==str(v)for p,v in zip(y,labels))
                rows.append([length,placement,recall,len(set(y)),clock()-start])
        m.pos=nn.Parameter(pos)
    return rows
def run(s):
    j=Run(f'lab-{s}','independent micro-worlds',s);m=frozen('prime')
    j.finish(laws=law(s),evidence=evidence(s),world=world(s),routes=routes(s),vision=vision(s,m),context=context(m,s)if s==1801 else [])
if __name__=='__main__':
    for s in seeds:run(s)
