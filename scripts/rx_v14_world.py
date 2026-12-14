"""Learned and exact dynamics on finite grids and sparse feedback at long horizons."""
from rx_v14_common import *
import heapq
def maze(seed,w,p=.22):
    rg=np.random.default_rng(seed);a=rg.uniform(size=(w,w))>p
    a[:,0]=True;a[-1,:]=True
    return a
def edges(grid):
    w=len(grid);g={}
    for i,j in zip(*np.nonzero(grid)):
        g[int(i*w+j)]=[int(a*w+b) for a,b in [(i,j+1),(i+1,j),(i,j-1),(i-1,j)] if 0<=a<w and 0<=b<w and grid[a,b]]
    return g
def bfs(g,s):
    q=collections.deque([s]);dist={s:0}
    while q:
        a=q.popleft()
        for b in g[a]:
            if b not in dist:q.append(b);dist[b]=dist[a]+1
    return dist
def feature(a,w):
    i,j=divmod(a,w);x,y=w-1-i,w-1-j
    return [x,y,min(x,y),abs(x-y),1.]
def search(g,w,mode,coef=None):
    final=w*w-1;s=final if mode=='back' else 0;t=final-s
    q=[(0,0,s)];best={s:0};steps=0;start=clock()
    while q:
        _,d,a=heapq.heappop(q)
        if d>best[a]:continue
        steps+=1
        if a==t:return dict(path=int(d),expanded=steps,seconds=clock()-start)
        for b in g[a]:
            cost=d+1
            if best.get(b,1e9)<=cost:continue
            best[b]=cost
            if mode in ['bfs','back']:value=cost
            elif mode=='dfs':value=-cost
            elif mode=='learned':value=cost+sum(x*y for x,y in zip(feature(b,w),coef))
            else:value=cost+2*(w-1)-sum(divmod(b,w))
            heapq.heappush(q,(value,cost,b))
        if mode=='beam' and len(q)>4:q=heapq.nsmallest(4,q)
    return dict(path=-1,expanded=steps,seconds=clock()-start)
def fronts(arr):
    # A vectorized frontier, independent grids in one tensor and one visited mask per request.
    a=np.stack(arr);v=np.zeros_like(a);v[:,0,0]=True;open_=v.copy()
    depth=np.full(len(a),-1);expanded=np.zeros(len(a),int)
    for i in range(1,a.shape[1]**2+1):
        expanded+=open_.sum((1,2))
        z=np.zeros_like(v);z[:,1:]|=open_[:,:-1];z[:,:-1]|=open_[:,1:];z[:,:,1:]|=open_[:,:,:-1];z[:,:,:-1]|=open_[:,:,1:]
        open_=z&~v&a;v|=open_
        depth[(depth<0)&v[:,-1,-1]]=i;open_[depth>=0]=False
        if not np.any(open_):break
    return depth,expanded
def gridlab(seed):
    feat=[];target=[]
    for j in range(24):
        g=edges(maze(seed+j,14))
        for x,y in bfs(g,195).items():feat.append(feature(x,14));target.append(y)
    coef=np.linalg.lstsq(feat,target,rcond=None)[0].tolist()
    arr=[maze(seed+90+j,24,.29) for j in range(48)];res=[]
    for a in arr:
        g=edges(a);results={k:search(g,24,k,coef) for k in ['bfs','dfs','back','astar','beam','learned']}
        assert results['bfs']['path']==results['astar']['path']==results['back']['path']
        res.append(results)
    timings={}
    for b in [1,2,4,8,10,16]:
        spans=[]
        for _ in range(4):
            start=clock();d=[];exp=[]
            for j in range(0,len(arr),b):
                v,e=fronts(arr[j:j+b]);d+=v.tolist();exp+=e.tolist()
            spans.append(clock()-start)
        assert d==[r['bfs']['path'] for r in res]
        timings[b]=dict(seconds=statistics.median(spans[1:]),n=len(d),hits=len(d),expanded=sum(exp),mask_bytes=b*24*24*4)
    return dict(coef=coef,cases=res,batches=timings)
def world(seed):
    rg=np.random.default_rng(seed);n=160;tab=rg.integers(n,size=(n,4));tab[:,0]=(np.arange(n)+1)%n
    rows=[]
    for seen in [.6,.9,1.]:
        selected=rg.random((n,4))<seen;learned=np.where(selected,tab,np.arange(n)[:,None])
        for mode,rules in [('sim',tab),('observed',learned)]:
            t=clock();g={i:list(map(int,r)) for i,r in enumerate(rules)}
            count=0;expanded=0
            for k in range(80):
                a,b=(int(k),int((k*7+11)%n))
                parent={a:None};q=collections.deque([a])
                while q and b not in parent:
                    v=q.popleft();expanded+=1
                    for j,u in enumerate(g[v]):
                        if u not in parent:q.append(u);parent[u]=(v,j)
                if b not in parent:continue
                route=[];v=b
                while v!=a:v,j=parent[v];route.append(j)
                for j in reversed(route):a=int(tab[a,j])
                count+=int(a==b)
            dt=clock()-t
            errs=[];x=np.arange(n);pred=x.copy();actions=np.random.default_rng(seed+1).integers(4,size=(200,n))
            for i,col in enumerate(actions,1):
                x=tab[x,col];pred=rules[pred,col]
                if i in [1,8,32,100,200]:errs.append(int(sum(pred==x)))
            rows.append(dict(observed=seen,mode=mode,success=count,n=80,expanded=expanded,seconds=dt,hits_of_160=errs))
    # Noisy actions. Bound reset via a known-model oracle, separately from learned dynamics.
    horizon={}
    for length in (32,100,256):
        act=rg.integers(4,size=(length,256));fault=rg.random(act.shape)<.03
        vals=[]
        for period in [0,16,1]:
            tic=clock();state=np.arange(256)%n;goal=state.copy();checks=0
            for j,c in enumerate(act,1):
                goal=tab[goal,c];state=np.where(fault[j-1],state,tab[state,c])
                if period and j%period==0:
                    # Diagnostic checkpoint reset assumes an exact local simulator.
                    checks+=int(sum(state!=goal));state=goal.copy()
            vals.append(dict(period=period,hits=int(sum(state==goal)),n=len(goal),resets=checks,seconds=clock()-tic))
        horizon[length]=vals
    return dict(learned=rows,checkpoints=horizon)
def elastic(seed):
    rg=np.random.default_rng(seed)
    # Train a scalar termination readout from noisy local observations, never supply true path length to it.
    x=rg.normal(0,.65,(4096,2));y=rg.integers(2,size=4096);x+=(y[:,None]*2-1)
    w=np.linalg.lstsq(x,y-.5,rcond=None)[0];vals=[]
    for scale in [.35,.8,1.5]:
        count=512;depth=rg.integers(3,62,count);v=rg.integers(8,size=(count,64))
        pos=np.minimum(np.arange(64)[None],depth[:,None]);rr=np.arange(count)
        z=rg.normal(0,scale,(count,64,2))+2*(pos==depth[:,None])[:,:,None]-1
        for mode in ['fixed','learned','residual','certified']:
            t=clock();ans=np.zeros(count,int);active=rr;work=0
            for step in range(64):
                work+=len(active);a=pos[active,step];ans[active]=v[active,a]
                if mode=='fixed':continue
                done=pos[active,min(step+1,63)]==a
                if mode=='learned':done=z[active,step]@w>.25
                if mode=='certified':done&=z[active,step]@w>0
                active=active[~done]
                if not len(active):break
            vals.append(dict(mode=mode,noise=scale,hits=int(sum(ans==v[rr,depth])),n=count,steps=work,seconds=clock()-t))
    return dict(coef=w.tolist(),scores=vals)
if __name__=='__main__':
    for s in (2441,2447,2459):
        r=Run('world-'+str(s),'CORE',s,maze=24,cap=64)
        out=r.finish(grid=gridlab(s*100),elastic=elastic(s),model=world(s))
        print(s,out['grid']['batches'][10],round(out['seconds'],2))
