"""Versioned facts and exact or lossy parallel reductions. Synthetic inputs only."""
from rx_v14_core import *
import zlib
def recall(seed,n):
    rg=np.random.default_rng(seed)
    keys=rg.permutation(n)*7+314
    values=rg.integers(1,30000,n)
    blob=np.stack([keys,values,np.zeros(n,int)],1).astype(np.int32)
    idx=rg.integers(n,size=512)
    records={int(k):(int(v),0) for k,v,_ in blob}
    t=clock()
    for j in range(0,n,10):
        values[j]+=10
        records[int(keys[j])]=(int(values[j]),1);blob[j,1:]=[values[j],1]
    update=clock()-t
    order=blob[:,0].argsort();z=blob[order];compressed=zlib.compress(z.tobytes())
    # Learned linear address from every second key, checked against identity before returning.
    coef=np.linalg.lstsq(np.c_[z[::2,0],np.ones(len(z[::2]))],np.arange(0,n,2),rcond=None)[0]
    out={}
    for mode in ['direct','compressed','fitted']:
        times=[]
        for _ in range(9):
            t=clock();q=keys[idx]
            if mode=='direct':
                result=np.array([records[int(k)][0] for k in q])
            else:
                a=np.frombuffer(zlib.decompress(compressed),np.int32).reshape(-1,3) if mode=='compressed' else z
                address=np.searchsorted(a[:,0],q) if mode=='compressed' else np.rint(q*coef[0]+coef[1]).astype(int).clip(0,n-1)
                result=np.where(a[address,0]==q,a[address,1],-1)
            times.append(clock()-t)
        out[mode]=dict(n=len(q),hits=int(sum(result==values[idx])),seconds=statistics.median(times),bytes=[len(json.dumps(records).encode()),len(compressed),z.nbytes+coef.nbytes][['direct','compressed','fitted'].index(mode)])
    # Insert a gap into half the key space, invalidate a previously fitted address.
    broken=z.copy();broken[n//2:,0]+=100
    direct=np.rint(broken[:,0]*coef[0]+coef[1]).astype(int).clip(0,n-1)
    return dict(n=n,update_both=update,query=out,shift_misses=int(sum(broken[direct,0]!=broken[:,0])),recovered=int(sum(broken[np.searchsorted(broken[:,0],broken[:,0]),1]==broken[:,1])))
def inputs(n,g,trial):
    # Audit a common arithmetic claim. Only a current source with valid independent evidence may settle it.
    a,b,c=g.integers(10,1000,size=3).tolist()
    ans=a*b+c;prefix=f'({a}*{b})+{c}'
    values=g.integers(ans+1,ans+6,n);valid=np.zeros(n,int);current=g.integers(0,2,size=n)
    j=[0,n//2,n-1][trial%3]
    if trial%5!=4:values[j]=ans;valid[j]=1;current[j]=1
    rows=[f'claim {values[i]} v{current[i]} auth{valid[i]} note{i}' for i in range(n)]
    return prefix,rows,ans if trial%5!=4 else None
def score_docs(prefix,rows,mode):
    t=clock();pattern=r'claim (\d+) v([01]) auth([01]) note(\d+)'
    if mode=='select':
        # Sparse payloads only. Account for scanning the index text to locate them.
        rows=[row for row in rows if 'v1' in row][:8]
    if mode=='concat':items=re.findall(pattern,'\n'.join(rows))
    else:items=[re.fullmatch(pattern,row).groups() for row in rows]
    parse=clock()-t;t2=clock()
    def read(arr):
        if not len(arr):return None
        if mode=='serial':
            ok=[int(a) for a,b,c,_ in arr if int(a)==int(safe_calc(prefix)) and b==c=='1']
        else:
            x=np.array(arr,dtype=np.int64);truth=int(safe_calc(prefix))
            ok=x[(x[:,0]==truth)&(x[:,1]==1)&(x[:,2]==1),0]
        return int(ok[0]) if len(ok) else None
    if mode=='hierarchy':
        # Local majority truncation is intentionally lossy.
        keep=[]
        for j in range(0,len(items),32):
            a=items[j:j+32]
            k=collections.Counter(x[0] for x in a).most_common(1)[0][0];keep.extend(z for z in a if z[0]==k)
        result=read(keep)
    elif mode=='reduction':
        # Associative set union of valid claims. Evaluate invariant once before merging.
        target=str(safe_calc(prefix));votes=set()
        for j in range(0,len(items),32):votes|={x[0] for x in items[j:j+32] if x[:3]==(target,'1','1')}
        result=int(next(iter(votes))) if len(votes)==1 else None
    else:result=read(items)
    return result,dict(parse=parse,verify=clock()-t2,seconds=clock()-t,visited=len(items))
def perception(seed):
    g=np.random.default_rng(seed);rows=[]
    for n in [1,10,100,1000]:
        for j in range(15):
            p,a,y=inputs(n,g,j)
            for mode in ['serial','concat','batch','select','hierarchy','reduction']:
                pred,info=score_docs(p,a,mode)
                rows.append(dict(n=n,method=mode,trial=j,expected=y is not None,correct=pred==y,**info))
    return rows
def truth(seed):
    # No authority by vote. Independent arithmetic proof + version consistency. Missing or disputed means abstain.
    g=np.random.default_rng(seed);rows=[]
    for i in range(240):
        a,b=g.integers(10,90,2).tolist()
        true=a*b;claims=[true+1,true+1,true,true-1]
        if i%3==0:claims[2]=true-3
        if i%3==1:claims[0]=true
        g.shuffle(claims)
        gold=true if true in claims else None
        for method in ['first','vote','proof']:
            start=clock()
            if method=='proof':
                valid=set(v for v in claims if v==sum([a]*b))
                pred=next(iter(valid)) if len(valid)==1 else None
            elif method=='vote':pred=collections.Counter(claims).most_common(1)[0][0]
            else:pred=claims[0]
            rows.append(dict(method=method,correct=gold==pred,abstain=pred is None,missing=gold is None,seconds=clock()-start))
    return rows
if __name__=='__main__':
    for seed in (2511,2531,2539):
        exp=Run(f'memory-{seed}','CORE',seed,sizes=[100,1000,10000])
        cases=perception(seed);save(exp.path/'cases.json',cases)
        proof=truth(seed);save(exp.path/'truth.json',proof)
        out=exp.finish(memory=[recall(seed,n) for n in [100,1000,10000]],cases=len(cases),proof=len(proof))
        print(seed,out['seconds'])
