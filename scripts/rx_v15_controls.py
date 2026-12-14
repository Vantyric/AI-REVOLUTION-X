"""Finite evidence checkers, sparse skill transfer and separate pilot."""
from rx_v15_common import *
from rx_v15_bank import row
from rx_v15_core import route
from rx_v12_data import expr
def review(seed):
    job=Run(f'review-{seed}','verification',seed)
    rng=random.Random(seed)
    def verify(spec,claim):
        kind,data=spec
        if kind=='logic':
            a,b=data;known={a}
            for _ in range(len(b)):
                known.update(y for x,y in b if x in known)
            return claim in known
        if kind=='text':
            return data and len(set(data))==1 and claim==data[0]
        if kind=='code':
            return all(expr(claim,x)==y for x,y in data)
    rows=[]
    for k in range(90):
        a,b=rng.randint(3,30),rng.randint(31,100)
        cases=[(('logic',('p',[('p','q'),('q','r'),('x','z')])),['z','r','x'],'r'),
               (('text',[a,b] if k%3==0 else [a,a]),[b,b+1,a],None if k%3==0 else a),
               (('code',[(x,a*x+b) for x in (0,1,4)]),[f'x*{a}+{b}',f'x*{a+1}+{b}',f'x*{a}+{b}+x*(x-1)*(x-4)'],f'x*{a}+{b}')]
        for spec,proposals,target in cases:
            rng.shuffle(proposals)
            # Three proposal/check slots; identical repeated proposal is the correlated control.
            for arm in ['vote','repeat','verify','challenge']:
                t=clock();a0=proposals[0]
                if arm=='vote':z=collections.Counter(proposals).most_common(1)[0][0]
                else:
                    options=[a0]*3 if arm=='repeat' else proposals
                    valid=[x for x in options if verify(spec,x)]
                    if arm=='challenge' and spec[0]=='code':
                        u,v=spec[1][0][1],spec[1][1][1]
                        valid=[x for x in valid if expr(x,7)==u+7*(v-u)]
                    z=valid[0] if valid else None
                rows.append(dict(domain=spec[0],arm=arm,hit=z==target,abstain=z is None,seconds=clock()-t))
    job.finish(rows=rows)
def pilot():
    # Independent families for planning only. Responses never enter training.
    a=[]
    for j in range(8):
        a0=1301+73*j;d=j+3
        for k,(s,y) in enumerate([(f'احسب {a0} % ({d} * {d})',a0%(d*d)),(f'what is {a0} + {d} * {a0}',a0+d*a0),
          (f'Give the ASCII decimal code for {chr(65+j)}.',65+j),(f'Number of bits to encode {2**d} equiprobable outcomes with fixed-length words?',d),
          (f'Sum of first {d} positive odd numbers?',d*d),(f'How many diagonals in a convex {d}-gon?',d*(d-3)//2),
          (f'كم ثانية في {d} ساعات؟',3600*d),(f'شكد شهر في {d} سنوات؟',12*d)]):
            a.append(row(f'p{k}-{j}','pilot',s,y,f'p{k}'))
    save(P/'pilot.json',a)
def transfer(seed):
    job=Run(f'transfer-{seed}','far-transfer',seed)
    rng=np.random.default_rng(seed);data=rng.normal(size=(4096,8));w=rng.normal(size=8)
    # Source and target have a shared latent separator, measured through different fixed sensor maps.
    Q=np.linalg.qr(rng.normal(size=(8,8)))[0];X=data@Q;y=np.sign(data@w)
    source=np.linalg.lstsq(data[:256],y[:256],rcond=None)[0]
    out=[]
    for n in (8,16,32,64):
        A=X[256:256+n];B=y[256:256+n]
        for a,h in [('zero',np.zeros(8)),('unaligned',source),('known',Q.T@source),('paired',np.linalg.lstsq(X[:12],data[:12],rcond=None)[0]@source)]:
            t=clock();v=np.linalg.solve(A.T@A+10*np.eye(8),A.T@B+10*h)
            out.append(dict(arm=a,n=n,hits=int((np.sign(X[512:]@v)==y[512:]).sum()),time=clock()-t))
    job.finish(rows=out)
def timing(seed):
    from concurrent.futures import ThreadPoolExecutor
    from rx_v15_core import typed
    job=Run(f'timing-{seed}','workers',seed)
    a=['8 * 7','max 21 31','100 - 12','gcd 30 24','median 1 5 3','sort 4 5 1','sum-even 12 9 10','unique 1 1 3','lcm 9 7','range 6 9 12']
    rows=[]
    for n in (1,2,4,8,10,16):
        q=(a*2)[:n]
        for k in (0,2,4):
            with ThreadPoolExecutor(max(1,k)) as pool:
                for rep in range(15):
                    t=clock()
                    def work(v):
                        start=clock();ans=typed(v);return (start-t,clock()-t,ans)
                    z=list(pool.map(work,q)) if k else [work(v) for v in q]
                    rows.append(dict(n=n,k=k,rep=rep,s=clock()-t,wait=[v[0] for v in z],done=[v[1] for v in z],answers=[v[2] for v in z]))
        assert len({tuple(r['answers']) for r in rows if r['n']==n})==1
    job.finish(rows=rows)
if __name__=='__main__':
    pilot()
    for s in seeds:
        for fn in (review,transfer,timing):fn(s)
