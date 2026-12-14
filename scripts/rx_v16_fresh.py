"""Repair the possible index-80 collision and probe joint length, value and role shifts."""
from rx_v16_binding import *
def law(s):
    job=Run(f'strict-{s}','inquiry',s)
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
                allowed=np.array(sorted(set(range(10,80,2))-set(queries)))
                if arm=='uniform':q=10+16*k
                elif arm=='random':q=int(rng.choice(allowed))
                else:
                    score=[len(np.unique(pool[:,i]))/(1+i*.03 if arm=='cost'else 1)for i in allowed]
                    q=int(allowed[np.argmax(score)])
                queries.append(q);err=abs(H[:,queries]-y[queries]).sum(1)
                pool=H[err==err.min()]
            guess=pool[0];rows.append(dict(mode=arm,kind=j%4,cost=sum(1+q*.03 for q in queries),hits=int((guess[80:]==y[80:]).sum()),fit=int(err.min()==0),n=len(pool),indices=queries,time=clock()-t0))
    # Endpoint agreement vs intermediate checks on a fixed period of eight.
    alias=[]
    for length in (16,64,128):
        for stride in (1,2,4,8,16):
            hidden=np.arange(1,length+1)%8
            alias.append(dict(length=length,stride=stride,miss=bool((hidden[stride-1::stride]==0).all())))
    job.finish(rows=rows,alias=alias)

def shift(seed,n,style):
    rng=random.Random(seed)
    items=corpus(seed,n,'depth' if style.startswith('joint') else 'normal')
    result=[]
    for q,_,lang in items:
        p=q.split()
        depth=6 if style.startswith('joint') else 3
        value=0
        for j in range(depth):
            who,op,v=p[3*j:3*j+3]
            if style.startswith('joint'):v=str(rng.randint(100,999))
            if who==p[-1]:value+=int(v)*(1 if op==verbs[lang][0] else -1)
            if style.endswith('mixed') and rng.random()<.5:who,op=op,who
            p[3*j:3*j+3]=[who,op,v]
        result.append((' '.join(p),value,lang))
    return result

def binding(s,mode):
    job=Run(f'combo-{mode}-{s}','compositional',s)
    seedall(s)
    m=Slot('placed')
    o=torch.optim.AdamW(m.parameters(),lr=.005,weight_decay=.0001)
    X,Z,Y=pack(shift(s+20100,3072,mode),'placed')
    for i in range(800):
        idx=torch.randint(len(X),(64,))
        loss=F.mse_loss(m(X[idx],Z[idx]),Y[idx])
        o.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step()
        if i%200==0:log(job.path/'history.jsonl',dict(loss=float(loss.detach()),step=i))
    rows=[]
    with torch.inference_mode():
        for style in ['normal','mixed','joint','joint-mixed']:
            x,z,y=pack(shift(s+20200,480,style),'placed')
            v=m.e(x);h=m.conv(F.pad(v.transpose(1,2),(2,0))).transpose(1,2)
            c=m.w(torch.cat([h,v[:,-1:].expand(-1,x.shape[1],-1)],-1)).squeeze(-1)
            for kind,pred in [('float',m(x,z)),('quantized',(z*c.round().clamp(-1,1)).sum(1))]:
                rows.append(dict(shift=style,arm=kind,n=len(y),hits=int((pred.round()==y).sum())))
    torch.save(dict(weights=m.state_dict(),opt=o.state_dict(),rng=torch.get_rng_state()),job.path/'final.pt')
    job.finish(rows=rows,params=tally(m),steps=800)
if __name__=='__main__':
    for s in seeds:
        law(s)
        for k in ['normal','mixed']:binding(s,k)
