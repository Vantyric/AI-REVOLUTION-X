"""Mechanistic probes only. Structured decimal positions and the operation are supplied."""
from rx_v17_measure import *
def generate(seed,n,w):
    g=random.Random(seed)
    # Exact integer oracle, left padding for unequal widths.
    x=[];y=[];carry=[]
    for _ in range(n):
        a=g.randrange(10**(w-1),10**w)
        b=g.randrange(10**g.randint(1,w))
        def digits(q,k=w):return list(map(int,str(q).zfill(k)[::-1]))
        x.append(list(zip(digits(a),digits(b))))
        y.append(digits(a+b,w+1))
        carry.append([int(a%10**j+b%10**j>=10**j)for j in range(1,w+1)])
    return [torch.tensor(t) for t in (x,y,carry)]

class Column(nn.Module):
    def __init__(self,prime):
        super().__init__()
        ids=[encode(str(k))for k in range(10)]
        assert all(len(v)==1 for v in ids)
        self.register_buffer('digit',prime.E.weight.detach()[[v[0]for v in ids]])
        self.transform=nn.Sequential(nn.Linear(177,96),nn.SiLU(),nn.Linear(96,177))
    def unroll(self,x,action):
        c=torch.zeros(len(x),1);out=[];trace=[]
        for ab in x.unbind(1):
            h=self.transform(torch.cat([12*self.digit[ab].sum(1),c],1))
            trace.append(h[:,176])
            c=h[:,176:].sigmoid()
            if action=='zero':c=c*0
            if action=='swap':c=c.roll(1,0)
            out.append(h[:,:176]@self.digit.T)
        return torch.stack(out,1),torch.stack(trace,1)

def column(seed):
    job=Run(f'column-{seed}','skill',seed)
    m=parent(2560);train=generate(seed,3000,3)
    outcomes=[]
    for arm in ('label','trace','scramble'):
        torch.manual_seed(seed);net=Column(m);opt=torch.optim.AdamW(net.parameters(),lr=.014)
        t=clock()
        for i in range(720):
            idx=torch.randint(len(train[0]),(96,));x,y,c=[v[idx]for v in train]
            if arm=='scramble':y=y.roll(1,0)
            z,u=net.unroll(x,'keep')
            loss=F.cross_entropy(z.flatten(0,1),y[:,:-1].reshape(-1))
            loss=loss+(F.binary_cross_entropy_with_logits(u,c.float()) if arm=='trace'else F.binary_cross_entropy_with_logits(u[:,-1],y[:,-1].float()))
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
            if i%60==0:log(job.path/(arm+'.jsonl'),dict(step=i+1,nll=float(loss.detach()),**limits()))
        train_s=clock()-t
        torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),seed=seed,step=720,parent=sha(D/'2560.pt')),job.path/(arm+'.pt'))
        with torch.no_grad():
            for w in [4,8,16,32]:
                x,y,c=generate(seed+100*w,512,w)
                for action in ['keep','zero','swap','misalign']:
                    v=x.clone()
                    if action=='misalign':v[:,:,1]=v[:,:,1].roll(1,1)
                    t=clock();z,u=net.unroll(v,action)
                    pred=torch.cat([z.argmax(2),(u[:,-1:]>0).long()],1)
                    hits=int((y==pred).all(1).sum())
                    outcomes.append(dict(arm=arm,action=action,width=w,hits=hits,n=len(x),train_s=train_s,digits=float((y==pred).float().mean()),infer=clock()-t))
    job.finish(rows=outcomes,params=sum(p.numel()for p in net.parameters()))

def reversible(s):
    job=Run(f'rls-{s}','fast memory',s)
    g=np.random.default_rng(s)
    m=parent(2560)
    # 32 fixed teachers with shared rank 6 on PRIME lexical features.
    V=m.E.weight[:768,:32].detach().numpy().astype(float)*25
    g.shuffle(V)
    A=V[:240];B=V[240:440]
    maps=g.normal(size=(32,6))@g.normal(size=(6,32))
    Y=np.sign(A@maps);test=np.sign(B@maps)
    rows=[]
    for n in (8,16,32):
        P0=np.eye(32)/.3;W0=np.zeros((32,n));M=Y[:,:n]
        def update(p,w,x,y,sign):
            v=p@x;k=v/(sign+x@v)
            return p-np.outer(k,v),w+np.outer(k,y-x@w)
        t=clock();p,w=P0,W0
        for x,y in zip(A,M):p,w=update(p,w,x,y,1)
        fit=clock()-t
        t=clock();u,d,v=np.linalg.svd(w,full_matrices=False)
        for rank in (2,6,n):
            W=(u[:,:rank]*d[:rank])@v[:rank]
            rows.append(dict(n=n,arm='rank',level=rank,acc=float((np.sign(B@W)==test[:,:n]).mean()),params=(32+n)*rank,seconds=clock()-t))
        for k in (4,12,32):
            t=clock()
            ix=abs(w).argsort(0).argsort(0)>=32-k
            rows.append(dict(n=n,arm='mask',level=k,acc=float((np.sign(B@(ix*w))==test[:,:n]).mean()),params=k*n,seconds=clock()-t))
        t=clock()
        for x,y in zip(A[180:],M[180:]):p,w=update(p,w,x,y,-1)
        undo=clock()-t
        W=np.linalg.solve(A[:180].T@A[:180]+.3*np.eye(32),A[:180].T@M[:180])
        rows.append(dict(n=n,arm='undo',error=float(abs(W-w).max()),fit=fit,seconds=undo))
        orders={'random':g.permutation(240),'depend':np.argsort(abs(A@maps[:,:n]).mean(1))[::-1]}
        for key in ['random','depend','errors','diverse']:
            t=clock();W=W0.copy();pool=list(range(len(A)));path=[]
            for j in range(len(A)):
                if key=='diverse':i=pool[int((np.linalg.norm(A[pool],axis=1) if not j else abs(A[pool]@A[visited].T).max(1)*-1).argmax())]
                elif key=='errors':i=pool[int((np.sign(A[pool]@W)!=M[pool]).mean(1).argmax())]
                else:i=orders[key][j]
                if not j:visited=[]
                visited.append(i);pool.remove(i)
                W+=np.outer(A[i],M[i]-A[i]@W)/(.1+A[i]@A[i])*.27
                if j in (31,95,239):path.append(float((np.sign(B@W)==test[:,:n]).mean()))
            rows.append(dict(n=n,arm=key,curve=path,seconds=clock()-t))
    job.finish(rows=rows)
if __name__=='__main__':
    for s in seeds:
        column(s);reversible(s)
