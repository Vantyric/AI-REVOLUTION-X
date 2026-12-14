"""Function induction from response fingerprints. A bounded two-register VM, no text eval."""
from rx_v13_neural import *
D=8;K=16
def world(seed):
    rg=np.random.default_rng(seed)
    base=[np.arange(D)]
    for _ in range(6):
        p=rg.permutation(D);base.extend([p,np.argsort(p)])
    base.extend([base[0],base[1],base[3]])
    return np.array(base),rg.standard_normal((8,6)),rg.standard_normal((2,6))
def cues(k,A,B,rg,noise):
    return np.concatenate([A[k//2],B[k%2]],-1)+noise*rg.standard_normal((*k.shape,12))
def vm(x,y,skills,branch,rep,register):
    # If branch then execute only when other register is odd. Loop one or two times.
    for i in range(skills.shape[1]):
        r=register[:,i]
        a=np.where(r,y,x);b=np.where(r,x,y)
        op=skills[:,i]
        u=op[np.arange(len(a)),a];v=op[np.arange(len(a)),u]
        new=np.where(branch[:,i]&(b%2==0),a,np.where(rep[:,i],v,u))
        x=np.where(r,x,new);y=np.where(r,new,y)
    return x*D+y
class Router(nn.Module):
    def __init__(self,mod):
        super().__init__();self.mod=mod
        self.hidden=nn.Sequential(nn.Linear(12,48),nn.SiLU())
        self.pick=nn.Linear(48,K)
        if mod:self.bank=nn.Parameter(torch.randn(K,D,D)*.1)
        else:self.head=nn.Sequential(nn.Linear(48+D,16),nn.SiLU(),nn.Linear(16,D))
    def forward(self,x,q):
        z=self.hidden(q);r=self.pick(z)
        if self.mod:return torch.einsum('bi,kij,bk->bj',oh(x,D),self.bank,r.softmax(1)),r
        return self.head(torch.cat([z,oh(x,D)],1)),r
def training(seed):
    rg=np.random.default_rng(seed+51);M,A,B=world(seed)
    k=np.tile(np.repeat(np.arange(K),D),16);x=np.tile(np.arange(D),K*16)
    q=cues(k,A,B,rg,.09);y=M[k,x]
    return x,q,y,k
def fit(seed,arm):
    seedall(seed);x,q,y,k=training(seed)
    m=Router(arm!='unified');ini=flat(m)
    opt=torch.optim.AdamW(m.parameters(),lr=.018)
    run=Run(f'ops-{arm}-{seed}','ODL',seed,params=tally(m),data=digest(x,q,y,k),steps=720,samples=len(x),lr=.018)
    X,Q,Y,labels=torch.tensor(x),torch.tensor(q).float(),torch.tensor(y),torch.tensor(k)
    batch=torch.randint(len(x),(720,128))
    for step,idx in enumerate(batch,1):
        z,g=m(X[idx],Q[idx])
        loss=F.cross_entropy(z,Y[idx])
        if arm!='latent':loss=loss+.25*F.cross_entropy(g,labels[idx])
        opt.zero_grad();loss.backward();opt.step()
        log(run.path/'events.jsonl',dict(step=step,loss=loss.item()))
        if step in (360,720):torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),plan=batch,step=step),run.path/f'{step}.pt')
    return m.eval(),run,float((flat(m)-ini).norm())
def proto(q,functions,noise=.15):
    # No operation labels. Assign noisy observations to recurrent prototypes and merge by response vector.
    keys=[];counts=[];votes=[];x,y=functions
    for u,a,b in zip(q,x,y):
        d=((np.array(keys)-u)**2).sum(1) if keys else []
        if not len(d) or min(d)>2.:
            keys.append(u.copy());counts.append(0);votes.append(np.zeros((D,D),dtype=int))
        i=int(np.argmin(d)) if len(d) and min(d)<=2. else len(keys)-1
        counts[i]+=1;keys[i]+=(u-keys[i])/counts[i];votes[i][a,b]+=1
    M=np.array(votes).argmax(2)
    return np.array(keys),M,np.unique(M,axis=0)
def nearest(q,keys):
    dist=(q*q).sum(-1,keepdims=True)+(keys*keys).sum(-1)-2*q@keys.T
    return dist.argmin(-1)
def laws(F):
    S={tuple(x) for x in F}
    return dict(unique=len(S),id=int(tuple(range(D)) in S),
        inverse=sum(tuple(np.argsort(x)) in S for x in F if len(set(x))==D),
        commutes=sum(np.array_equal(a[b],b[a]) for a in F for b in F),
        closed=sum(tuple(a[b]) in S for a in F for b in F),pairs=len(F)**2,
        associative=all(np.array_equal(a[b][c],a[b[c]]) for a in F for b in F for c in F))
@torch.no_grad()
def look(net,q):
    if net.mod:
        z=net.pick(net.hidden(torch.tensor(q).float())).softmax(1)
        return (z@net.bank.flatten(1)).reshape(*q.shape[:-1],D,D).argmax(-1).numpy()
    chunks=[]
    for v in np.array_split(q.reshape(-1,12),16):
        t=torch.tensor(v).float().repeat_interleave(D,0)
        chunks.append(net(torch.arange(D).repeat(len(v)),t)[0].argmax(1).numpy())
    return np.concatenate(chunks).reshape(*q.shape[:-1],D)
def run(seed):
    M,A,B=world(seed);x,q,y,k=training(seed)
    t=clock();keys,bank,unique=proto(q,(x,y));spent=clock()-t
    exp=Run(f'ops-induced-{seed}','ODL',seed,data=digest(x,q,y),samples=len(x))
    np.savez(exp.path/'bank.npz',keys=keys,functions=bank)
    nets={arm:fit(seed,arm) for arm in ['unified','routed','latent']}
    methods=['oracle','induced','single','unified','routed','latent','rebind']
    allres={k:{} for k in methods};raw={}
    for mode,sigma in [('mild',.09),('noisy',.60),('remap',.09)]:
        rg=np.random.default_rng(seed+200);A2=A[::-1] if mode=='remap' else A
        # Fresh calibration examples, no hidden skill names at inference.
        demo=cues(k,A2,B,rg,.09)
        keys2,bank2,_=proto(demo,(x,y))
        for length in [32,64,128]:
            tag=mode+str(length);n=384
            r=rg.integers(0,K,(n,length))
            z=rg.integers(D,size=(n,2));flags=rg.integers(0,2,(3,n,length)).astype(bool)
            q2=cues(r,A2,B,rg,sigma)
            gold=vm(z[:,0],z[:,1],M[r],*flags)
            # Cross-check first examples with a scalar language interpreter.
            for j in range(8):
                reg=z[j].tolist()
                for i,u in enumerate(r[j]):
                    ix=int(flags[2,j,i])
                    if not flags[0,j,i] or reg[1-ix]%2:
                        for _ in range(1+int(flags[1,j,i])):reg[ix]=int(M[u,reg[ix]])
                assert gold[j]==reg[0]*D+reg[1]
            raw[tag]={}
            for arm in methods:
                tic=clock()
                if arm=='oracle':ops=M[r]
                elif arm=='induced':ops=bank[nearest(q2,keys)]
                elif arm=='rebind':ops=bank2[nearest(q2,keys2)]
                elif arm=='single':ops=bank[nearest(q2[:,:,:6],keys[:,:6])]
                else:ops=look(nets[arm][0],q2)
                route=clock()-tic
                ans=vm(z[:,0],z[:,1],ops,*flags);hits=ans==gold
                allres[arm][tag]=dict(hits=int(hits.sum()),n=n,route_s=route,total_s=clock()-tic,functions=float(np.all(ops==M[r],2).mean()))
                raw[tag][arm]=hits.astype(int).tolist()
            limits()
    # New random permutation, withheld from training. Compare a genuinely new function with aliases.
    few={}
    for shots in [1,2,4,8]:
        correct=[]
        for _ in range(256):
            p=rg.permutation(D)
            while any(np.array_equal(p,z) for z in M):p=rg.permutation(D)
            idx=rg.choice(D,shots,replace=False)
            matches=M[(M[:,idx]==p[idx]).all(1)]
            guess=matches[0].copy() if len(matches) else np.arange(D)
            guess[idx]=p[idx];correct.append(int((guess==p).sum()))
        few[shots]=sum(correct)/(D*256)
    save(exp.path/'scores.json',raw)
    stats=exp.finish(keys=len(keys),laws=laws(unique),ground=laws(np.unique(M,axis=0)),few=few,bytes=keys.nbytes+bank.nbytes,fit_s=spent,scores={k:allres[k] for k in ['oracle','induced','single','rebind']})
    for a,(_,e,delta) in nets.items():e.finish(delta=delta,scores=allres[a])
    print(seed,len(keys),stats['laws'],{a:[allres[a][f'{mode}128']['hits'] for mode in ['mild','noisy','remap']] for a in methods},few,flush=True)
if __name__=='__main__':
    for seed in seeds:run(seed)
