"""Train-only feedback allocation and intervention controls. All examples synthetic and reference-verified."""
from rx_v13_neural import *
def task(seed,n,channel):
    g=torch.Generator().manual_seed(seed)
    a,b,c,d=torch.randint(0,8,(4,n),generator=g)
    f=torch.arange(n)%8
    x=oh(torch.stack([a,b,c,d,f],1),8).flatten(1)
    if channel=='value':
        y=torch.stack([a,b,a+b,a-b,torch.maximum(a,b),a+c-b,d*2+b,torch.where(a<b,c,d)],1)[torch.arange(n),f]%8
        ref=torch.tensor([[i,j,i+j,i-j,max(i,j),i+k-j,l+l+j,k if i<j else l][m]%8 for i,j,k,l,m in torch.stack([a,b,c,d,f],1).tolist()])
    elif channel=='format':
        # Symbolic output obligation: choose a terminator from explicit interacting fields.
        y=torch.where(f<4,f,torch.where(c%2==0,a,b))
        ref=torch.tensor([k if k<4 else (i if e%2==0 else j) for i,j,e,k in torch.stack([a,b,c,f],1).tolist()])
    else:
        # Smallest sufficient budget tier for a bounded repeated-subtraction routine.
        y=((a+1)*(b+1)+7)//8-1
        ref=torch.tensor([len(range(0,(i+1)*(j+1),8))-1 for i,j in zip(a.tolist(),b.tolist())])
    assert torch.equal(ref,y)
    return x,y,f,2+f+((c+d)%3)
def fit(seed,kind,mode):
    seedall(seed)
    reservoir=[task(seed+13*i,1024,kind) for i in range(4)]
    mine=task(seed+138,512,kind);benefit=task(seed+410,512,kind);dev=task(seed+829,1536,kind)
    m=nn.Sequential(nn.Linear(40,64),nn.SiLU(),nn.Linear(64,8))
    initial=flat(m);opt=torch.optim.AdamW(m.parameters(),lr=.01)
    exp=Run(f'errors-{mode}-{kind}-{seed}','core',seed,samples=512,steps=160,data=digest(*[x for a in reservoir+[mine,benefit,dev] for x in a]),params=tally(m),lr=.01)
    rounds=[];total=0;cost=0.
    for j,(x,y,f,price) in enumerate(reservoir):
        tic=clock()
        with torch.no_grad():
            p=m(x).softmax(1)
            err=(m(mine[0]).argmax(1)!=mine[1]).float()
            rates=torch.stack([err[mine[2]==i].mean() for i in range(8)])
            if mode=='random':ids=torch.randperm(len(y))[:128]
            if mode=='balanced':ids=torch.cat([torch.where(f==i)[0][torch.randperm(128)[:16]] for i in range(8)])
            if mode=='hard':ids=p[torch.arange(len(y)),y].topk(128,largest=False).indices
            if mode=='uncertain':ids=p.amax(1).topk(128,largest=False).indices
            if mode=='diverse':
                ids=[0];dist=torch.full((len(y),),1e6)
                for _ in range(127):
                    dist=torch.minimum(dist,(x-x[ids[-1]]).square().sum(1));ids.append(int(dist.argmax()))
                ids=torch.tensor(ids)
            if mode=='fingerprint':ids=torch.multinomial(.05+rates[f],128)
            if mode=='utility':
                # Actual one-step lookahead on a separate training-only feedback partition.
                params=[v.clone() for v in m.parameters()]
                before=F.cross_entropy(m(benefit[0]),benefit[1]);gains=[]
                for i in range(8):
                    idx=torch.where(f==i)[0][:32]
                    with torch.enable_grad():
                        grads=torch.autograd.grad(F.cross_entropy(m(x[idx]),y[idx]),tuple(m.parameters()))
                    for w,s,g in zip(m.parameters(),params,grads):w.copy_(s-.1*g)
                    gains.append(float(before-F.cross_entropy(m(benefit[0]),benefit[1])))
                    for w,s in zip(m.parameters(),params):w.copy_(s)
                u=torch.tensor(gains);u=(u-u.min())/(u.std()+1e-8)
                ids=torch.multinomial((.1+u[f])/price,128)
        selection=clock()-tic;cost+=selection;total+=int(price[ids].sum())
        batches=ids[torch.randint(128,(40,32))]
        for idx in batches:
            loss=F.cross_entropy(m(x[idx]),y[idx]);opt.zero_grad();loss.backward();opt.step()
        torch.save(dict(weights=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),ids=ids,batches=batches),exp.path/f'{j+1}.pt')
        rounds.append(dict(selection_s=selection,family_hist=torch.bincount(f[ids],minlength=8).tolist(),feedback=ok(m(benefit[0]).argmax(1)==benefit[1]),loss=loss.item()))
    good=m(dev[0]).argmax(1)==dev[1]
    save(exp.path/'scores.json',good.int().tolist())
    exp.finish(rounds=rounds,delta=float((flat(m)-initial).norm()),hits=int(good.sum()),n=len(good),cost_units=total,selection_s=cost)
def pairs(seed,n,ordinary,test):
    g=torch.Generator().manual_seed(seed)
    randint=lambda:torch.randint(4,(n,),generator=g)
    x,y,z,w=randint(),randint(),randint(),randint()
    cond=w%2
    relevant=torch.where(cond==0,x,y)
    mask=(torch.arange(n)%7==0)
    def encode(a,b,h):
        truth=(torch.where(cond==0,a,b)+z)%4
        nuisance=torch.where(torch.rand(n,generator=g)<(.0 if test else .95),truth,randint()) if h is None else h
        a=torch.where(mask&(cond==0),4,a);b=torch.where(mask&(cond==1),4,b)
        return torch.cat([oh(a,5),oh(b,5),oh(z,4),oh(w,4),oh(nuisance,4)*2],1),torch.where(mask,4,truth),nuisance
    a,b,h=encode(x,y,None)
    flip=torch.arange(n)%2==1
    shift=3 if test else 1
    xx=(x+torch.where((cond==0)==flip,shift,0))%4
    yy=(y+torch.where((cond==1)==flip,shift,0))%4
    c,d,_=encode(xx,yy,None if ordinary else (h+1+randint())%4)
    assert torch.equal(b!=d,flip&~mask)
    return a,c,b,d,mask,flip
def intervention(seed,arm):
    seedall(seed)
    tr=pairs(seed,2048,arm=='biased',False)
    te=pairs(seed+987,4096,False,True)
    m=nn.Sequential(nn.Linear(22,64),nn.SiLU(),nn.Linear(64,5))
    opt=torch.optim.AdamW(m.parameters(),lr=.01);initial=flat(m)
    exp=Run(f'cause-{arm}-{seed}','core',seed,params=tally(m),steps=180,lr=.01,data=digest(*tr,*te))
    plan=torch.randint(2048,(180,64))
    for step,i in enumerate(plan,1):
        x,y,a,b,mask,flip=[v[i] for v in tr]
        q,r=m(x),m(y);loss=(F.cross_entropy(q,a)+F.cross_entropy(r,b))/2
        if arm=='relation':
            p=q.softmax(1);index=(torch.arange(4)[None]-flip.long()[:,None])%4
            desired=torch.cat([p[:,:4].gather(1,index),p[:,4:]],1)
            loss+=.5*torch.square(r.softmax(1)-desired).sum(1).mean()
        opt.zero_grad();loss.backward();opt.step()
        log(exp.path/'events.jsonl',dict(step=step,loss=loss.item()))
        if step in [90,180]:torch.save(dict(weights=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),plan=plan),exp.path/f'{step}.pt')
    x,y,a,b,mask,flip=te
    good=(m(x).argmax(1)==a)&(m(y).argmax(1)==b)
    save(exp.path/'scores.json',good.int().tolist())
    exp.finish(hits=int(good.sum()),n=len(good),stable=ok(good[~flip&~mask]),changed=ok(good[flip&~mask]),unknown=ok(good[mask]),delta=float((flat(m)-initial).norm()))
if __name__=='__main__':
    for seed in seeds:
        for arm in ['biased','diverse','relation']:intervention(seed,arm)
        for ch in ['value','format','budget']:
            for mode in ['random','balanced','hard','uncertain','diverse','fingerprint','utility']:fit(seed,ch,mode)
        print(seed,'complete')
