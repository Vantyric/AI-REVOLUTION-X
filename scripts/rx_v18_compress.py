"""Student and rank tests. No test or stress examples are teachers."""
from rx_v18_math import *
from rx_v18_ref import subset
def metrics(rows,out):
    return {k:v for k,v in mark(rows,out).items() if k in ('hits','answered','flags','n')}
def test(s):
    j=Run(f'student-{s}','compression & curriculum',s)
    m=frozen('prime');net,(tb,_)=load_core(s,m);net.requires_grad_(False)
    bank=pil();old=protected();rows=old+bank;xx=inputs(m,rows)
    base=read(P/'grow-control-1801-0/answers.json')
    oldout=answers(m,old[:90],64)+answers(m,old[90:],32)
    train=trainrows();x=inputs(m,train)
    y=torch.tensor([r['op'] if r['op']>=0 else 6 for r in train]);labels=net(x).detach()
    stats=[];syn=[]
    def score(nn1,key,train_s=0,**kw):
        t=clock();actions=decide(xx,nn1,rows)
        out=[infer(tb,a,r['q'])for a,r in zip(actions,rows)]
        full=[z or p for z,p in zip(out,oldout+base)]
        took=clock()-t
        keep=[int(r['a']==z)for r,z in zip(old,full)]
        lost=[i for i,(a,h,r)in enumerate(zip(oldout,keep,old))if r['a']==a and not h]
        params=sum(p.numel()for p in nn1.parameters())
        stats.append(dict(arm=key,params=params,bytes=params*4,train_s=train_s,compute=took,calls=sum(bool(z)for z in out[len(old):]),lost=lost,keep=sum(keep),**kw,**metrics(bank,full[len(old):])))
        return out[len(old):]
    out=score(net,'full')
    a,b,c=net.net;u,d,v=torch.linalg.svd(a.weight,full_matrices=False)
    for rank in (2,4,8,12,24):
        z=nn.Sequential(nn.Linear(1200,rank,bias=False),nn.Linear(rank,48),nn.SiLU(),c)
        with torch.no_grad():
            z[0].weight.copy_(v[:rank]);z[1].weight.copy_(u[:,:rank]*d[:rank]);z[1].bias.copy_(a.bias)
        score(z,'rank'+str(rank))
    ids={r['q']:i for i,r in enumerate(train)}
    teach=subset();pool=torch.tensor([ids[r['q']]for r in teach])
    verified={}
    for k in ['4','9']:
        gold=read(P/f'ref{k}-teach/answers.json')
        verified[k]=torch.tensor([ids[r['q']]for r,z in zip(teach,gold)if z.strip()==str(r['op'])])
        raw=read(P/f'ref{k}-pilot/answers.json')
        for mode in ('ref','mixed','matched'):
            routed=[bool(z)for z in out]if mode!='matched'else [False]*len(bank)
            if mode=='matched':
                for i in random.Random(s).sample(range(len(bank)),sum(bool(z)for z in out)):routed[i]=True
            resp=[a if mode=='ref' or not active else b or c for a,b,c,active in zip(raw,out,base,routed)]
            syn.append(dict(model=k,mode=mode,ref_n=len(bank)if mode=='ref'else routed.count(False),**metrics(bank,resp)))
    amb=torch.where(y==6)[0];hard=F.cross_entropy(labels,y,reduction='none').argsort(descending=True)
    for mode in ['gold','soft','error','shuffled','limited','t4','t9','random4','random9','bad','fixed']:
        torch.manual_seed(s)
        hidden=86 if mode=='fixed'else 12
        a=nn.Sequential(nn.Linear(1200,hidden),nn.SiLU(),nn.Linear(hidden,7))
        o=torch.optim.AdamW(a.parameters(),lr=.012)
        lrng=torch.Generator().manual_seed(s)
        pos=pool
        if mode in ('t4','t9'):pos=verified[mode[-1]]
        if mode.startswith('random'):pos=pool[torch.randperm(len(pool))[:len(verified[mode[-1]])]]
        if mode=='bad':pos=pool[~torch.isin(pool,verified['4'])]
        if not len(pos):continue
        small=mode in ('limited','t4','t9','random4','random9','bad')
        training=torch.cat((pos,amb[:288]))if small else torch.arange(len(x))
        targ=y.clone()
        if mode=='shuffled':targ=targ[torch.randperm(len(y))]
        # The untuned parent's actual wrong answers, from training tasks only.
        if mode=='error':
            q=random.Random(s).sample(range(len(train)),512)
            errs=answers(m,[train[i]for i in q],32)
            hard=torch.tensor([i for i,z in zip(q,errs) if z!=train[i].get('a','') and y[i]!=6])
        t=clock();losses=[]
        for i in range(480):
            ix=training[torch.randint(len(training),(96,),generator=lrng)]
            if mode=='error' and len(hard):ix[:24]=hard[torch.randint(len(hard),(24,))]
            loss=F.cross_entropy(a(x[ix]),(labels[ix]/1.6).softmax(1) if mode=='soft'else targ[ix])
            o.zero_grad();loss.backward();o.step()
            if i%80==79:losses.append(loss.item())
        dt=clock()-t
        torch.save(dict(weights=a.state_dict(),optimizer=o.state_dict(),step=480,rng=torch.get_rng_state(),gen=lrng.get_state(),pool=training),j.path/f'{mode}.pt')
        score(a,mode,dt,losses=losses,ntrain=len(training),hard=len(hard)if mode=='error'else 0)
    j.finish(rows=stats,synthetic=syn,verified={k:len(v)for k,v in verified.items()},teacher_n=len(teach))
if __name__=='__main__':
    for s in seeds:test(s)
