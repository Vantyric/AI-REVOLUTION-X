"""Measured controls for sparsity, compression, inquiry and reversible adaptation."""
from rx_v18_math import *
def run(s):
    j=Run(f'discovery-{s}','legacy hypothesis controls',s)
    g=np.random.default_rng(s)
    rows=[]
    for task in ['period','break','power']:
        for strategy in ['edges','random','spread','adaptive']:
            success=detected=0
            rng=np.random.default_rng(s)
            for trial in range(256):
                at=int(rng.integers(1,64));p=int(rng.integers(2,9))
                y=np.arange(65)
                if task=='period':y=np.where(y%p,1.,0.)
                elif task=='break':y=np.maximum(0,y-at).astype(float)
                else:y=np.maximum(0,y-at).astype(float)**2
                if strategy=='edges':ix=np.array([0,64,16,32,48])
                if strategy=='random':ix=rng.choice(65,5,False)
                if strategy=='spread':ix=np.array([0,13,29,47,64])
                if strategy=='adaptive':
                    ix=[0,64];a=0;b=64
                    for i in range(3):
                        x=(a+b)//2;ix.append(x)
                        if y[x]==0:a=x
                        else:b=x
                detected+=int(y[ix].max()>0)
                pred=np.interp(np.arange(65),sorted(ix),y[sorted(ix)])
                success+=int(np.allclose(pred,y))
            rows.append([task,strategy,detected,success])
    # Matched rank-update test on a noisy 20-dimensional associative system.
    x=g.normal(size=(128,20));y=g.normal(size=(128,8))
    c=np.eye(20)+x.T@x;d=x.T@y;w=np.linalg.solve(c,d)
    u=g.normal(size=(32,20));v=g.normal(size=(32,8))
    a=np.linalg.inv(c)
    for q,t in zip(u,v):
        z=a@q;a-=np.outer(z,z)/(1+q@z);d+=np.outer(q,t)
    updated=a@d
    for q,t in reversed(list(zip(u,v))):
        z=a@q;a+=np.outer(z,z)/(1-q@z);d-=np.outer(q,t)
    delta=float(np.max(np.abs(a@d-w)))
    # Learn minimal predictive state for a two-step noisy causal map.
    xx=g.normal(size=(3000,12));y=(xx[:,0]>0).astype(int)
    y2=(xx[:,1]+xx[:,2]>0).astype(int)
    curve=[]
    for width in (1,2,4,8):
        for future in (0.,1.):
            torch.manual_seed(s)
            net=nn.Sequential(nn.Linear(12,width),nn.Tanh(),nn.Linear(width,2))
            opt=torch.optim.AdamW(net.parameters(),lr=.035)
            tx=torch.tensor(xx,dtype=torch.float);target=torch.tensor(np.c_[y,y2],dtype=torch.float)
            t=clock()
            for k in range(160):
                ix=torch.randint(2300,(64,))
                z=net(tx[ix])
                loss=F.binary_cross_entropy_with_logits(z,target[ix],reduction='none').mean(0)
                cost=loss[0]+future*loss[1];opt.zero_grad();cost.backward();opt.step()
            with torch.no_grad():
                z=net(tx[2300:]);acc=((z>0)==target[2300:]).sum(0)
                score=(1+future)-float((acc[0]+future*acc[1])/700)+.001*width*14+.0001*width*4
            curve.append([width,future,*acc.tolist(),clock()-t,score])
            torch.save(dict(weights=net.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),seed=s,step=160),j.path/f'state{width}-{int(future)}.pt')
    m=frozen('prime');net,(t,_)=load_core(s,m);rows_=pil()+protected();vec=inputs(m,rows_)
    sparsity=[];base=read(P/'grow-control-1801-0/answers.json');v=net.net[0].weight.detach().clone()
    backup=answers(m,protected()[:90],64)+answers(m,protected()[90:],32)
    def evaluate(net):
        actions=decide(vec,net,rows_)
        out=[infer(t,a,r['q']) or p for a,r,p in zip(actions,rows_,base+backup)]
        lost=sum(r['a']==x and r['a']!=y for x,y,r in zip(backup,out[len(base):],protected()))
        return [mark(pil(),out[:len(base)])['hits'],lost]
    with torch.no_grad():
        for k in [1.,.5,.2,.05]:
            for mode in ['mag','random']:
                keep=int(k*v.numel());mag=v.abs()if mode=='mag'else torch.rand_like(v)
                net.net[0].weight.copy_(v*(mag>=mag.flatten().topk(keep).values[-1]))
                sparsity.append([mode,keep,*evaluate(net)])
    # Dynamic calculation versus direct reuse. No change to the frozen weights.
    with torch.no_grad():net.net[0].weight.copy_(v)
    probes=[r for r in pil()if r['op']>=0]
    x=inputs(m,probes);y=torch.tensor([r['op']for r in probes])
    sample=[r for r in read(P/'data/train.json')if r['op']>=0][:240]
    train=inputs(m,sample);targets=torch.tensor([r['op']for r in sample]);geometry=[]
    for view in (slice(0,1024),slice(1024,None),slice(None)):
        K=F.normalize(x[:,view])@F.normalize(train[:,view]).T
        for k in [1,5]:
            z=targets[K.topk(k).indices].mode(1).values
            geometry.append([k,len(y),int((z==y).sum())])
    j.finish(probes=rows,inverse=delta,update_delta=float(np.max(abs(updated-w))),states=curve,sparsity=sparsity,geometry=geometry)
if __name__=='__main__':
    for s in seeds:run(s)
