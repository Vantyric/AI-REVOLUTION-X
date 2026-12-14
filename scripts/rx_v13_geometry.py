"""Functional constraints on actual normalized steps, and transaction reversibility."""
from rx_v13_common import *
from rx_v12_cpu import torch,nn,F,seedall,flat,tally,ok,oh
import copy,zlib,pickle
def data(seed,n):
    g=torch.Generator().manual_seed(seed)
    x=torch.randn(5,n,6,generator=g)
    z=oh(torch.arange(5),5)[:,None,:].expand(5,n,5)
    label=((x[:,:,[0,1,2,3,0]].diagonal(dim1=0,dim2=2).T>0)^ (torch.arange(5)[:,None]==4))
    return torch.cat([x,z*.8],2),label.float()
def net():
    return nn.Sequential(nn.Linear(11,32),nn.Tanh(),nn.Linear(32,1),nn.Flatten(start_dim=0))
def install(m,x):
    with torch.no_grad():
        for p in m.parameters():
            n=p.numel();p.copy_(x[:n].reshape_as(p));x=x[n:]
def grad(m,loss):return torch.cat([x.flatten() for x in torch.autograd.grad(loss,m.parameters())]).detach()
def bce(m,x,y):return F.binary_cross_entropy_with_logits(m(x),y)
@torch.no_grad()
def measure(m,bank):
    x,y=bank
    return [ok((m(a)>0)==b.bool()) for a,b in zip(x,y)]
def warm(seed):
    seedall(seed);tr=data(seed,640)
    m=net();opt=torch.optim.AdamW(m.parameters(),lr=.015)
    for _ in range(320):
        r=torch.randint(4,(128,));i=torch.randint(640,(128,))
        loss=bce(m,tr[0][r,i],tr[1][r,i])
        opt.zero_grad();loss.backward();opt.step()
    return tr,m
def shield(seed,lr,arm,lengths=None):
    tr,m=warm(seed);test=data(seed+3001,1024)
    X,Y=data(seed+999,96);X=X[:4];Y=Y[:4]
    initial=flat(m);baseline=measure(m,test)
    exp=Run(f'geo-{arm}-{int(lr*1000)}-{seed}','ODL',seed,lr=lr,steps=96,params=tally(m),data=digest(*tr,X,Y,*test))
    opt=torch.optim.AdamW(m.parameters(),lr=lr)
    theta=[grad(m,bce(m,x,y)) for x,y in zip(X,Y)]
    H=torch.stack(theta);basis=torch.linalg.qr(H.T).Q
    fisher=H.square().mean(0);fisher/=fisher.mean()
    with torch.no_grad():
        y0=m(X).reshape(4,-1);ref=m[1](m[0](X));base_margin=y0*(2*Y-1)
        old_bad=(base_margin<=0).float().mean(1)
    plan=torch.randint(640,(96,64));dirs=torch.randint(4,(96,32));trace=[]
    def risk():
        z=m(X).reshape(4,-1);margin=z*(2*Y-1)
        penalty=(torch.relu(torch.minimum(base_margin,torch.ones_like(margin))-margin)**2).mean(1)
        drift=(m[1](m[0](X))-ref).square().mean((1,2))
        return penalty+.08*drift
    budget=torch.tensor([.018,.028,.028,.028])
    for j,idx in enumerate(plan):
        before=flat(m);a,b=tr[0][4,idx],tr[1][4,idx]
        loss=bce(m,a,b)
        if arm=='replay':
            loss=.5*loss+.5*bce(m,tr[0][dirs[j],idx[:32]],tr[1][dirs[j],idx[:32]])
        if arm=='ewc':
            v=torch.cat([p.flatten() for p in m.parameters()])
            loss=loss+.1*(fisher*(v-initial)**2).sum()
        opt.zero_grad();loss.backward()
        gn=nn.utils.clip_grad_norm_(m.parameters(),3.,error_if_nonfinite=True)
        opt.step();delta=flat(m)-before
        stepped=False;choice=0
        if arm=='ogd':install(m,before+delta-basis@(basis.T@delta))
        if arm=='matched':install(m,before+delta*lengths[j]/max(1e-9,float(delta.norm())))
        if arm=='guard':
            with torch.no_grad():unsafe=bool((risk()>budget).any())
            if unsafe:
                stepped=True
                weights=(risk().detach()/budget-1).relu()
                normal=grad(m,(weights*risk()).sum())
                normal/=normal.norm().clamp_min(1e-10)
                corr=delta-torch.dot(delta,normal).clamp_min(0)*normal
                # Rerank multi-directional proposals by exact post-step behaviour on training anchors.
                best=-float('inf');chosen=before
                with torch.no_grad():
                    for i,v in enumerate([corr,corr-.25*delta.norm()*normal,corr-.75*delta.norm()*normal,delta*.5,corr*.25,delta*.1,delta*0]):
                        install(m,before+v)
                        if (risk()>budget).any():continue
                        benefit=-float(bce(m,a,b))-.002*float(v.square().sum())
                        if benefit>best:best=benefit;chosen=before+v;choice=i+1
                install(m,chosen)
        with torch.no_grad():
            real=flat(m)-before
            trace.append(dict(step=j+1,train_loss=loss.item(),grad=float(gn),proposal=delta.norm().item(),applied=real.norm().item(),active=stepped,choice=choice,risk=risk().tolist()))
        if j in [47,95]:
            torch.save(dict(weights=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),initial=initial,plan=plan,dirs=dirs,step=j+1),exp.path/f'{j+1}.pt')
    save(exp.path/'events.json',trace)
    scores=measure(m,test)
    e=exp.finish(initial=baseline,scores=scores,old=mean(scores[:4]),new=scores[4],active=sum(t['active'] for t in trace),
                 blocked=sum(t['applied']==0 for t in trace),path_length=sum(t['applied'] for t in trace),delta=(flat(m)-initial).norm().item())
    print(exp.path.name,round(e['old'],4),round(e['new'],4),e['active'],e['blocked'],round(e['path_length'],3))
    return [t['applied'] for t in trace]

def reversibility(seed):
    tr,m=warm(seed);test=data(seed+3001,512)
    exp=Run(f'undo-{seed}','ODL',seed,params=tally(m),data=digest(*tr,*test),steps=18)
    opt=torch.optim.AdamW(m.parameters(),lr=.018)
    sched=torch.optim.lr_scheduler.ExponentialLR(opt,.97)
    def update(j):
        k=j%5
        indices=torch.randint(640,(64,))
        opt.zero_grad();loss=bce(m,tr[0][k,indices],tr[1][k,indices]);loss.backward();opt.step();sched.step()
        return loss.item()
    def snap():
        return copy.deepcopy(dict(model=m.state_dict(),opt=opt.state_dict(),scheduler=sched.state_dict(),torch=torch.get_rng_state(),numpy=np.random.get_state(),python=random.getstate()))
    def restore(d):
        m.load_state_dict(d['model']);opt.load_state_dict(d['opt']);sched.load_state_dict(d['scheduler'])
        torch.set_rng_state(d['torch']);random.setstate(d['python']);np.random.set_state(d['numpy'])
    def equal(a,b):
        if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
        if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
        if isinstance(a,torch.Tensor):return torch.equal(a,b)
        if isinstance(a,np.ndarray):return np.array_equal(a,b)
        return a==b
    for i in range(4):update(i)
    pre=snap();w0=flat(m)
    update(4);post=snap();w1=flat(m)
    for name,d in [('before',pre),('after',post)]:torch.save(d,exp.path/f'{name}.pt')
    a,b=[(exp.path/(x+'.pt')).read_bytes() for x in ['before','after']]
    n=max(len(a),len(b));xor=np.bitwise_xor(np.frombuffer(a.ljust(n,b'\0'),dtype=np.uint8),np.frombuffer(b.ljust(n,b'\0'),dtype=np.uint8))
    comp=zlib.compress(xor.tobytes(),9)
    (exp.path/'xor.z').write_bytes(comp)
    reconstructed=np.bitwise_xor(np.frombuffer(zlib.decompress(comp),dtype=np.uint8),np.frombuffer(b.ljust(n,b'\0'),dtype=np.uint8)).tobytes()[:len(a)]
    assert reconstructed==a
    import io
    restore(torch.load(io.BytesIO(reconstructed),weights_only=False));update(4)
    exact=equal(snap(),post);assert exact
    losses=[update(j) for j in range(5,18)]
    final=snap();wF=flat(m)
    torch.save(final,exp.path/'final.pt')
    restore(pre);torch.randint(640,(64,)) # omission with identical subsequent examples
    for j in range(5,18):update(j)
    reference=flat(m);ref=measure(m,test)
    torch.save(snap(),exp.path/'omission.pt')
    restore(post);install(m,w0)
    only=equal(snap(),pre);update(4);err=(flat(m)-w1).norm().item()
    late=wF-(w1-w0);install(m,late)
    old=measure(m,test)
    d=(w1-w0);first=d[:352].view(32,11)
    U,S,V=torch.linalg.svd(first,full_matrices=False)
    approx=torch.cat([((U[:,:2]*S[:2])@V[:2]).flatten(),d[352:]])
    exp.finish(full_bytes=len(a),zip_bytes=len(zlib.compress(a,9)),xor_bytes=len(comp)+8,full_exact=exact,weights_only_exact=only,
        next_l2=err,rank2_bytes=(2*(32+1+11)+d.numel()-352)*4,rank2_error=(d-approx).norm().item(),late_l2=(late-reference).norm().item(),late_scores=old,omission_scores=ref,losses=losses)
    print('undo',seed,len(a),len(comp),err,(late-reference).norm().item())
if __name__=='__main__':
    for seed in seeds:
        reversibility(seed)
        for lr in [.005,.02]:
            lengths=shield(seed,lr,'guard')
            for arm in ['matched','replay','ewc','ogd','plain']:shield(seed,lr,arm,lengths)
