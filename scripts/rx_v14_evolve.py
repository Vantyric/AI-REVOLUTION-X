"""Bounded offline learning: one fixed arithmetic skill, no user data, unapproved candidates only."""
from rx_v14_common import *
from rx_v12_cpu import torch,nn,F,seedall,flat,tally
import copy,io,zlib
class Skill(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=nn.Sequential(nn.Linear(4,24),nn.Tanh(),nn.Linear(24,1))
        self.extra=nn.Linear(2,1)
        nn.init.zeros_(self.extra.weight);nn.init.zeros_(self.extra.bias)
    def forward(self,x):return self.core(x).squeeze(1)+x[:,2]*self.extra(x[:,:2]).squeeze(1)
def data(seed):
    # Independent old subtraction and target addition. No pair occurs across partitions.
    g=np.random.default_rng(seed)
    v=g.permutation(1024)
    def part(ids):
        a,b=ids//32,ids%32
        pos=np.stack([a,b],1)/32
        old=np.stack([a,b],1)/32
        y=np.stack([a-b,a+b])
        assert all(int(u)==sum((int(i),int(j))) and int(t)==int(i)-int(j) for i,j,u,t in zip(a,b,y[1],y[0]))
        x=np.stack([np.c_[old,np.zeros(len(ids)),np.ones(len(ids))],np.c_[pos,np.ones(len(ids)),np.zeros(len(ids))]])
        return torch.tensor(x).float(),torch.tensor(y).float()/32
    return part(v[:640]),part(v[640:768]),part(v[768:])
def install(m,w):
    with torch.no_grad():
        for p in m.parameters():
            n=p.numel();p.copy_(w[:n].view_as(p));w=w[n:]
@torch.no_grad()
def grade(m,part):
    x,y=part;return [((m(a)*32).round()==b*32).int().tolist() for a,b in zip(x,y)]
def snap(m,opt):
    f=io.BytesIO();torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state()),f);return f.getvalue()
def fit(seed,root,arms,limit=75):
    tic=clock();seedall(seed);tr,probe,te=data(seed);x,y=tr
    base=Skill();opt=torch.optim.AdamW(base.core.parameters(),lr=.012,weight_decay=0.)
    for _ in range(400):
        loss=F.mse_loss(base(x[0]),y[0]);opt.zero_grad();loss.backward();opt.step()
    frozen=flat(base);old=grade(base,te)
    torch.save(dict(model=base.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state()),root/'parent.pt')
    result={'frozen':dict(hits=list(map(sum,old)),n=256,delta=0.)}
    raw={'frozen':old};gen=torch.Generator().manual_seed(seed+1)
    pool=torch.randperm(640,generator=gen)[:192]
    orders=torch.stack([pool[torch.randperm(192,generator=gen)] for i in range(16)])
    np.savez(root/'data.npz',x=x,y=y,orders=orders,probe=probe[0],dev=te[0])
    norms=[]
    for arm in arms:
        start=clock();m=copy.deepcopy(base);seedall(seed+20)
        modular=arm in ['random','easy','balanced','utility']
        if modular:m.core.requires_grad_(False)
        else:m.extra.requires_grad_(False)
        params=[p for p in m.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(params,lr=.035 if modular else .006,weight_decay=0.)
        plan=[];first=None;curve=[];prev=0;steps=[];sel=0;changes=[];accepted=0
        for epoch,o in enumerate(orders):
            if clock()-tic>limit:raise RuntimeError('cycle time limit')
            limits();t=clock()
            with torch.no_grad():
                residual=(m(x[1,o])-y[1,o]).abs()
                if arm=='easy':o=o[y[1,o].argsort()]
                if arm=='balanced':o=o[y[1,o].argsort().reshape(32,6).T.flatten()]
                if arm=='utility':
                    # Obtain the predicted error of the current student, prioritize extremes, interleave strata.
                    o=o[(residual*(1+x[1,o,:2].norm(dim=1))).argsort(descending=True).reshape(32,6).T.flatten()]
            sel+=clock()-t
            for ids in o.reshape(-1,32):
                i=len(steps);before=flat(m);plan.append(ids)
                if i==8:pre=snap(m,opt)
                protected=F.mse_loss(m(x[0,:96]),y[0,:96])
                g=torch.cat([z.flatten() for z in torch.autograd.grad(protected,params)])
                loss=F.mse_loss(m(x[1,ids]),y[1,ids])
                if arm=='replay':loss=(loss+F.mse_loss(m(x[0,ids]),y[0,ids]))/2
                if arm=='ewc':
                    w=torch.cat([p.flatten() for p in params])
                    if i==0:importance=g.square()/g.square().mean().clamp_min(1e-12)
                    loss=loss+.12*((w-frozen[:len(w)]).square()*importance).sum()
                opt.zero_grad();loss.backward();opt.step()
                delta=flat(m)-before
                if arm=='ogd':
                    v=delta[:len(g)];v-=g*(v@g)/g.square().sum().clamp_min(1e-12)
                    install(m,before+delta)
                if arm=='guard':
                    # Smooth functional trust region around the original protected predictions.
                    with torch.no_grad():
                        choices=[]
                        for scale in [1.,.5,.2,.05,0.]:
                            install(m,before+scale*delta)
                            risk=(m(x[0,:96])-base(x[0,:96])).square().mean()
                            utility=F.mse_loss(m(x[1,ids]),y[1,ids])+5*risk
                            choices.append((float(utility),-scale))
                        c=-min(choices)[1];install(m,before+delta*c);accepted+=int(c!=1.)
                        norms.append(float((flat(m)-before).norm()))
                if arm=='matched':
                    install(m,before+delta*(norms[i]/max(float(delta.norm()),1e-9)))
                steps.append([i+1,loss.item(),float(delta.norm()),float((flat(m)-before).norm())])
                if i==8:post=snap(m,opt);move=flat(m)-before
            bits=grade(m,probe)
            if first is None and sum(bits[1])>=.95*128:first=[len(steps),len(steps)*32,clock()-start]
            curve.append([len(steps),*map(sum,bits),clock()-start])
        elapsed=clock()-start;raw[arm]=grade(m,te)
        torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),plan=torch.stack(plan),steps=steps),root/f'{arm}.pt')
        result[arm]=dict(hits=list(map(sum,raw[arm])),n=256,delta=float((flat(m)-frozen).norm()),curve=curve,first95=first,train_s=elapsed,selection_s=sel,
            updates=len(steps),visits=32*len(steps),lr=opt.param_groups[0]['lr'],params=tally(m),trainable=sum(p.numel() for p in params),interventions=accepted)
        if arm=='utility':
            # Replay after a delayed omission using the original schedule. Store a compressed update.
            n=max(len(pre),len(post));z=zlib.compress(bytes(a^b for a,b in zip(pre.ljust(n,b'\0'),post.ljust(n,b'\0'))))
            (root/'after.pt').write_bytes(post);(root/'history.z').write_bytes(z)
            rec=bytes(a^b for a,b in zip(zlib.decompress(z),post.ljust(n,b'\0')))[:len(pre)]
            assert rec==pre
            end=flat(m);m2=copy.deepcopy(m);st=torch.load(io.BytesIO(rec),weights_only=True)
            m2.load_state_dict(st['model']);o2=torch.optim.AdamW(m2.extra.parameters());o2.load_state_dict(st['opt'])
            torch.set_rng_state(st['rng'])
            for idx in plan[9:]:
                l=F.mse_loss(m2(x[1,idx]),y[1,idx]);o2.zero_grad();l.backward();o2.step()
            result[arm].update(rollback=dict(pre=len(pre),post=len(post),xor=len(z)+8,exact=pre==rec,late_l2=float((end-move-flat(m2)).norm())))
    save(root/'bits.json',raw)
    report=dict(seed=seed,base_hash=digest(frozen),data=digest(x,y,orders),arms=result,decision='research-only',approved=False,seconds=clock()-tic,peak=limits()['peak'])
    save(root/'result.json',report)
    return report
def cycle():
    # One action, one cycle, fixed seed. Process call site cannot pass user code, step counts or paths.
    root=P/'interactive';root.mkdir(exist_ok=True)
    folder=root/f'cycle-{time.time_ns()}';folder.mkdir()
    r=fit(2321,folder,['random','utility'],limit=20)
    return dict(path=str(folder),scores={k:v['hits'] for k,v in r['arms'].items()},delta=r['arms']['utility']['delta'],seconds=r['seconds'],approved=False)
if __name__=='__main__':
    for seed in [2309,2311,2321]:
        folder=P/f'evolve-{seed}';folder.mkdir()
        r=fit(seed,folder,['plain','guard','matched','replay','ewc','ogd','random','easy','balanced','utility'])
        print(seed,{k:v['hits'] for k,v in r['arms'].items()})
