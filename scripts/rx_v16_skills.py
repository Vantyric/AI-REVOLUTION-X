"""Sequential GENESIS skill block. Separate old trunk and explicit candidate trials."""
from rx_v16_common import *
from rx_v12_cpu import torch,nn,F,seedall,tally
SKILLS=['greater','below','sum','gap','close','same','disk','corner','offset','band','half','outside','twice','near','product','hinge']
NAMES=['الأكبر','الأصغر','المجموع','الفارق','قريب','نفس الجهة','الدائرة','الزاوية','الإزاحة','الشريط','النصف','الخارج','الضعف','الجوار','الضرب','المنعطف']
LIVE=['twice','near','product','hinge']
def target(x):
    a,b=x.T
    return torch.stack([a>b,a<.4,a+b>1,a-b>.25,(a-b).abs()<.2,(a-.5)*(b-.5)>0,
       a*a+b*b<.65,(a>.6)&(b>.5),a+b*.2>.58,(a+b-.8).abs()<.3,a>b/2,a*a+b*b>.8,
       a>2*b,(a-b).abs()<.32,a*b>.18,a+b*.5>.7],1).float()
def grid(seed,n):
    g=torch.Generator().manual_seed(seed)
    x=torch.rand((n,2),generator=g)
    return x,target(x)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(2,48),nn.Tanh(),nn.Linear(48,48),nn.Tanh())
        self.top=nn.Linear(48,16)
    def forward(self,x):return self.top(self.body(x))
def assess(m,x,y):
    with torch.no_grad():return ((m(x)>0)==y.bool()).sum(0).tolist()
def joint(seed):
    seedall(seed);job=Run(f'shared-{seed}','parent',seed)
    m=Net();x,y=grid(seed,1024);test,labels=grid(seed+50,512)
    before=assess(m,test,labels);opt=torch.optim.AdamW(m.parameters(),lr=.02)
    for i in range(500):
        idx=torch.randint(len(x),(128,));loss=F.binary_cross_entropy_with_logits(m(x[idx])[:,:12],y[idx,:12])
        opt.zero_grad();loss.backward();opt.step()
    torch.save(dict(weights=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),seed=seed,x=x,y=y[:,:12]),job.path/'parent.pt')
    job.finish(before=before,after=assess(m,test,labels),steps=500,params=tally(m),digest=sha(job.path/'parent.pt'))
def acquire(skill,seed,dest,parent_seed=1601,expected=None):
    if skill not in LIVE:raise ValueError()
    t=clock();k=SKILLS.index(skill);p=P/f'shared-{parent_seed}/parent.pt'
    digest0=sha(p)
    if digest0!=(expected or read(p.parent/'result.json')['digest']):raise ValueError()
    dest=Path(dest);dest.mkdir(mode=0o700)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        old=Net();old.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['weights'])
        x,y=grid(seed,1024);test,labels=grid(seed+101,512)
        before=assess(old,test,labels)
        z=old.body(x).detach()
        head=nn.Linear(z.shape[1],1)
        opt=torch.optim.AdamW(head.parameters(),lr=.08,weight_decay=.001)
        for j in range(240):
            if j%30==0:
                limits()
                if clock()-t>15:raise TimeoutError()
            idx=torch.randint(len(x),(128,));loss=F.binary_cross_entropy_with_logits(head(z[idx]).flatten(),y[idx,k])
            opt.zero_grad();loss.backward();opt.step()
        original=old(test).detach()
        with torch.no_grad():
            old.top.weight[k]=head.weight[0];old.top.bias[k]=head.bias[0]
        after=assess(old,test,labels)
        stable=bool(torch.equal(original[:,:12],old(test)[:,:12]))
        torch.save(dict(weights=old.state_dict(),head=head.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),
            seed=seed,goal=skill,x=x,y=y[:,k],parent=digest0),dest/'candidate.pt')
        res=dict(skill=skill,seed=seed,steps=240,n=512,before=before[k],after=after[k],old_before=before[:12],old_after=after[:12],stable=stable,
             available=bool(stable and after[k]>=487 and after[k]>before[k]),approved=False,seconds=clock()-t,hash=sha(dest/'candidate.pt'))
        save(dest/'result.json',res);return res
def try_candidate(path,expected,a,b):
    path=Path(path);res=read(path/'result.json')
    if not res['available'] or not 0<=a<=100 or not 0<=b<=100 or sha(path/'candidate.pt')!=expected:raise ValueError()
    obj=torch.load(path/'candidate.pt',weights_only=True,map_location='cpu')
    m=Net();m.load_state_dict(obj['weights']);k=SKILLS.index(obj['goal'])
    x=torch.tensor([[a/100,b/100]]);p=float(torch.sigmoid(m(x)[0,k].detach()))
    return dict(skill=obj['goal'],prob=p,pred=int(p>.5),reference=int(target(x)[0,k]))
def lifelong(s,method):
    seedall(s);job=Run(f'life-{method}-{s}','lifelong',s,method=method)
    x,y=grid(s,512);X,Y=grid(s+71,512);m=Net();hist=[];vis=[];anchor=[];gains=[];deltas=[]
    opt=torch.optim.SGD(m.parameters(),lr=.15,momentum=0.)
    fish=[torch.zeros_like(v)for v in m.parameters()]
    rls=[];modules=[]
    # Independent specialist controls fit from raw coordinates. RLS uses a learned nonlinear basis after skill zero.
    for k in range(16):
        t=clock();start=[v.detach().clone()for v in m.parameters()]
        if method=='isolated':
            m=Net();opt=torch.optim.SGD(m.parameters(),lr=.15)
        if method=='rls' and k:
            z=F.pad(m.body(x).detach(),(0,1),value=1.).double()
            pc=torch.eye(z.size(1),dtype=z.dtype)*1000;w=torch.zeros(z.size(1),dtype=z.dtype)
            for a,b in zip(z,2*y[:,k]-1):
                h=pc@a/(1+a@pc@a);w=w+h*(b-a@w);pc=pc-torch.outer(h,a@pc)
            rls.append((w,pc))
            with torch.no_grad():m.top.weight[k]=w[:-1].float();m.top.bias[k]=w[-1].float()
        else:
            for step in range(80):
                idx=torch.randint(len(x),(64,));z=m(x[idx])
                loss=F.binary_cross_entropy_with_logits(z[:,k],y[idx,k])
                if method=='replay' and k:loss=loss+F.binary_cross_entropy_with_logits(z[:,:k],y[idx,:k])
                if method in ('ewc','consolidate'):loss=loss+100*sum(((v-a).square()*b).sum() for v,a,b in zip(m.parameters(),start,fish))
                opt.zero_grad();loss.backward()
                if method in ('ogd','matched') and k:
                    # Orthogonalize the actual trunk gradient against an old anchor output tangent.
                    a=step%k;old=m(x[a:a+1])[0,a];trunk=list(m.body.parameters())
                    u=torch.cat([v.flatten()for v in torch.autograd.grad(old,trunk)])
                    g=torch.cat([v.grad.flatten() for v in trunk])
                    projected=g-u*(g@u)/(u@u+1e-9)
                    if method=='matched':projected=g*projected.norm()/(g.norm()+1e-9)
                    j=0
                    for v in trunk:v.grad.copy_(projected[j:j+v.numel()].reshape(v.shape));j+=v.numel()
                if method=='consolidate':nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            if method in ('ewc','consolidate'):
                for a,v in zip(fish,m.parameters()):a+=v.grad.square().detach()
        vis.append(clock()-t)
        if method=='isolated':
            modules.append(m.state_dict());row=(hist[-1] if hist else [])+[assess(m,X,Y)[k]]
        else:row=assess(m,X,Y)[:k+1]
        hist.append(row);deltas.append(float(sum((v.detach()-a).square().sum()for v,a in zip(m.parameters(),start)).sqrt()))
        limits()
    torch.save(dict(weights=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),fisher=fish,rls=rls,modules=modules,x=x,y=y),job.path/'state.pt')
    job.finish(method=method,hits=hist,latency=vis,delta=deltas,storage=(job.path/'state.pt').stat().st_size)
if __name__=='__main__':
    for s in seeds:
        if not (P/f'shared-{s}/result.json').exists():joint(s)
        for k in LIVE:
            dest=P/f'cycle-{s}-{k}'
            if not dest.exists():acquire(k,s+3000,dest,s)
        for name in ['plain','replay','consolidate','ogd','matched','rls','isolated']:
            if not (P/f'life-{name}-{s}').exists():lifelong(s,name)
        print(s,'done')
