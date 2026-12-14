"""Bounded arithmetic learner. A separate conditional linear operator learned by recursive least squares."""
from rx_v14_evolve import *
class Branch(Skill):
    def forward(self,x):
        return torch.where(x[:,2]>0,self.extra(x[:,:2]).squeeze(1),self.core(x).squeeze(1))
def acquire(seed,root,limit=20):
    tic=clock();limits();seedall(seed)
    parent=P/f'evolve-{seed}'/'parent.pt'
    expected=read(P/'parents.json')[str(seed)]
    if sha(parent)!=expected:raise ValueError('parent mismatch')
    base=Skill();base.load_state_dict(torch.load(parent,map_location='cpu',weights_only=True)['model'])
    tr,val,dev=data(seed);x,y=tr
    original=grade(base,dev);raw={'frozen':original}
    report={'frozen':dict(hits=list(map(sum,original)),n=len(dev[0][0]))}
    g=torch.Generator().manual_seed(seed+9);pool=torch.randperm(640,generator=g)[:192]
    schedule=pool.clone()
    for name in ['adam','random','active']:
        m=Branch();m.load_state_dict(base.state_dict());m.core.requires_grad_(False)
        m.extra.load_state_dict(base.extra.state_dict());init=flat(m)
        opt=torch.optim.AdamW(m.extra.parameters(),lr=.08,weight_decay=0.)
        cov=torch.eye(3,dtype=torch.float64)*10000;w=torch.zeros(3,dtype=torch.float64)
        unseen=pool.tolist();trajectory=[];steps=[];first=None;start=clock()
        for j in range(24):
            if clock()-tic>limit:raise TimeoutError()
            z=torch.cat([x[1,unseen,:2].double(),torch.ones(len(unseen),1)],1)
            i=int((z@cov*z).sum(1).argmax()) if name=='active' else 0
            idx=unseen.pop(i);a=z[i];b=y[1,idx];assert abs(float(b-a[:2].sum()))<1e-7
            err=float(m(x[1,idx:idx+1]).item()-b)
            if name=='adam':
                loss=(m(x[1,idx:idx+1])-b).square().mean()
                opt.zero_grad();loss.backward();opt.step()
            else:
                gain=(cov@a)/(1+a@cov@a);w+=gain*(b-w@a);cov-=torch.outer(gain,a@cov)
                with torch.no_grad():m.extra.weight.copy_(w[:2][None]);m.extra.bias.copy_(w[-1:])
            steps.append([idx,err**2])
            if j in [0,1,2,3,7,15,23]:
                v=list(map(sum,grade(m,val)));elapsed=clock()-start
                if first is None and v[1]>=122:first=[j+1,elapsed]
                trajectory.append([j+1,*v,elapsed])
                torch.save(dict(weights=m.state_dict(),optimizer=opt.state_dict() if name=='adam' else dict(cov=cov,w=w),
                     rng=torch.get_rng_state(),remaining=unseen,steps=steps),root/f'{name}-{j+1}.pt')
        raw[name]=grade(m,dev);hits=list(map(sum,raw[name]))
        assert raw[name][0]==original[0]
        report[name]=dict(n=256,hits=hits,first95=first,curve=trajectory,delta=float((flat(m)-init).norm()),trainable=3,seconds=clock()-start)
    save(root/'bits.json',raw)
    result=dict(name=root.name,seed=seed,arms=report,approved=False,seconds=clock()-tic,peak=limits()['peak'],parent_hash=expected)
    save(root/'result.json',result)
    return result
def cycle():
    root=P/'interactive';root.mkdir(exist_ok=True)
    dest=root/f'local-{time.time_ns()}';dest.mkdir()
    r=acquire(2321,dest)
    return dict(scores={k:v['hits'] for k,v in r['arms'].items()},delta=r['arms']['active']['delta'],seconds=r['seconds'],path=str(dest),approved=False)
if __name__=='__main__':
    seeds=[2309,2311,2321]
    save(P/'parents.json',{str(s):sha(P/f'evolve-{s}'/'parent.pt') for s in seeds})
    for s in seeds:
        folder=P/f'local-{s}';folder.mkdir()
        r=acquire(s,folder)
        print(s,{k:(v['hits'],v.get('first95')) for k,v in r['arms'].items()})
