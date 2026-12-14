"""Strict cross-composition probe. Two independent split barriers, no answer hint.
Task and selector fields are typed. Train six language/domain pairs. Test three unseen pairs.
"""
from rx_v13_transfer import *
def split(seed,n,test):
    rng=np.random.default_rng(seed)
    inputs=[];labels=[]
    for i in range(n):
        lang=i%3;topic=lang if test else (lang+1+i//3%2)%3
        x,z,sel,h=rng.integers(4,size=4).tolist()
        y=((0 if test else 1)-x)%4
        changed=bool(rng.integers(2));mask=i%11==0;step=3 if test else 1
        xx=(x+step*int(changed==(sel%2==0)))%4
        yy=(y+step*int(changed!=(sel%2==0)))%4
        def make(a,b,hint):
            assert (a+b)%4 in ((0,3) if test else (1,2))
            if mask:
                if sel%2==0:a=4
                else:b=4
            value=a if sel%2==0 else b
            gold=4 if mask else [(value+z)%4,(value-z)%4,max(value,z)][topic]
            return [a,b,z,hint,4*lang+sel,topic],gold
        (u,a),(v,b)=make(x,y,h),make(xx,yy,int(rng.integers(4)))
        inputs.append([u,v]);labels.append([a,b])
    return torch.tensor(inputs),torch.tensor(labels)
class Model(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        if arm=='flat':self.m=nn.Sequential(nn.Linear(33,48),nn.SiLU(),nn.Linear(48,5))
        else:
            self.select=nn.Embedding(12,3)
            self.op=nn.Parameter(torch.zeros(3 if arm=='shared' else 36,5,4,5))
    def forward(self,x):
        a,b,z,h,k,t=x.T
        if self.arm=='flat':return self.m(torch.cat([oh(a,5),oh(b,5),oh(z,4),oh(h,4),oh(k,12),oh(t,3)],1))
        p=(self.select(k).softmax(-1)[:,:,None]*oh(torch.stack([a,b,h],1),5)).sum(1)
        table=self.op[t if self.arm=='shared' else 3*k+t,:,z]
        return torch.bmm(p[:,None],table).squeeze(1)
def run(seed,arm):
    seedall(seed)
    x,y=split(seed,1536,False);a,b=split(seed+51,2304,True)
    assert not set(map(tuple,x.reshape(-1,6).tolist())).intersection(map(tuple,a.reshape(-1,6).tolist()))
    m=Model(arm);init=flat(m);plan=torch.randint(len(x),(640,48))
    exp=Run(f'cross-{arm}-{seed}','ODL',seed,steps=640,params=tally(m),lr=.02,batch_pairs=48,data=digest(x,y,a,b,plan))
    opt=torch.optim.AdamW(m.parameters(),lr=.02)
    np.savez(exp.path/'corpus.npz',x=x.numpy(),y=y.numpy(),a=a.numpy(),b=b.numpy())
    for j,i in enumerate(plan,1):
        loss=F.cross_entropy(m(x[i].reshape(-1,6)),y[i].flatten())
        opt.zero_grad();loss.backward();opt.step()
        log(exp.path/'steps.jsonl',dict(step=j,loss=loss.item()))
        if j%320==0:torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),plan=plan),exp.path/f'{j}.pt')
    with torch.no_grad():
        scores={};bits={}
        for mode,u,v in [('seen',x,y),('cross',a,b)]:
            tic=clock();good=(m(u.reshape(-1,6)).argmax(1).reshape(-1,2)==v).all(1)
            scores[mode]=dict(hits=int(good.sum()),n=len(good),seconds=clock()-tic)
            bits[mode]=good.int().tolist()
    save(exp.path/'bits.json',bits)
    exp.finish(scores=scores,delta=float((flat(m)-init).norm()))
    print(exp.path.name,tally(m),[v['hits'] for v in scores.values()])
if __name__=='__main__':
    for seed in (1621,1627,1637):
        for arm in ('flat','shared','separate'):run(seed,arm)
