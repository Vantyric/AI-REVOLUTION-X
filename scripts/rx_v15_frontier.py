"""Shared frontier, hidden symbolic transitions and learned arithmetic factorization."""
from rx_v15_common import *
from rx_v12_cpu import nn,torch,seedall,tally
from concurrent.futures import ThreadPoolExecutor
def graph(seed):
    job=Run(f'frontier-{seed}','dynamic-search',seed);rng=np.random.default_rng(seed)
    rows=[]
    def moves(z):
        return np.roll(z,1,0)|np.roll(z,-1,0)|np.roll(z,1,1)|np.roll(z,-1,1)
    def solve(grid,ex,n):
        x=np.zeros_like(grid);x[1,1]=True;seen=x.copy();steps=0
        while x.any() and not x[-2,-2]:
            if n:
                blobs=np.split(x,n);jobs=[]
                for i,a in enumerate(blobs):
                    z=np.vstack([blobs[i-1][-1:],a,blobs[(i+1)%n][:1]])
                    jobs.append(ex.submit(moves,z))
                candidates=np.vstack([v.result()[1:-1] for v in jobs])
            else:candidates=moves(x)
            x=candidates&grid&~seen;seen|=x;steps+=1
        return steps if x.any() else -1,int(seen.sum())
    with ThreadPoolExecutor(4) as ex:
        for i in range(32):
            grid=rng.random((64,64))>.23;grid[[0,-1]]=grid[:,[0,-1]]=False;grid[1,1]=grid[-2,-2]=True
            if i%4==0:grid[32]=False
            for n in [0,2,4]:
                t=clock();d,count=solve(grid,ex,n);duration=clock()-t
                if not n:target=(d,count)
                assert target==(d,count)
                rows.append(dict(i=i,n=n,length=d,count=count,seconds=duration))
    job.finish(rows=rows)
class Factors(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        if kind=='mlp':self.net=nn.Sequential(nn.Linear(2,48),nn.Tanh(),nn.Linear(48,1))
        else:
            self.a=nn.Linear(2,6);self.b=nn.Linear(2,6);self.c=nn.Linear(6,1)
    def forward(self,x):
        return self.net(x).flatten() if self.kind=='mlp' else self.c(self.a(x)*self.b(x)).flatten()
def learn(seed):
    job=Run(f'factors-{seed}','operators',seed)
    seedall(seed);X=torch.cartesian_prod(torch.arange(-6,7),torch.arange(-6,7)).float()
    T=torch.cartesian_prod(torch.arange(7,27),torch.arange(7,27)).float()
    def Y(z):
        a,b=z.T
        return [a+b,a-b,a*b,a**2-b*2,(a-b)**2,torch.maximum(a,b),a+b+torch.where(a>10,b,0)]
    stats=[]
    for idx,(y,v) in enumerate(zip(Y(X),Y(T))):
        for kind in ('mlp','factor'):
            t=clock();m=Factors(kind);opt=torch.optim.Adam(m.parameters(),lr=.025)
            scale=y.std()
            for i in range(600):
                loss=((m(X/6)-y/scale)**2).mean()
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                hits=int(((m(T/6)*scale).round()==v).sum())
                train=int(((m(X/6)*scale).round()==y).sum())
            torch.save(dict(m=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),scale=scale),job.path/f'{idx}-{kind}.pt')
            stats.append(dict(idx=idx,kind=kind,hits=hits,train=train,loss=float(loss.detach()),parameters=tally(m),time=clock()-t))
    job.finish(rows=stats)
def hidden(seed):
    job=Run(f'hidden-{seed}','symbolic',seed);seedall(seed)
    # Hidden colors indexed by random noncommuting permutations. Same word can map to two colors.
    p=torch.stack([torch.randperm(5) for i in range(4)])
    def data(n,d):
        z=torch.randint(0,5,(n,));a=torch.randint(0,4,(n,d));states=[z]
        for t in a.T:states.append(p[t,states[-1]])
        return a,torch.stack(states,1)
    x,y=data(256,5);X,Y=data(768,13)
    stats=[]
    for supervision in ('final','partial','full'):
        seedall(seed);m=nn.Parameter(torch.randn((4,5,5))*.01)
        opt=torch.optim.Adam([m],lr=.09)
        def decode(x,y):
            a=torch.nn.functional.one_hot(y[:,0],5).float();out=[]
            mat=m.softmax(-1)
            for w in x.T:
                a=torch.bmm(a[:,None],mat[w]).squeeze(1);out.append(a)
            return torch.stack(out,1)
        for _ in range(240):
            z=decode(x,y);nll=-torch.log(torch.gather(z,2,y[:,1:,None]).squeeze(-1)+1e-8)
            loss={'final':nll[:,-1],'partial':nll[:,[1,4]],'full':nll}[supervision].mean()
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            hits=int((decode(X,Y)[:,-1].argmax(1)==Y[:,-1]).sum())
            alt=Y.clone();alt[:,0]=torch.where(alt[:,0]==4,0,alt[:,0])
            alias=int((decode(X,alt)[:,-1].argmax(1)==Y[:,-1]).sum())
        torch.save(dict(m=m.detach(),opt=opt.state_dict(),rng=torch.get_rng_state(),truth=p),job.path/(supervision+'.pt'))
        stats.append(dict(arm=supervision,hits=hits,ambiguous=alias,loss=float(loss.detach())))
    job.finish(rows=stats)
if __name__=='__main__':
    for s in seeds:
        for fn in (hidden,graph,learn):fn(s)
