"""Causal transfer, asymmetric missing information and non-numerical latent states."""
from rx_v14_genesis import *
def transition(seed,arm):
    seedall(seed);g=torch.Generator().manual_seed(seed)
    # States of a six-room warehouse with doors. Colors alias different rooms.
    links=torch.randint(6,(6,5),generator=g);links[:,0]=(torch.arange(6)+1)%6
    def data(n,d):
        x=torch.randint(5,(n,d),generator=g);s=torch.zeros(n,dtype=torch.long);cur=[]
        for col in x.T:s=links[s,col];cur.append(s)
        states=torch.stack(cur,1);return x,states,states%3
    x,y,z=data(1800,8);a,b,c=data(384,48)
    m=nn.Sequential(nn.Linear(11,40),nn.Tanh(),nn.Linear(40,9));opt=torch.optim.AdamW(m.parameters(),lr=.016)
    init=flat(m);plan=torch.randint(len(x),(720,64),generator=g)
    exp=Run(f'state-{arm}-{seed}','CORE',seed,arm=arm,params=tally(m),data=digest(x,y,z,a,b,c),steps=720)
    def forward(u,mode):
        s=oh(torch.zeros(len(u),dtype=torch.long),6);out=[]
        for i,col in enumerate(u.T):
            v=m(torch.cat([s,oh(col,5)],1));out.append(v);s=v[:,:6].softmax(1)
            if mode=='hard' or mode=='mixed' and i%4==3:s=oh(s.argmax(-1),6)
        return torch.stack(out,1)
    for j,idx in enumerate(plan,1):
        pred=forward(x[idx],'soft');loss=F.cross_entropy(pred[:,:,6:].reshape(-1,3),z[idx].flatten())
        if arm!='io':
            k=1 if arm=='full' else 4
            loss=loss+F.cross_entropy(pred[:,k-1::k,:6].reshape(-1,6),y[idx,k-1::k].flatten())
        opt.zero_grad();loss.backward();opt.step()
        log(exp.path/'steps.jsonl',dict(step=j,loss=loss.item()))
    torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),plan=plan,links=links),exp.path/'720.pt')
    with torch.no_grad():
        scores={}
        for md in ['soft','hard','mixed']:
            hits=forward(a,md)[:,:,6:].argmax(-1)==c
            scores[md]=dict(hits=int(hits.all(1).sum()),n=len(c),digit=float(hits.float().mean()))
    exp.finish(scores=scores,delta=float((flat(m)-init).norm()))
def modality(seed,arm):
    seedall(seed);g=torch.Generator().manual_seed(seed)
    # Each concept has four distinct renderings. Transfer via a shared classifier and aligned auxiliary pairs.
    eye=torch.eye(8);masks=torch.tensor([[float(bin((k+1)*(j+3)).count('1')%2) for j in range(16)] for k in range(8)])
    symbols=torch.randn(8,16,generator=g)
    layers=[F.pad(eye,(0,8)),torch.cat([eye,eye],1),symbols,masks]
    def data(n,t):
        u=torch.randint(8,(n,),generator=g)
        return layers[t][u]+.13*torch.randn(n,16,generator=g),u
    src=[data(768,i) for i in range(3)];img=data(48,3);test=data(768,3)
    net=nn.Sequential(nn.Linear(16,48),nn.SiLU(),nn.Linear(48,8));opt=torch.optim.AdamW(net.parameters(),lr=.01)
    exp=Run(f'pixel-{arm}-{seed}','CORE',seed,arm=arm,params=tally(net),steps=320,data=digest(*[x for a in src+[img,test] for x in a]))
    init=flat(net);curve=[];cost=0
    for j in range(320):
        i=j%3
        use=(arm=='scratch' or (arm=='transfer' and j>=240) or (arm=='joint' and j%4==3))
        a,b=img if use else src[i]
        ix=torch.randint(len(a),(32,),generator=g);cost+=32*int(use)
        loss=F.cross_entropy(net(a[ix]),b[ix]);opt.zero_grad();loss.backward();opt.step()
        log(exp.path/'steps.jsonl',dict(step=j+1,loss=loss.item()))
        if (j+1)%40==0:curve.append([j+1,cost,int((net(test[0]).argmax(1)==test[1]).sum())])
    torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),rng=g.get_state(),masks=masks),exp.path/'320.pt')
    exp.finish(curve=curve,hits=curve[-1][-1],n=768,delta=float((flat(net)-init).norm()))
def causal(seed,arm):
    seedall(seed);rg=np.random.default_rng(seed)
    def samples(n,shift):
        # A bag is incomplete if it lacks the selected source. No explicit missingness token.
        out=[];target=[];stable=[]
        for j in range(n):
            k=int(rg.integers(3));slots=rg.choice(3,2,replace=False);values=rg.integers(4,size=3)
            other=rg.integers(4);pair=[];labels=[];flip=j%2
            for change in [False,True]:
                v=values.copy();dest=k if flip else (k+1)%3
                if change:v[dest]=(v[dest]+(3 if shift else 1))%4
                y=(v[k]+other)%4 if k in slots else 4
                hint=y if not shift and arm=='biased' and rg.random()<.95 and y!=4 else rg.integers(4)
                row=np.zeros(23);row[slots*4+v[slots]]=1;row[12+k]=1;row[15+other]=1;row[19+hint]=1
                pair.append(row);labels.append(y)
            out.append(pair);target.append(labels);stable.append(flip)
        return torch.tensor(np.stack(out)).float(),torch.tensor(target),torch.tensor(stable)
    x,y,v=samples(3000,False);a,b,f=samples(1500,True)
    m=nn.Sequential(nn.Linear(23,96),nn.SiLU(),nn.Linear(96,5));init=flat(m)
    opt=torch.optim.AdamW(m.parameters(),lr=.014);idx=torch.randint(len(x),(440,96))
    exp=Run(f'causal-{arm}-{seed}','CORE',seed,params=tally(m),steps=440,data=digest(x,y,a,b))
    for j,i in enumerate(idx,1):
        p=m(x[i]);loss=F.cross_entropy(p.flatten(0,1),y[i].flatten())
        if arm=='relation':
            dist=p[:,0].softmax(-1);k=(torch.arange(4)[None]-v[i,None])%4
            goal=torch.cat([dist[:,:4].gather(1,k),dist[:,4:]],1)
            loss=loss+.3*(p[:,1].softmax(-1)-goal).square().sum(1).mean()
        opt.zero_grad();loss.backward();opt.step();log(exp.path/'steps.jsonl',dict(step=j,loss=loss.item()))
    torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),plan=idx),exp.path/'440.pt')
    good=(m(a).argmax(-1)==b).all(1);unknown=b[:,0]==4
    save(exp.path/'bits.json',good.int().tolist())
    exp.finish(hits=int(good.sum()),n=len(b),missing=int(good[unknown].sum()),missing_n=int(unknown.sum()),delta=float((flat(m)-init).norm()))
if __name__=='__main__':
    for s in (2473,2477,2503):
        for arm in ['io','partial','full']:transition(s,arm)
        for arm in ['scratch','transfer','joint','source']:modality(s,arm)
        for arm in ['biased','diverse','relation']:causal(s,arm)
        print(s,'done')
