"""Learned recurrent propagation and a calibrated expected-utility stopping rule."""
from rx_v12_cpu import *
def data(n,seed):
    g=torch.Generator().manual_seed(seed)
    # Copy a categorical symbol across a random directed chain, all other nodes self-loop.
    orig=torch.randint(4,(n,),generator=g)
    order=torch.rand(n,9,generator=g).argsort(1)
    hops=torch.arange(n)%8+1
    par=torch.arange(9).repeat(n,1)
    par.scatter_(1,order[:,1:],order[:,:-1])
    x=torch.zeros(n,9,5);x[:,:,4]=1;x[torch.arange(n),order[:,0]]=oh(orig,5)
    return x,par,order,hops,orig
class Net(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        if mode=='cell':self.f=nn.Sequential(nn.Linear(10,48),nn.Tanh(),nn.Linear(48,5))
        elif mode=='fixed':self.f=nn.ModuleList([nn.Sequential(nn.Linear(10,6),nn.Tanh(),nn.Linear(6,5)) for i in range(8)])
        elif mode=='gru':self.f=nn.GRUCell(5,5);self.out=nn.Sequential(nn.Linear(5,48),nn.Tanh(),nn.Linear(48,5))
        else:
            self.e=nn.Linear(5,8);self.f=nn.TransformerEncoderLayer(8,2,20,dropout=0.,batch_first=True);self.out=nn.Linear(8,5)
    def forward(self,x,par):
        b=x.size(0);ans=[]
        for i in range(8):
            prev=x.gather(1,par[:,:,None].expand(-1,-1,5))
            if self.mode=='gru':z=self.out(self.f(prev.flatten(0,1),x.flatten(0,1))).view(b,9,5)
            elif self.mode=='transformer':
                z=self.out(self.f(self.e(torch.stack([x,prev],2).reshape(-1,2,5)))[:,0]).view(b,9,5)
            else:z=(self.f[i] if self.mode=='fixed' else self.f)(torch.cat([x,prev],2))
            ans.append(z);x=z.softmax(-1)
        return torch.stack(ans,1)
def extract_query(m,s):
    x,par,order,hops,y=s
    with torch.no_grad():
        z=m(x,par)[torch.arange(len(x)),:,order[torch.arange(len(x)),hops]]
        p=z.softmax(-1)
        correct=(p[:,:,:4].argmax(-1)==y[:,None])
        change=(p-torch.cat([x[torch.arange(len(x)),order[torch.arange(len(x)),hops]][:,None],p[:,:-1]],1)).abs().sum(2)
        features=torch.stack([p[:,:,:4].amax(-1),p[:,:,4],change,torch.arange(8).expand(len(x),8)/8],2)
        return correct,features,hops
def run(arm,seed):
    seedall(seed)
    tr=data(2048,seed);cal=data(512,seed+1000);test=data(1024,seed+2000)
    m=Net(arm);ctx=begin(f'elastic-{arm}-{seed}',seed,m,.01,digest(*tr,*cal,*test),180)
    for i in range(180):
        idx=torch.randint(2048,(32,));x,par,order,hops,y=[t[idx] for t in tr]
        z=m(x,par)
        labels=torch.where(order.argsort(1)[:,None,:]<=torch.arange(1,9)[None,:,None],y[:,None,None],4)
        tick(ctx,F.cross_entropy(z.reshape(-1,5),labels.flatten()),i+1)
    m.eval()
    cc,feat,_=extract_query(m,cal)
    # Value of continuing toward the max horizon, learned on unseen calibration chains.
    target=(cc[:,-1:].float()-cc.float())-.025*torch.arange(7,-1,-1)
    w=torch.linalg.lstsq(torch.cat([feat,torch.ones_like(feat[:,:,:1])],2).view(-1,5),target.flatten()).solution
    correct,f,h=extract_query(m,test);score=f@w[:4]+w[4]
    def stop(k):
        k[:,-1]=True
        return k.int().argmax(1)
    policies={str(i):torch.full_like(h,i-1) for i in (1,2,4,8)}
    policies.update(confidence=stop(f[:,:,0]>.9),learned=stop(score<=0),stability=stop(f[:,:,2]<.03))
    raw={};summary={}
    for k,q in policies.items():
        g=correct[torch.arange(len(q)),q]
        raw[k]=dict(depth=(q+1).tolist(),success=g.int().tolist())
        summary[k]=dict(accuracy=ok(g),depth=1+float(q.float().mean()),by_hop=[ok(g[h==j]) for j in range(1,9)])
    save(ctx[2]/'policies.json',dict(weights=w.tolist(),actions=raw))
    r=finish(ctx,dict(policies=summary,symbols=180*32*9*8))
    print(arm,seed,r['params'],{k:(round(v['accuracy'],3),round(v['depth'],2)) for k,v in summary.items()},flush=True)
if __name__=='__main__':
    for seed in fit_seeds()[:2]:
        for arm in sys.argv[1:]:run(arm,seed)
