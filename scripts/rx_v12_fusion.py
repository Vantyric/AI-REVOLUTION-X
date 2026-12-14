"""Implicit routing from noisy distributed signals. Held-out program order and depth."""
from rx_v12_cpu import *
K=6;D=8;W=12
ops=torch.tensor([[1,2,3,4,5,6,7,0],[7,0,1,2,3,4,5,6],[7,6,5,4,3,2,1,0],
                  [0,2,4,6,1,3,5,7],[1,0,3,2,5,4,7,6],[0,4,2,6,1,5,3,7]])
def programs(seed,n,l,train=False):
    rng=torch.Generator().manual_seed(seed)
    rand=lambda *sz:torch.randint(K,sz,generator=rng)
    choices=[rand(n)]
    for i in range(1,l):
        step=torch.randint(1,3,(n,),generator=rng) if train else torch.randint(3,6,(n,),generator=rng)
        choices.append((choices[-1]+step)%K)
    order=torch.stack(choices,1);x=torch.arange(n)%D
    states=[x]
    for idx in order.T:states.append(ops[idx,states[-1]])
    # Label-independent observation noise. No ID, name or target at inference.
    code=torch.randn(K,W,generator=torch.Generator().manual_seed(999))
    cues=code[order]+.43*torch.randn(n,l,W,generator=rng)
    return torch.stack(states,1),cues,order
class Modular(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        if mode=='unified':self.net=nn.Sequential(nn.Linear(D+W,16),nn.SiLU(),nn.Linear(16,D))
        else:
            self.bank=nn.Parameter(torch.randn(K,D,D)*.08)
            self.gate=nn.Linear(W,K)
    def forward(self,x,c,ids=None):
        if self.mode=='unified':return self.net(torch.cat([x,c],1)),None
        logits=self.gate(c)
        gate=oh(ids,K) if ids is not None else (logits*1.5).softmax(1)
        return torch.einsum('bi,kij,bk->bj',x,self.bank,gate),logits
def run(arm,seed):
    seedall(seed)
    s,c,k=programs(377+seed,1024,2,True)
    m=Modular(arm)
    ctx=begin(f'fusion-{arm}-{seed}',seed,m,.035,digest(s,c,k),300)
    for j in range(300):
        a=torch.randint(len(c),(64,));b=torch.randint(2,(64,))
        z,g=m(oh(s[a,b],D),c[a,b],k[a,b] if arm=='oracle' else None)
        loss=F.cross_entropy(z,s[a,b+1])
        if arm=='routed':loss=loss+.25*F.cross_entropy(g,k[a,b])
        tick(ctx,loss,j+1)
    scores={};raw={}
    with torch.no_grad():
        for l in [1,2,4,8,16]:
            for seen in ([True,False] if l==2 else [False]):
                state,q,order=programs(701+seed+l,1536,l,seen)
                tag='seen' if seen else str(l)
                for soft in [False,True]:
                    x=oh(state[:,0],D);route=[]
                    for i in range(l):
                        z,g=m(x,q[:,i],order[:,i] if arm=='oracle' else None)
                        if g is not None:route.append(g.argmax(1))
                        x=z.softmax(1) if soft else oh(z.argmax(1),D)
                    key=tag+('_soft' if soft else '')
                    good=x.argmax(1)==state[:,-1]
                    scores[key]=ok(good);raw[key]=good.int().tolist()
                    if tag=='1' and route:
                        scores['router']=ok(torch.stack(route,1)==order) if arm=='routed' else None
                        scores['experts_used']=torch.bincount(route[0],minlength=K).tolist()
    save(ctx[2]/'scores.json',raw)
    r=finish(ctx,dict(scores=scores,symbols=300*64))
    print(seed,arm,r['params'],[round(scores[k],3) for k in ['1','seen','2','4','8','16','16_soft']],flush=True)
if __name__=='__main__':
    for seed in fit_seeds():
        for arm in sys.argv[1:]:run(arm,seed)
