"""A factorial experiment on unseen symbolic programs. A separate prototype, no production import."""
from rx_v12_fusion import *
import itertools
def obs(seed,paired):
    s,c,k=programs(seed,1024,2,True)
    x=s[:,:-1].flatten();y=s[:,1:].flatten()
    c=c.reshape(-1,W);k=k.flatten()
    g=torch.Generator().manual_seed(seed+1791)
    cue=oh(k,K)*3
    if paired:
        # Same count, first half of independent samples and a nuisance intervention for each.
        idx=torch.arange(len(x)//2).repeat(2)
        x,y,c,k=x[idx],y[idx],c[idx],k[idx]
        cue[len(x)//2:]=oh(torch.randint(K,(len(x)//2,),generator=g),K)*3
        cue[:len(x)//2]=oh(k[:len(x)//2],K)*3
    return x,y,torch.cat([c,cue],1),k
class Core(nn.Module):
    def __init__(self,routed):
        super().__init__();self.routed=routed
        if routed:
            self.gate=nn.Linear(W+K,K);self.bank=nn.Parameter(torch.randn(K,D,D)*.08)
        else:self.f=nn.Sequential(nn.Linear(D+W+K,14),nn.SiLU(),nn.Linear(14,D))
    def forward(self,x,c):
        z=oh(x,D)
        if not self.routed:return self.f(torch.cat([z,c],1)),None
        g=self.gate(c)
        return torch.einsum('bi,kij,bk->bj',z,self.bank,(1.5*g).softmax(1)),g
@torch.no_grad()
def verify(m,seed):
    # Learned confidence exit from the earlier cell on an independent chain of the same length.
    from rx_v12_elastic import Net,data
    root=P/'elastic-cell-1207'
    net=Net('cell');net.load_state_dict(torch.load(root/'180.pt',weights_only=False)['weights'])
    w=torch.tensor(read(root/'policies.json')['weights'])
    results={};traces={}
    for alt in (0,1):
        findings=[];lengths=[];elapsed=[];raw=[]
        for l in range(1,9):
            state,c,k=programs(seed+916+l,384,l)
            pad=torch.cat([c,torch.zeros(384,8-l,W)],1)
            nuisance=oh(torch.cat([(k+1)%K,torch.zeros(384,8-l,dtype=torch.long)],1),K)*3
            q=torch.cat([pad,nuisance],2)
            x,par,order,hops,_=data(384*8,seed+477+l);sel=hops==l
            v=x[sel];p=par[sel];idx=torch.arange(len(v));query=order[sel,l]
            tic=time.perf_counter();a=state[:,0]
            for i in range(8):
                b=m(a,q[:,i])[0].argmax(1)
                # Same input padding mask in every arm. Never read a target or skill ID.
                a=torch.where(pad[:,i].abs().sum(1)>0,b,a)
                if alt:
                    old=v[idx,query]
                    v=net.f(torch.cat([v,v.gather(1,p[:,:,None].expand(-1,-1,5))],2)).softmax(-1)
                    u=v[idx,query]
                    if ((u[:,:4].amax(1)*w[0]+u[:,4]*w[1]+(u-old).abs().sum(1)*w[2]+i/8*w[3]+w[4])<=0).all():break
            elapsed.append(time.perf_counter()-tic)
            right=a==state[:,-1];raw+=right.int().tolist()
            findings.append(ok(right));lengths.append(i+1)
        results[str(alt)]=dict(acc=float(np.mean(raw)),by_length=findings,depth=lengths,seconds=sum(elapsed))
        traces[str(alt)]=raw
    return results,traces
def run(seed,route,pair):
    seedall(seed);m=Core(route)
    x,y,c,k=obs(seed,pair)
    ctx=begin(f'core-{route}{pair}-{seed}',seed,m,.035,digest(x,y,c,k),300)
    g=torch.Generator().manual_seed(seed+11)
    for j in range(300):
        idx=torch.randint(len(x),(64,),generator=g)
        logits,router=m(x[idx],c[idx]);loss=F.cross_entropy(logits,y[idx])
        if route:loss=loss+.25*F.cross_entropy(router,k[idx])
        tick(ctx,loss,j+1)
    res,raw=verify(m,seed)
    save(ctx[2]/'scores.json',raw)
    finish(ctx,dict(scores=res,symbols=300*64))
    print(seed,route,pair,tally(m),[(round(a['acc'],4),round(a['seconds']*1000,2)) for a in res.values()],flush=True)
if __name__=='__main__':
    for seed in [1277,1289,1291]:
        for route,pair in [(0,0),(1,0),(0,1),(1,1)]:run(seed,route,pair)
