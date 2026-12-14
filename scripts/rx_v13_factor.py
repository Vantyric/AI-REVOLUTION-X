"""Learn a latent operator per local key-value pair, and a reusable, content-directed read.
Do the interactions before pooling target logits, preserving the 5-class output vocabulary only.
"""
from rx_v13_surface import *
class Factor(nn.Module):
    def __init__(self,d,paired,mode):
        super().__init__()
        self.d=d;self.paired=paired;self.mode=mode
        self.roles=nn.Embedding(len(vocab),2)
        self.values=nn.Embedding(len(vocab),d)
        self.read_key=nn.Embedding(len(vocab),8)
        self.query=nn.Embedding(len(vocab),8)
        self.combine=nn.Parameter(.08*torch.randn(len(vocab),len(vocab),d,5))
        if mode=='fixed':self.query.requires_grad_(False)
    def forward(self,w):
        t=2 if self.paired else 1
        key,val=w[:,:-1:t],w[:,1::t]
        a,b=self.roles(key).softmax(1).unbind(2)
        q=(a[:,:,None]*self.query(val)).sum(1)
        focus=(self.read_key(key)*q[:,None]).sum(-1)/math.sqrt(8)
        state=(focus.softmax(1)[:,:,None]*self.values(val)).sum(1)
        code=self.combine[key,val]
        op=(b[:,:,None,None]*code).sum(1)
        if self.mode=='simplex':state=state.softmax(1)
        return (state[:,:,None]*op).sum(1)
def fit(seed,dim,paired,mode):
    seedall(seed)
    x,y=split(seed,3072,False);a,b=split(seed+100,2304,True)
    tr=render(x,'shuffle',seed)
    tests={k:render(a,k,seed+100) for k in ['fixed','reverse','shuffle']}
    m=Factor(dim,paired,mode);init=flat(m);steps=1800
    idx=torch.randint(len(tr),(steps,96),generator=torch.Generator().manual_seed(seed+9))
    exp=Run(f'factor-{mode}-{int(paired)}-{dim}-{seed}','ODL',seed,data=digest(tr,y,*tests.values(),b,idx),steps=steps,batch=96,
        lr=.02,params=tally(m),arm=mode,paired=paired,dim=dim,words_per_example=10)
    opt=torch.optim.AdamW(m.parameters(),lr=.02,weight_decay=.0001)
    np.savez(exp.path/'data.npz',train=tr.numpy(),target=y.numpy(),test=b.numpy(),**{k:v.numpy() for k,v in tests.items()})
    for j,i in enumerate(idx,1):
        loss=F.cross_entropy(m(tr[i]),y.flatten()[i]);opt.zero_grad();loss.backward()
        gn=nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True);opt.step()
        log(exp.path/'steps.jsonl',dict(step=j,loss=loss.item(),grad=float(gn)))
        if j%450==0:
            limits()
            torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),step=j,vocab=vocab,plan=idx),exp.path/f'{j}.pt')
    scores={};bits={}
    with torch.no_grad():
        for name,u,target in [('seen',tr,y)]+[(k,v,b) for k,v in tests.items()]:
            tic=clock();z=torch.cat([m(t).argmax(-1) for t in u.split(128)])
            good=(z.reshape(-1,2)==target).all(1)
            scores[name]=dict(hits=int(good.sum()),n=len(good),seconds=clock()-tic)
            bits[name]=good.int().tolist()
    save(exp.path/'bits.json',bits)
    exp.finish(scores=scores,delta=float((flat(m)-init).norm()),tokens=steps*96*10)
    print(exp.path.name,tally(m),[v['hits'] for v in scores.values()],flush=True)
if __name__=='__main__':
    for seed in (1693,1697,1699):
        for paired in (False,True):
            for mode,dim in [('real',5),('simplex',5),('real',12),('fixed',5)]:fit(seed,dim,paired,mode)
