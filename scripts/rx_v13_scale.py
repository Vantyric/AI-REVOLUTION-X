"""Replication on fresh worlds with matched rate and width controls, low-rank operator test."""
from rx_v13_factor import *
class Compact(Factor):
    def __init__(self,d,rank):
        super().__init__(d,False,'real')
        self.register_parameter('combine',None)
        self.left=nn.Embedding(len(vocab),rank);self.right=nn.Embedding(len(vocab),rank)
        self.basis=nn.Parameter(.08*torch.randn(rank,d,5))
    def forward(self,w):
        key,val=w[:,:-1],w[:,1:]
        a,b=self.roles(key).softmax(1).unbind(2)
        q=(a[:,:,None]*self.query(val)).sum(1)
        focus=(self.read_key(key)*q[:,None]).sum(-1)/math.sqrt(8)
        state=(focus.softmax(1)[:,:,None]*self.values(val)).sum(1)
        signature=(b[:,:,None]*self.left(key)*self.right(val)).sum(1)
        return torch.einsum('br,rdf,bd->bf',signature,self.basis,state)
def run(seed,arm,rate):
    seedall(seed)
    x,y=split(seed,3072,False);a,b=split(seed+100,2304,True)
    tr=render(x,'shuffle',seed)
    tests={k:render(a,k,seed+100) for k in ['fixed','reverse','shuffle']}
    m={'dense':lambda:Factor(12,False,'real'),'compact':lambda:Compact(12,12),'gru':lambda:Surface('gru',76)}[arm]()
    init=flat(m);steps=1800
    idx=torch.randint(len(tr),(steps,96),generator=torch.Generator().manual_seed(seed+9))
    exp=Run(f'scale-{arm}-{int(rate*1000)}-{seed}','ODL',seed,data=digest(tr,y,*tests.values(),b,idx),steps=steps,batch=96,
        lr=rate,params=tally(m),arm=arm,words_per_example=10)
    opt=torch.optim.AdamW(m.parameters(),lr=rate,weight_decay=.0001)
    np.savez(exp.path/'data.npz',train=tr.numpy(),target=y.numpy(),test=b.numpy(),**{k:v.numpy() for k,v in tests.items()})
    fit_start=clock()
    for j,i in enumerate(idx,1):
        loss=F.cross_entropy(m(tr[i]),y.flatten()[i]);opt.zero_grad();loss.backward()
        gn=nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True);opt.step()
        log(exp.path/'steps.jsonl',dict(step=j,loss=loss.item(),grad=float(gn)))
        if j%450==0:
            limits()
            torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),step=j,vocab=vocab,plan=idx),exp.path/f'{j}.pt')
    train_s=clock()-fit_start
    scores={};bits={}
    with torch.no_grad():
        for name,u,target in [('seen',tr,y)]+[(k,v,b) for k,v in tests.items()]:
            spans=[]
            for _ in range(6):
                tic=clock();z=torch.cat([m(t).argmax(-1) for t in u.split(128)])
                good=(z.reshape(-1,2)==target).all(1);spans.append(clock()-tic)
            scores[name]=dict(hits=int(good.sum()),n=len(good),seconds=statistics.median(spans[1:]),spans=spans)
            bits[name]=good.int().tolist()
    save(exp.path/'bits.json',bits)
    exp.finish(scores=scores,delta=float((flat(m)-init).norm()),tokens=steps*96*10,train_s=train_s)
    print(exp.path.name,tally(m),[v['hits'] for v in scores.values()],flush=True)
if __name__=='__main__':
    for seed in (1721,1723,1733,1741,1747,1753):
        for lr in (.007,.02):
            for arm in ('dense','compact','gru'):run(seed,arm,lr)
