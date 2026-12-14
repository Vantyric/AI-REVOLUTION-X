"""Is inconsistent deep transfer explained by ambiguity of latent coordinates?
Prior ladder on identical examples. No action labels or intermediate states.
"""
from rx_v14_span import *
class Anchor(nn.Module):
    def __init__(self,direct):
        super().__init__()
        self.direct=direct
        self.salience=nn.Embedding(V,1)
        self.tables=nn.Parameter(torch.randn(V,8,8,8)*.05)
        self.stem=nn.Embedding(V,3)
        self.register_buffer('eye',torch.eye(8))
    def forward(self,x,hard=False):
        ok=x>=11
        weights=self.salience(x).squeeze(3).masked_fill(~ok,-100).softmax(2)*ok
        idx=(x*((x>0)&(x<11))).sum(2)-3
        reply=(self.stem(x[:,0])*weights[:,0,:,None]).sum(1)
        if self.direct:
            init=self.eye[idx[:,0]]
            x=x[:,1:];idx=idx[:,1:];weights=weights[:,1:]
        else:init=self.eye[0].expand(len(x),8)
        # Shared operator bank with a learned lexical binding per span and a fixed numeric address.
        z=(self.tables[x,idx[:,:,None]]*weights[:,:,:,None,None]).sum(2)
        mat=self.eye[z.argmax(3)] if hard else z.softmax(3)
        mat=torch.where((idx>=0)[:,:,None,None],mat,self.eye)
        s=init[:,None]
        for m in mat.transpose(0,1):s=s@m
        return reply,s[:,0]
def scores(m,batch):
    x,y=batch
    with torch.no_grad():
        start=clock()
        lang,z=zip(*(m(u) for u in x.split(48)))
        exact=(torch.cat(lang).argmax(1)==y[:,0])&(torch.cat(z).argmax(1)==y[:,1])
        return dict(hits=int(exact.sum()),n=len(y),seconds=clock()-start,bits=exact.int().tolist())
def dataset(n,seed,depth,shift):
    x,y,meta=make(n,seed,depth,shift)
    return group(x),torch.stack([torch.arange(n)%3,y[:,2]-3],1)
def train(seed,method):
    seedall(seed);x,y=dataset(6144,seed,[0,1,2,3],False)
    val=dataset(192,seed+3,[3],True)
    family=y[:,0]*4+((x[:,:,0]!=0).sum(1)-1)
    g=torch.Generator().manual_seed(seed+9)
    m=Anchor(method!='latent');init=flat(m);opt=torch.optim.AdamW(m.parameters(),lr=.15,weight_decay=.0001)
    exp=Run(f'anchor-{method}-{seed}','H1+H5+H6',seed,params=tally(m),arm=method,steps=512,batch=48,lr=.15,data=digest(x,y))
    curve=[];visits=[];utility=torch.ones(12)
    for j in range(512):
        # Same candidate pool per step, 4x budget. Every policy computes the same diagnostics.
        candidates=torch.randint(len(x),(192,),generator=g)
        labels=family[candidates];r=y[candidates]
        with torch.no_grad():
            l,p=m(x[candidates])
            err=1-p[torch.arange(len(r)),r[:,1]]*l.softmax(1)[torch.arange(len(r)),r[:,0]]
            count=torch.bincount(labels,minlength=12)
            b=torch.bincount(labels,weights=err,minlength=12)/count.clamp_min(1)
            utility=.9*utility+.1*b
            if method=='easy':s=-(labels%4-j//128).abs().float()
            elif method in ('balanced','active'):
                # Equal family rotation and declining reward for repeated examples of one family.
                freq=(F.one_hot(labels,12).cumsum(0)*F.one_hot(labels,12)).sum(1)
                s=-freq.float() if method=='balanced' else utility[labels]*err+.1/freq.float()
            else:s=torch.zeros_like(err)
            ii=torch.argsort(s,stable=True,descending=True)[:48]
        i=candidates[ii];visits.append(i)
        l,p=m(x[i]);loss=F.cross_entropy(l,y[i,0])-p[torch.arange(len(i)),y[i,1]].clamp_min(1e-12).log().mean()
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True);opt.step()
        log(exp.path/'steps.jsonl',dict(step=j+1,loss=float(loss.detach())))
        if j+1 in (8,16,32,64,128,256,512):
            limits();curve.append([j+1,scores(m,val)['hits'],clock()-exp.start])
            torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),rng=g.get_state(),utility=utility,visits=torch.stack(visits)),exp.path/f'{j+1}.pt')
    results={}
    for depth in (4,8,16,32):
        ds=dataset(384,seed+depth+17,[depth],True)
        results[str(depth)]=scores(m,ds)
    save(exp.path/'scores.json',results)
    ids=torch.stack(visits)
    exp.finish(delta=float((flat(m)-init).norm()),curve=curve,tokens=int((x[ids]!=0).sum()),seen=len(ids.unique()),scores={k:{i:v for i,v in row.items() if i!='bits'} for k,row in results.items()})
    print(seed,method,[v['hits'] for v in results.values()],curve[-1],flush=True)
if __name__=='__main__':
    for seed in [2609,2617,2621]:
        for a in ['latent','random','easy','balanced','active']:train(seed,a)
