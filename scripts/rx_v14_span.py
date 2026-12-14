"""A digit-delimited latent transducer. Lexical salience and transition maps trained on complete responses only."""
from rx_v14_genesis import *
def group(x):
    # Two explicit priors: eight latent states, digit terminates an instruction.
    num=(x>=3)&(x<11)
    ids=num.cumsum(1)-num.int()
    count=num.sum(1)
    valid=(x>0)&(ids<count[:,None])
    start=torch.where(num,torch.arange(1,x.size(1)+1),0)
    offsets=torch.arange(x.size(1))-F.pad(start.cummax(1).values[:,:-1],(1,0))
    b=torch.arange(len(x))[:,None].expand_as(x)
    out=torch.zeros(len(x),int(count.max()),int(offsets[valid].max())+1,dtype=torch.long)
    out[b[valid],ids[valid],offsets[valid]]=x[valid]
    return out
def fold(mat,serial=False):
    if serial:
        y=mat[:,0,0]
        for z in mat.transpose(0,1)[1:]:y=(y[:,None]@z).squeeze(1)
        return y
    while mat.shape[1]>1:
        if mat.shape[1]%2:mat=torch.cat([mat[:,:-1:2]@mat[:,1::2],mat[:,-1:]],1)
        else:mat=mat[:,::2]@mat[:,1::2]
    return mat[:,0,0]
class Span(Omega):
    def __init__(self,arm):
        nn.Module.__init__(self)
        d=48;self.arm=arm;self.serial=False;self.hard=False
        self.emb=nn.Embedding(V,d,padding_idx=0);self.dec=nn.GRU(d,d,batch_first=True)
        self.head=nn.Linear(d,V)
        self.key=nn.Embedding(V,1)
        self.register_buffer('eye',torch.eye(8))
        self.read=nn.Linear(d+8,d)
        self.map=nn.Sequential(nn.Linear(d*2,48),nn.Tanh(),nn.Linear(48,64))
    def encode(self,x):
        word=(x>=11)
        sig=self.key(x).squeeze(-1) if self.arm=='focus' else torch.zeros_like(x,dtype=torch.float)
        a=(sig.masked_fill(~word,-100)).softmax(2)*word
        e=self.emb(x)
        ctx=(e*a[:,:,:,None]).sum(2)
        value=(e*((x!=0)&(x<11))[:,:,:,None]).sum(2)
        logits=self.map(torch.cat([ctx,value],-1)).reshape(len(x),-1,8,8)
        mat=logits.softmax(3)
        if self.hard:mat=self.eye[logits.argmax(-1)]
        mat=torch.where((x[:,:,0]!=0)[:,:,None,None],mat,self.eye)
        return self.read(torch.cat([ctx[:,0],fold(mat,self.serial)*8],-1))
def train(seed,arm,steps=1800):
    seedall(seed)
    x,y,_=make(8192,seed,[0,1,2,3]);plan=torch.randint(len(x),(steps,48),generator=torch.Generator().manual_seed(seed+1))
    m=Span(arm) if arm in ('focus','uniform') else Omega(arm)
    job=Run(f'span-{arm}-{seed}','H1+H5',seed,params=tally(m),lr=.006,batch=48,steps=steps,data=digest(x,y,plan),arm=arm)
    def convert(ds):return (group(ds[0]),*ds[1:]) if isinstance(m,Span) else ds
    val=convert(make(192,seed+5,[3],True))
    x=convert((x,))[0];o=torch.optim.AdamW(m.parameters(),lr=.006);init=flat(m);curve=[]
    for j,i in enumerate(plan,1):
        loss=F.cross_entropy(m(x[i],y[i]).flatten(0,1),y[i].flatten())
        o.zero_grad();loss.backward();gn=nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True);o.step()
        log(job.path/'steps.jsonl',dict(step=j,loss=float(loss.detach()),norm=float(gn)))
        if j%300==0:
            limits();curve.append([j,test(m,val)['hits'],clock()-job.start])
            torch.save(dict(model=m.state_dict(),opt=o.state_dict(),plan=plan,step=j,rng=torch.get_rng_state(),vocab=vocab),job.path/f'{j}.pt')
    m.eval();scores={}
    for d in (4,8,16):
        ds=make(384,seed+41+d,[d],True);t=clock();dset=convert(ds);prep=clock()-t
        scores[str(d)]={**test(m,dset),'prep':prep}
        if isinstance(m,Span):
            m.hard=True;scores[f'hard{d}']=test(m,dset);m.hard=False
            m.serial=True;scores[f'serial{d}']=test(m,dset);m.serial=False
    save(job.path/'scores.json',scores)
    job.finish(curve=curve,delta=float((flat(m)-init).norm()),tokens=int((x[plan]!=0).sum()+plan.numel()*4),
        scores={k:{i:v for i,v in r.items() if i!='bits'} for k,r in scores.items()})
    print(seed,arm,tally(m),{k:v['hits'] for k,v in scores.items()},flush=True)
if __name__=='__main__':
    for s in (2551,2557,2579):
        for a in ('focus','uniform','compact','gru'):train(s,a)
