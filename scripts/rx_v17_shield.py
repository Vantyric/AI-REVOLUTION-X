"""Continual language learning, equal supervised answer targets with explicit overheads."""
from rx_v17_measure import *
import copy
def corpus():
    seen=set()
    for i,r in enumerate(read(C/'teach.json')):
        if r['family'] in ('summary','story','explain','uncertain'):continue
        key=stamp(r['q']);split='test' if int(key[:6],16)%12==0 else 'train'
        if norm(r['q'])in seen:continue
        seen.add(norm(r['q']));yield split,r
def prepare(m,r):
    x=m.prefix(r['q']);t=encode(' '+r['a'])+[m.eos]
    return x[:-1]+[x[-1]]+t[:-1],[-100]*(len(x)-1)+t
def batch(data):
    return [nn.utils.rnn.pad_sequence([torch.tensor(r[k])for r in data],batch_first=True,padding_value=0 if not k else -100)for k in (0,1)]
def objective(m,x,y):
    a=m(x);return F.cross_entropy(a.flatten(0,1),y.flatten()),a
class Rank(nn.Module):
    def __init__(self,w):
        super().__init__();self.base=w
        self.a=nn.Linear(w.in_features,8,bias=False)
        self.b=nn.Linear(8,w.out_features,bias=False)
        nn.init.zeros_(self.b.weight)
    def forward(self,x):return self.base(x)+self.b(self.a(x))
def train(mode,seed,budget):
    job=Run(f'shield-{mode}-{seed}','continual',seed,mode=mode,budget=budget)
    torch.manual_seed(seed)
    m=parent(2560);old=copy.deepcopy(m).requires_grad_(False)
    ord0=random.Random(seed);ord1=random.Random(seed+111)
    dat=list(corpus())
    train=[r for k,r in dat if k=='train'];probe=[r for k,r in dat if k=='test'][:144]
    aux=[prepare(m,r) for r in read(V/'corpus/train.json') if r['q']]
    bank=[prepare(m,r)for r in train]
    plain=read(C/'teach.json')
    long=[prepare(m,r)for r in plain if r['family']in ('summary','story','explain','uncertain')]
    oldhit=read(P/'measure/parent.json')
    if mode=='rank':
        m.requires_grad_(False)
        for blk in m.blocks:blk.out=Rank(blk.out)
    params=[p for p in m.parameters()if p.requires_grad]
    o=torch.optim.AdamW(params,lr=.003 if mode=='rank'else .00025,weight_decay=.01)
    seen=extra=ctx=step=0
    initialize=[p.detach().clone()for p in params]
    fisher=[torch.zeros_like(p)for p in params]
    if mode=='ewc':
        for _ in range(12):
            x,y=batch(ord1.choices(aux,k=12));v,_=objective(m,x,y);extra+=int((y!=-100).sum())
            for a,g in zip(fisher,torch.autograd.grad(v,params)):a+=g.square()/12
    start=clock()
    while seen<budget:
        step+=1;items=ord0.choices(bank,k=16)
        if mode=='long':items=ord0.choices(long,k=16)
        x,y=batch(items);ctx+=sum(len(r[0]) for r in items)
        ii,jj=torch.where(y!=-100);left=budget-seen
        y[ii[left:],jj[left:]]=-100
        seen+=min(left,len(ii))
        if mode=='full':
            for i,(v,w)in enumerate(items):
                n=w.index(next(z for z in w if z>=0))
                if (y[i]>=0).any():y[i,:n]=x[i,1:n+1];extra+=n
        m.train();o.zero_grad(set_to_none=True)
        value,_=objective(m,x,y);base=float(value.detach())
        if mode in ('replay','functional','ogd','constrained','mix'):
            if mode=='mix':
                z=pool(768,'train')[0]
                v=z[torch.randint(len(z),(4,))]
                ref=m(v[:,:-1])
                value=value+.25*F.cross_entropy(ref.flatten(0,1),v[:,1:].flatten());extra+=512
            else:
                X,Y=batch(ord1.choices(aux,k=8))
                extra+=int((Y!=-100).sum())
                reg,logits=objective(m,X,Y)
                if mode in ('functional','constrained'):
                    with torch.no_grad():q=old(X)[Y!=-100].softmax(-1)
                    kl=F.kl_div(logits[Y!=-100].log_softmax(-1),q,reduction='batchmean')
                    value=value+2*kl
                    if mode=='constrained':value=value+.6*reg
                if mode=='replay':value=value+reg
                if mode=='ogd':
                    tangent=torch.autograd.grad(reg,params)
        if mode=='ewc':
            value=value+300*sum(((p-z)**2*a).sum()for p,z,a in zip(params,initialize,fisher))
        value.backward()
        if mode=='ogd':
            dot=sum((p.grad*a).sum()for p,a in zip(params,tangent))
            norm2=sum(a.square().sum()for a in tangent)
            for p,a in zip(params,tangent):p.grad.sub_(a*(dot.clamp(max=0)/(norm2+1e-9)))
        nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);o.step()
        log(job.path/'train.jsonl',dict(step=step,new=seen,aux=extra,x=ctx,loss=base))
    train_s=clock()-start
    torch.save(dict(weights=m.state_dict(),opt=o.state_dict(),rng=torch.get_rng_state(),sample=ord0.getstate(),old_sample=ord1.getstate(),step=step,mode=mode,fisher=fisher if mode=='ewc'else [],config=m.config,tokenizer=sha(V/'corpus/tok.json')),job.path/'last.pt')
    m.eval()
    before=[int(r['a']==a)for r,a in zip(probe,answers(old,probe,16))]
    after=[int(r['a']==a)for r,a in zip(probe,answers(m,probe,16))]
    flags=keep(m)
    lost=[i for i,(a,b)in enumerate(zip(oldhit,flags))if a>b]
    job.finish(steps=step,targets=seen,aux=extra,inputs=ctx,train_s=train_s,trainable=sum(p.numel()for p in params),flags=flags,old=oldhit,lost=lost,old_direct_lost=sum(i>=314 for i in lost),before=before,after=after,score=sum(after),dev=loss(m,768),approved=False)
    print(mode,seed,'probe',sum(before),sum(after),'lost',len(lost),'seconds',round(train_s,2))
if __name__=='__main__':
    for arg in sys.argv[1:]:
        mode,seed,count=arg.split(':')
        train(mode,int(seed),int(count))
