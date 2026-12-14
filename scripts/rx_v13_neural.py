"""Discover raw digit transducers with input/output supervision and internal-state ablations."""
from rx_v13_common import *
from rx_v12_cpu import torch,nn,F,oh,tally,flat,seedall,ok

# Training oracle is kept outside the model. Little-endian columns.
def make(base,op,n,length,seed):
    g=torch.Generator().manual_seed(seed)
    x=torch.randint(base,(n,length,3),generator=g)
    c=torch.zeros(n,dtype=torch.long);out=[];states=[]
    for col in x.transpose(0,1):
        a,b,d=col.T
        if op=='sum':m=a+b+d+c
        elif op=='sub':m=a-b-c
        else:m=(a+1)*b+d+c
        out.append(m%base)
        c=-(m//base) if op=='sub' else m//base
        states.append(c)
    return x,torch.stack(out,1),torch.stack(states,1)
class Cell(nn.Module):
    def __init__(self,base,h,kind):
        super().__init__();self.base=base;self.h=h;self.kind=kind
        a=base*3
        if kind=='gated':
            self.start=nn.Linear(h,48);self.gru=nn.GRUCell(a,48);self.readout=nn.Linear(48,base+h)
        elif kind=='attention':
            self.e=nn.Linear(a+h,24)
            self.tr=nn.TransformerEncoderLayer(24,2,64,dropout=0.,batch_first=True)
            self.readout=nn.Linear(24,base+h)
        elif kind=='table':self.tab=nn.Parameter(torch.zeros(base**3,h,base+h))
        else:self.net=nn.Sequential(nn.Linear(a+h,72),nn.SiLU(),nn.Linear(72,72),nn.SiLU(),nn.Linear(72,base+h))
    def forward(self,x,z):
        if self.kind=='table':
            a,b,d=x.T
            return torch.einsum('bj,bjk->bk',z,self.tab[(a*self.base+b)*self.base+d])
        data=oh(x,self.base).flatten(1)
        if self.kind=='gated':return self.readout(self.gru(data,self.start(z)))
        if self.kind=='attention':
            pair=torch.stack([torch.cat([data,torch.zeros_like(z)],1),torch.cat([torch.zeros_like(data),z],1)],1)
            return self.readout(self.tr(self.e(pair))[:,0])
        return self.net(torch.cat([data,z],1))
def predict(m,x,mode='soft',intervene=False):
    z=oh(torch.zeros(len(x),dtype=torch.long),m.h)
    results=[]
    for i,col in enumerate(x.transpose(0,1)):
        if intervene and i==x.shape[1]//2:z=z.roll(1,dims=1)
        v=m(col,z);results.append(v)
        z=v[:,m.base:].softmax(1)
        if mode=='discrete':z=oh(z.argmax(1),m.h)
        if mode=='vq':z=z+(oh(z.argmax(1),m.h)-z).detach()
    return torch.stack(results,1)
@torch.no_grad()
def score(m,data,mode,intervene=False):
    x,y,s=data
    o=predict(m,x,mode,intervene)
    a=o[:,:,:m.base].argmax(2)==y
    v=o[:,:,m.base:].argmax(2)
    return dict(exact=int(a.all(1).sum()),digits=ok(a),state_match=ok(s==v),
                usage=torch.bincount(v.flatten(),minlength=m.h).tolist(),bits=a.all(1).int().tolist())
def run(seed,base,op,kind,supervision,h,steps=480):
    seedall(seed)
    tr=make(base,op,4096,8,seed);test=make(base,op,256,128,seed+200)
    schedule=torch.randint(len(tr[0]),(steps,64))
    m=Cell(base,h,kind);initial=flat(m)
    lr=.16 if kind=='table' else .004
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.001)
    tag=f'cell-{op}{base}-{kind}-{supervision}-{h}-{seed}'
    exp=Run(tag,'ODL',seed,data=digest(*tr,*test),base=base,op=op,kind=kind,h=h,supervision=supervision,lr=lr,steps=steps,batch=64,params=tally(m))
    for step,idx in enumerate(schedule,1):
        x,y,s=[a[idx] for a in tr]
        o=predict(m,x,'vq' if kind=='vq' else 'soft')
        loss=F.cross_entropy(o[:,:,:base].reshape(-1,base),y.flatten())
        if supervision!='io':
            k=1 if supervision=='full' else 4
            loss=loss+F.cross_entropy(o[:,k-1::k,base:].reshape(-1,h),s[:,k-1::k].flatten())
        opt.zero_grad(set_to_none=True);loss.backward()
        gn=nn.utils.clip_grad_norm_(m.parameters(),3.,error_if_nonfinite=True);opt.step()
        log(exp.path/'train.jsonl',dict(step=step,loss=loss.item(),grad=float(gn)))
        if step in [steps//4,steps//2,steps]:
            limits()
            torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),step=step,plan=schedule),exp.path/f'{step}.pt')
    m.eval()
    short=make(base,op,256,8,seed+300)
    scores={k:score(m,test,k) for k in ('soft','discrete')}
    scores['shift']=score(m,test,'discrete',True);scores['short']=score(m,short,'discrete')
    save(exp.path/'scores.json',scores)
    e=exp.finish(delta=float((flat(m)-initial).norm()),symbols=steps*64*8,exact={k:v['exact'] for k,v in scores.items()},digits=scores['discrete']['digits'],usage=scores['discrete']['usage'])
    print(tag,e['exact'],round(e['digits'],4),round(e['seconds'],2),flush=True)
if __name__=='__main__':
    for seed in seeds[:2]:
        for base,op in [(4,'sum'),(5,'sub'),(10,'sum')]:
            h=2 if op=='sub' else 3
            for kind,supervision,bits in [('mlp','io',h),('mlp','partial',h),('mlp','full',h),('vq','io',h),('table','full',h),
                ('gated','io',h),('attention','io',h),('mlp','io',h+2)]:
                run(seed,base,op,kind,supervision,bits)
