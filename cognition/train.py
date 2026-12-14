"""Cognition 1.9. Original examples only. Run in a new output directory."""
import torch,random,time,json,sys,math,resource
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
ROOT=Path(__file__).resolve().parent
torch.set_num_threads(3)
def read(p):return json.loads(p.read_text())
class Model(nn.Module):
 def __init__(self,n,w,d,kind,length):
    super().__init__()
    self.e=nn.Embedding(n,w);nn.init.normal_(self.e.weight,std=.03)
    self.kind=kind
    if kind=='gru':self.rnn=nn.GRU(w,w,d,batch_first=True)
    else:
        self.pos=nn.Parameter(torch.randn(length,w)*.02)
        self.layers=nn.ModuleList(nn.TransformerEncoderLayer(w,4,3*w,dropout=0,batch_first=True,norm_first=True,activation='gelu')for _ in range(d))
    self.norm=nn.LayerNorm(w)
 def forward(self,x):
    h=self.e(x)
    if self.kind=='gru':h=self.rnn(h)[0]
    else:
        h=h+self.pos[:x.shape[1]]
        mask=torch.ones(x.shape[1],x.shape[1],dtype=torch.bool).triu(1)
        for _ in range(2 if self.kind=='shared'else 1):
            for layer in self.layers:h=layer(h,src_mask=mask,is_causal=True)
    return F.linear(self.norm(h),self.e.weight)
def prompt(q):return 'Q '+q+'\nA '
def encode(s,abc):return [abc.get(c,3)for c in s]
@torch.no_grad()
def reply(m,abc,questions,L,cap=80):
    inv={v:k for k,v in abc.items()};xs=[[1]+encode(prompt(q),abc)for q in questions];out=['']*len(xs);ids=list(range(len(xs)))
    for _ in range(cap):
        if not ids:break
        x=nn.utils.rnn.pad_sequence([torch.tensor(xs[i][-L:])for i in ids],batch_first=True)
        z=m(x)[range(len(ids)),[min(len(xs[i]),L)-1 for i in ids]].argmax(1)
        todo=[]
        for i,a in zip(ids,z.tolist()):
            if a>=4:out[i]+=inv[a];xs[i].append(a);todo.append(i)
        ids=todo
    return out
def train(dest,kind,w,d,L,seed,budget,lossmode='all',resume=None):
    dest=Path(dest);dest.mkdir();torch.manual_seed(seed);g=random.Random(seed)
    rows=read(ROOT/'train.json');dev=read(ROOT/'dev.json')
    abc={c:i+4 for i,c in enumerate(sorted(set(''.join(prompt(q)+a for q,a in rows))))}
    cfg=[len(abc)+4,w,d,kind,L]
    m=Model(*cfg);opt=torch.optim.AdamW(m.parameters(),lr=.001,betas=(.9,.98))
    corpus=[]
    for q,a in rows:
        p=[1]+encode(prompt(q),abc);y=encode(a,abc)+[2];corpus.append((p+y,[0]*len(p)+[1]*len(y)))
    buf=[];mask=[];step=0
    if resume:
        st=torch.load(resume,weights_only=True,map_location='cpu')
        assert st['cfg']==cfg and st['abc']==abc and st['lossmode']==lossmode
        m.load_state_dict(st['weights']);opt.load_state_dict(st['opt']);g.setstate(st['sampler']);torch.set_rng_state(st['rng'])
        buf,mask,step=st['buf'],st['mask'],st['step']
    begin=time.perf_counter();trace=[];n=sum(p.numel() for p in m.parameters())
    while step*2048<budget:
        while len(buf)<2049:
            a,b=g.choice(corpus);buf.extend(a);mask.extend(b)
        x=torch.tensor(buf[:2049]).unfold(0,L+1,L)
        y=x[:,1:].clone()
        if lossmode=='answer':y[torch.tensor(mask[1:2049]).view(-1,L)==0]=-100
        buf=buf[2048:];mask=mask[2048:];step+=1
        opt.param_groups[0]['lr']=.001*min(1,step/12,(256/max(256,step))**.5)
        m.train();opt.zero_grad();loss=F.cross_entropy(m(x[:,:-1]).flatten(0,1),y.flatten());loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        trace.append((step,float(loss.detach()),int((y!=-100).sum())))
        if step in (32,128,512,2560,5120,10240)or step*2048>=budget:
            m.eval()
            with torch.no_grad():
                vals=[]
                for q,a in dev:
                    p=[1]+encode(prompt(q),abc);z=encode(a,abc)+[2]
                    h=m(torch.tensor([(p+z[:-1])[-L:]]))[0,-len(z):]
                    vals.append(float(F.cross_entropy(h,torch.tensor(z))))
                ans=reply(m,abc,[q for q,a in dev],L)
            r=dict(name=dest.name,cfg=cfg,seed=seed,loss=lossmode,step=step,params=n,targets=step*2048,dev=sum(vals)/len(vals),hits=sum(v==a for v,(q,a)in zip(ans,dev)),total=len(dev),seconds=time.perf_counter()-begin,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            torch.save(dict(weights=m.state_dict(),abc=abc,cfg=cfg,step=step,opt=opt.state_dict(),rng=torch.get_rng_state(),sampler=g.getstate(),buf=buf,mask=mask,lossmode=lossmode),dest/f'{step}.pt')
            with (dest/'results.jsonl').open('a')as f:f.write(json.dumps(r)+'\n')
            print(dest.name,step,r['hits'],round(r['dev'],3),flush=True)
    (dest/'curve.json').write_text(json.dumps(trace))
if __name__=='__main__':train(sys.argv[1],'transformer',176,3,256,1901,int(sys.argv[2]),'answer',*sys.argv[3:])

