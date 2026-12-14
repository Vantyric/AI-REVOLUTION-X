"""GENESIS PRIME. Independent causal generator. CPU deterministic, random initialization."""
from rx_v16_data import *
import torch,torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(3)
torch.use_deterministic_algorithms(True)
L=128
class Unit(nn.Module):
    def __init__(self,d,gate):
        super().__init__()
        self.qkv=nn.Linear(d,d*3,bias=False)
        self.out=nn.Linear(d,d,bias=False)
        self.ff=nn.Sequential(nn.Linear(d,d*3),nn.GELU(),nn.Linear(3*d,d))
        self.norm1=nn.LayerNorm(d);self.norm2=nn.LayerNorm(d)
        self.gate=nn.Linear(d,2) if gate else None
    def forward(self,x):
        b,l,d=x.shape;n=self.norm1(x)
        q,k,v=self.qkv(n).view(b,l,3,4,d//4).permute(2,0,3,1,4)
        h=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        a=self.out(h.transpose(1,2).reshape(b,l,d))
        g,r=self.gate(n).sigmoid().chunk(2,-1) if self.gate else (1.,1.)
        x=x+g*a
        return x+r*self.ff(self.norm2(x))
class Prime(nn.Module):
    def __init__(self,kind='prime',d=96,depth=2,tok='bpe'):
        super().__init__()
        self.config=dict(kind=kind,d=d,depth=depth,tok=tok)
        self.kind=kind;self.tok=tok;self.eos=256 if tok=='byte' else tokenizer().get_vocab_size()
        self.bos=self.eos+1;self.depth=depth
        self.E=nn.Embedding(self.eos+2,d)
        if kind=='gru':self.rnn=nn.GRU(d,d,num_layers=depth,batch_first=True)
        else:
            self.pos=nn.Parameter(torch.randn(L,d)*.02)
            self.blocks=nn.ModuleList(Unit(d,kind=='prime') for _ in range(depth))
        self.final=nn.LayerNorm(d)
        nn.init.normal_(self.E.weight,std=.025)
    def states(self,x,rounds=None):
        h=self.E(x)
        if self.kind=='gru':return self.rnn(h)[0]
        h=h+self.pos[:x.shape[1]]
        for k in range(rounds if rounds is not None else (2 if self.kind=='prime' else 1)):
            for b in self.blocks:h=b(h)
        return h
    def forward(self,x,rounds=None):
        return F.linear(self.final(self.states(x,rounds)),self.E.weight)
    def prefix(self,q):
        return [self.bos]+encode(prompt(q),self.tok)[-L+1:]
    def text(self,ids):
        return decode([z for z in ids if z<self.eos],self.tok).strip()
    @torch.inference_mode()
    def greedy(self,questions,cap=48,rounds=None):
        seq=[self.prefix(q) for q in questions];res=[[]for q in seq]
        current=list(range(len(seq)))
        for _ in range(cap):
            if not current:break
            x=nn.utils.rnn.pad_sequence([torch.tensor(seq[i][-L:]) for i in current],batch_first=True)
            t=self(x,rounds)[torch.arange(len(x)),[min(L,len(seq[i]))-1 for i in current]].argmax(-1).tolist()
            new=[]
            for i,v in zip(current,t):
                if v<self.eos:
                    seq[i].append(v);res[i].append(v);new.append(i)
            current=new
        return [self.text(z) for z in res],res
def pool(m,rows):
    return [[m.bos]+encode(render(r),m.tok)+[m.eos] for r in rows]
def data(m):
    a=read(C/'train.json');return pool(m,a+2*[r for r in a if r['q'] and r['family'] not in ['add','mult','python','compare']])
def stream(m,seed):
    rng=random.Random(seed);docs=data(m);out=[]
    while True:
        rng.shuffle(docs)
        for doc in docs:
            out.extend(doc)
            while len(out)>=L+1:
                yield out[:L+1];out=out[L:]
@torch.inference_mode()
def metrics(m,d,k):
    m.eval();t=clock();ans={}
    for group in ['held-doc','valid']:
        a=read(C/(group+'.json'));loss=n=b=0
        for j in range(0,len(a),16):
            items=a[j:j+16];pairs=[]
            for r in items:
                pre=m.prefix(r['q']) if r['q'] else [m.bos]
                y=encode((' ' if r['q'] else '')+r['a'],m.tok)+[m.eos]
                v=(pre+y)[:L+1];idx=min(len(pre),L)
                pairs.append((v,idx));b+=len(decode([i for i in v[idx:] if i<m.eos],m.tok).encode())
            x=nn.utils.rnn.pad_sequence([torch.tensor(v) for v,o in pairs],batch_first=True,padding_value=0)
            z=m(x[:,:-1]);y=x[:,1:].clone()
            for i,(v,o) in enumerate(pairs):y[i,:o-1]=-100;y[i,len(v)-1:]=-100
            loss+=float(F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum'));n+=int((y!=-100).sum())
        ans[group]=dict(n=n,bytes=b,nll=loss/n,bpb=loss/(b*math.log(2)))
    a=read(C/'valid.json')[::3]
    answers,seq=m.greedy([r['q']for r in a],64)
    hit=[int(x==r['a'])for x,r in zip(answers,a)]
    ans.update(exact=sum(hit),n=len(a),unique=len(set(answers)),eval_s=clock()-t)
    save(d/f'gen-{k}.json',[dict(q=r['q'],target=r['a'],out=y,hit=h)for r,y,h in zip(a,answers,hit)])
    return ans
def load_prime(p):
    obj=torch.load(p,map_location='cpu',weights_only=True)
    assert obj['tokenizer']==sha(C/'tok.json')
    m=Prime(**obj['config']);m.load_state_dict(obj['weights']);m.eval()
    return m
def train(kind,d,depth,tok,seed,steps,resume=0):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    m=Prime(kind,d,depth,tok);count=sum(p.numel()for p in m.parameters())
    name=f'lm-{kind}-{d}-{depth}-{tok}-{seed}'
    path=P/name
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.02,betas=(.9,.98))
    gen=stream(m,seed);elapsed=0.;total=0;curve=[];B=16
    if not resume:
        path.mkdir()
        save(path/'recipe.json',dict(git=git(),params=count,seed=seed,config=m.config,source=sha(__file__),data=sha(C/'train.json'),tokenizer=sha(C/'tok.json'),batch=B,length=L))
    else:
        old=read(path/'recipe.json')
        assert old['source']==sha(__file__) and old['data']==sha(C/'train.json')
        obj=torch.load(path/f'{resume}.pt',map_location='cpu',weights_only=True)
        m.load_state_dict(obj['weights']);opt.load_state_dict(obj['opt']);torch.set_rng_state(obj['rng'])
        for _ in range(resume*B):next(gen)
        curve=records(path/'curve.jsonl');elapsed=curve[-1]['train_s']
        assert curve[-1]['step']==resume
    def checkpoint(i):
        f=path/f'{i}.pt';assert not f.exists()
        torch.save(dict(weights=m.state_dict(),opt=opt.state_dict(),step=i,rng=torch.get_rng_state(),config=m.config,tokenizer=sha(C/'tok.json'),seed=seed),f)
        r=dict(step=i,targets=i*B*L,params=count,train_s=elapsed,sha256=sha(f),**metrics(m,path,i),**limits())
        log(path/'curve.jsonl',r);curve.append(r)
        print(name,i,count,round(elapsed,2),round(r['valid']['nll'],3),round(r['held-doc']['bpb'],3),r['exact'],r['peak'])
    if not resume:checkpoint(0)
    for i in range(resume+1,steps+1):
        t=clock();m.train()
        x=torch.tensor([next(gen) for _ in range(B)])
        lr=.0025*min(i/32,math.sqrt(200/max(i,200)))
        for z in opt.param_groups:z['lr']=lr
        opt.zero_grad(set_to_none=True)
        l=F.cross_entropy(m(x[:,:-1]).flatten(0,1),x[:,1:].flatten())
        l.backward();gn=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step();elapsed+=clock()-t
        log(path/'train.jsonl',dict(step=i,nll=float(l.detach()),norm=float(gn),lr=lr))
        if i in (32,128,256,512,1024,1536,2048,2560) or i==steps:checkpoint(i)
    save(path/f'run-{steps}.json',dict(git=git(),name=name,resume=resume,train_s=elapsed,steps=steps,best=min(curve,key=lambda v:v['valid']['nll'])['step'],**limits()))
if __name__=='__main__':
    for arg in sys.argv[1:]:
        k,d,l,t,s,n,r=arg.split(':')
        train(k,int(d),int(l),t,int(s),int(n),int(r))
