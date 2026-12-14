"""Word-level bilingual noncyclic inventory dialogues. CPU only, held-out combinations."""
from rx_v12_cpu import torch,nn,F,tally,seedall
from rx_v15_common import *
words=[('I have','books','received','donated','lost','how many remain','you have','now then'),
       ('عندي','كتب','استلمت','تبرعت','فقدت','كم بقي عندي','بقي عندك','ثم بعدها'),
       ('عندي','دفاتر','أخذت','وزعت','ضيعت','شكد بقه عندي','بقه عندك','هسه وراها')]
vocab=list(dict.fromkeys(['PAD','BOS','EOS','NEG']+list('0123456789')+' '.join(w for lang in words for w in lang).split()))
ix={v:i for i,v in enumerate(vocab)};V=len(vocab)
def tokens(z):return [ix[t] for t in z]
def make(seed,n,d=(1,2),high=False,swap=False,exclude=None):
    g=random.Random(seed);a=[];out=[];meta=[];aux=[]
    while len(a)<n:
        lang=len(a)%3;start,obj,gain,give,lose,ask,reply,link=words[lang]
        k=g.choice(d);v=g.randint(60,90) if high else g.randint(14,35)
        doc=(ask.split() if swap else [])+start.split()+list(str(v))+[obj];events=[]
        for j in range(k):
            op=g.choice([gain,give,lose]);amt=g.randint(10,15) if high else g.randint(1,6)
            doc+=[g.choice(link.split()),op]+list(str(amt))+[obj]
            v+=amt if op==gain else -amt;events.append([op,amt,v])
        if not swap:doc+=ask.split()
        st=' '.join(doc)
        if exclude and st in exclude:continue
        label=reply.split()+(['NEG'] if v<0 else [])+list(str(abs(v)))+['EOS']
        a.append(torch.tensor(tokens(doc)));out.append(torch.tensor(tokens(label)))
        meta.append(st);aux.append(events)
    pad=lambda z:nn.utils.rnn.pad_sequence(z,batch_first=True)
    return pad(a),pad(out),meta,aux
class Voice(nn.Module):
    def __init__(self,arch,d):
        super().__init__();self.arch=arch
        self.E=nn.Embedding(V,d,padding_idx=0)
        if arch=='attn':
            self.encoder=nn.TransformerEncoderLayer(d,4,2*d,batch_first=True,dropout=0)
            self.pos=nn.Parameter(.05*torch.randn(96,d))
        elif arch=='compact':
            self.encoder=nn.Sequential(nn.Conv1d(d,d,3,padding=1),nn.SiLU(),nn.Conv1d(d,d,1))
            self.gate=nn.Linear(d,1)
        elif arch=='gru':self.encoder=nn.GRU(d,d,batch_first=True)
        self.decoder=nn.GRU(d,d,batch_first=True)
        self.head=nn.Linear(d,V)
    def forward(self,x,y=None,steps=7):
        z=self.E(x);mask=x!=0
        if self.arch=='compact':
            g=self.encoder(z.transpose(1,2)).transpose(1,2)
            keep=torch.sigmoid(self.gate(g)).squeeze(-1)*mask
            h=(keep.unsqueeze(-1)*g).sum(1)
        elif self.arch=='gru':
            h=self.encoder(z)[0][torch.arange(len(x)),mask.sum(1)-1]
        elif self.arch=='attn':h=self.encoder(z+self.pos[:z.shape[1]],src_key_padding_mask=~mask)[:,0]
        else:h=z.sum(1)
        q=torch.ones((len(x),1),dtype=torch.long);h=h[None].contiguous()
        if y is not None:
            return self.head(self.decoder(self.E(torch.cat([q,y[:,:-1]],1)),h)[0])
        out=[]
        for _ in range(steps):
            z,h=self.decoder(self.E(q),h);q=self.head(z).argmax(-1);out.append(q)
        return torch.cat(out,1)
def fit(arch,budget,s):
    d=min(range(24,129,4),key=lambda x:abs(tally(Voice(arch,x))-budget))
    seedall(s);m=Voice(arch,d)
    X,Y,texts,_=make(s,4096);opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.001)
    g=torch.Generator().manual_seed(s+1)
    job=Run(f'voice-{arch}-{budget}-{s}','voices',s,arch=arch,d=d,params=tally(m),budget=budget,data=digest(X,Y),lr=.004,steps=800)
    tokens_seen=0
    val=make(s+100,96,exclude=set(texts))
    for i in range(1,801):
        idx=torch.randint(len(X),(48,),generator=g)
        x,y=X[idx],Y[idx];tokens_seen+=int(y.ne(0).sum())
        opt.zero_grad();loss=F.cross_entropy(m(x,y).transpose(1,2),y,ignore_index=0)
        loss.backward();nn.utils.clip_grad_norm_(m.parameters(),2,error_if_nonfinite=True);opt.step()
        if i%200==0:
            with torch.no_grad():v=F.cross_entropy(m(*val[:2]).transpose(1,2),val[1],ignore_index=0)
            log(job.path/'curve.jsonl',dict(step=i,nll=float(loss.detach()),val=float(v),tokens=tokens_seen))
            limits()
    torch.save(dict(m=m.state_dict(),opt=opt.state_dict(),rng=g.get_state(),torch=torch.get_rng_state(),vocab=vocab),job.path/'800.pt')
    scores={}
    m.eval()
    with torch.no_grad():
        for k,(depth,high,swap) in enumerate([((1,2),False,False),((1,2),False,True),((1,2),True,False),((3,5,8),False,False)]):
            x,y,txt,_=make(s+400+k,384,depth,high,swap,set(texts))
            t=clock();ans=m(x,steps=y.shape[1]);dt=clock()-t
            ok=((ans==y)|(y==0)).all(1)
            scores[['seen-range','reorder','digits','depth'][k]]=dict(hits=int(ok.sum()),n=len(x),unique=len(set(txt)),latency=dt,
                by_language=[int(ok[j::3].sum()) for j in range(3)])
            save(job.path/f'outputs{k}.json',dict(text=txt,target=y.tolist(),output=ans.tolist(),vocab=vocab))
    job.finish(scores=scores,tokens=tokens_seen,parameter_bytes=tally(m)*4)
    print(arch,budget,s,tally(m),[a['hits'] for a in scores.values()])
if __name__=='__main__':
    for b in [28000,50000,100000]:
        for a in ['compact','gru','attn','sum']:
            for s in seeds[:2]:fit(a,b,s)
