"""A recurrent transducer and autoregressive word decoder, no pretrained weights, clause marks or operation targets."""
from rx_v14_common import *
from rx_v12_cpu import torch,nn,F,tally,seedall,flat,oh
LANG=[
('start','add','subtract','double','answer is','now please slowly then next finally','please now'),
('ابدأ','زد','اطرح','ضاعف','الناتج هو','الآن فضلاً بهدوء ثم بعدها أخيراً','فضلاً الآن'),
('نبدي','زيد','نقّص','دبّل','الجواب يطلع','هسه رجاء براحتك وراها بعدها بالأخير','رجاء هسه')]
vocab=list(dict.fromkeys(['<pad>','<go>','<eos>']+list('01234567')+' '.join(s for z in LANG for s in z).split()))
V=len(vocab);ix={a:i for i,a in enumerate(vocab)}
def make(n,seed,depth,shift=False):
    rng=random.Random(seed);texts=[];answers=[];meta=[]
    for j in range(n):
        lang=j%3;start,add,sub,dbl,reply,fill,hdr=LANG[lang]
        a=rng.randrange(8);w=[];d=rng.choice(depth);ops=[]
        def put(x,y):
            if shift:w.extend(rng.sample(fill.split(),rng.choice([1,2,3])))
            elif rng.random()<.45:w.append(rng.choice(fill.split()))
            w.append(x)
            if shift or rng.random()<.3:w.append(rng.choice(fill.split()))
            w.append(str(y))
        put(start,a)
        for _ in range(d):
            op=rng.randrange(3);b=rng.randint(1,3)
            if op==2:b=2
            put([add,sub,dbl][op],b)
            a=[a+b,a-b,a*b][op]%8;ops.append([op,b])
        if shift:w.extend(hdr.split())
        text=' '.join(w);texts.append([ix[x] for x in w])
        answers.append([ix[x] for x in reply.split()+[str(a),'<eos>']])
        meta.append([lang,d,text,ops])
    return torch.nn.utils.rnn.pad_sequence([torch.tensor(u) for u in texts],batch_first=True),torch.tensor(answers),meta
class Omega(nn.Module):
    def __init__(self,arm,d=48):
        super().__init__();self.arm=arm;self.dim=d
        self.emb=nn.Embedding(V,d,padding_idx=0)
        self.dec=nn.GRU(d,d,batch_first=True);self.head=nn.Linear(d,V)
        if arm=='gru':self.enc=nn.GRU(d,d,batch_first=True)
        elif arm=='transformer':
            self.pos=nn.Embedding(256,d)
            self.enc=nn.TransformerEncoderLayer(d,4,d*2,dropout=0.,batch_first=True)
        else:
            self.f=nn.GRU(d,28,batch_first=True)
            self.map=nn.Linear(28,64 if arm=='dense' else 12)
            if arm=='compact':self.basis=nn.Linear(12,64)
            self.read=nn.Linear(28+8,d)
            self.register_buffer('eye',torch.eye(8))
    def encode(self,x):
        z=self.emb(x);last=(x!=0).sum(1)-1;idx=torch.arange(len(x))
        if self.arm=='gru':return self.enc(z)[0][idx,last]
        if self.arm=='transformer':
            return self.enc(z+self.pos(torch.arange(x.shape[1]))[None],src_key_padding_mask=x==0)[idx,last]
        h=self.f(z)[0];p=self.map(h)
        if self.arm=='compact':p=self.basis(p)
        mat=(p.reshape(len(x),-1,8,8)+4*self.eye).softmax(3)
        mat=torch.where((x!=0)[:,:,None,None],mat,self.eye)
        while mat.shape[1]>1:
            if mat.shape[1]%2:mat=torch.cat([mat,self.eye.expand(len(x),1,8,8)],1)
            mat=mat[:,::2]@mat[:,1::2]
        return self.read(torch.cat([h[idx,last],mat[:,0,0]*8],1))
    def forward(self,x,y=None):
        h=self.encode(x)[None];a=torch.ones((len(x),1),dtype=torch.long)
        if y is not None:return self.head(self.dec(self.emb(torch.cat([a,y[:,:-1]],1)),h)[0])
        out=[]
        for _ in range(4):
            z,h=self.dec(self.emb(a),h);a=self.head(z).argmax(-1);out.append(a)
        return torch.cat(out,1)
@torch.no_grad()
def test(model,ds):
    x,y,meta=ds;t=clock();pred=torch.cat([model(u) for u in x.split(96)]);sec=clock()-t
    acc=(pred==y).all(1);form=(pred[:,[0,1,3]]==y[:,[0,1,3]]).all(1)
    return dict(hits=int(acc.sum()),n=len(y),format=int(form.sum()),seconds=sec,lang=[int(acc[i::3].sum()) for i in range(3)],bits=acc.int().tolist())
def fit(seed,arm,steps,d):
    seedall(seed);x,y,meta=make(6144,seed,[0,1,2]);g=torch.Generator().manual_seed(seed+1)
    plan=torch.randint(len(x),(steps,48),generator=g)
    tests={'style':make(384,seed+85,[1,2],True),'long':make(384,seed+87,[3,4]),'both':make(384,seed+88,[3,4],True)}
    m=Omega(arm,d);init=flat(m);opt=torch.optim.AdamW(m.parameters(),lr=.006)
    exp=Run(f'gen-{arm}-{d}-{seed}','GENESIS',seed,params=tally(m),arm=arm,dim=d,data=digest(x,y,plan),steps=steps,lr=.006,batch=48)
    val=make(192,seed+5,[2]);curve=[]
    for j,i in enumerate(plan,1):
        m.train();loss=F.cross_entropy(m(x[i],y[i]).flatten(0,1),y[i].flatten())
        opt.zero_grad();loss.backward();gn=nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True);opt.step()
        log(exp.path/'steps.jsonl',dict(step=j,loss=loss.item(),norm=float(gn)))
        if j%300==0:
            limits();m.eval();curve.append([j,test(m,val)['hits'],clock()-exp.start])
            torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),plan=plan,step=j,vocab=vocab,rng=torch.get_rng_state()),exp.path/f'{j}.pt')
    m.eval();scores={k:test(m,v) for k,v in tests.items()};save(exp.path/'scores.json',scores)
    stats=exp.finish(curve=curve,delta=float((flat(m)-init).norm()),tokens=int((x[plan]!=0).sum()+plan.numel()*4),
        scores={k:{i:v for i,v in r.items() if i!='bits'} for k,r in scores.items()})
    print(exp.path.name,tally(m),[v['hits'] for v in scores.values()],round(stats['seconds'],2),flush=True)
if __name__=='__main__':
    for seed in (2203,2207,2213):
        for arm,d in [('dense',48),('compact',48),('gru',48),('transformer',36)]:fit(seed,arm,1200,d)
