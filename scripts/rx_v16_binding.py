"""N13. Read numeric surface tokens; no entity, role or operation labels at input."""
from rx_v16_common import *
from rx_v12_cpu import torch,nn,F,seedall,tally
verbs=[('got','spent','how many for'),('أخذ','صرف','كم لدى'),('استلم','دفع','شكد بقى عند')]
people=['Lina','Zaid','Amir','Rana','ليلى','حسن','نور','عمر']
vocab=list(dict.fromkeys(['PAD','NUM','?','and','و']+people+' '.join(s for t in verbs for s in t).split()))
def corpus(seed,n,shift):
    g=random.Random(seed);bank=[]
    for j in range(n):
        lang=j%3;plus,minus,question=verbs[lang];a,b=g.sample(people[:4] if not lang else people[4:],2)
        query=g.choice([a,b]);blobs=[];y=0;terms=[]
        depth=6 if shift=='depth' else 3
        for k in range(depth):
            who=g.choice([a,b]) if k>=2 else [a,b][k]
            z=g.randint(50,999) if shift=='digits' else g.randint(1,9)
            op=g.choice([plus,minus]) if k>=2 else plus
            if who==query:y+=z if op==plus else -z
            seg=[who,op,str(z)]
            if shift=='invert':seg=[op,who,str(z)]
            if shift=='noisy':seg=[who,op+'x' if k==2 else op,str(z)]
            blobs.append(seg);terms.append((who,op,z))
        q=' '.join(w for seg in blobs for w in seg)+' '+question+' '+query
        bank.append((q,y,lang))
    return bank
def pack(rows,mode):
    v={w:j for j,w in enumerate(vocab)}
    tokens=[q.split()for q,y,l in rows];width=max(map(len,tokens));tokens=[['PAD']*(width-len(t))+t for t in tokens]
    X=torch.tensor([[1 if t.isdigit() else v.get(t,0) for t in text]for text in tokens])
    nums=torch.tensor([[int(t)if t.isdigit()else 0 for t in text]for text in tokens]).float()
    return X,nums,torch.tensor([q[1]for q in rows]).float()
class Slot(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode;self.e=nn.Embedding(len(vocab),24)
        self.n=nn.Embedding(10,1);self.pos=nn.Parameter(torch.tensor([1.,10.,100.]))
        self.conv=nn.Conv1d(24,32,3)
        self.w=nn.Sequential(nn.Linear(56,32),nn.Tanh(),nn.Linear(32,1))
    def forward(self,x,z):
        v=self.e(x);b,t=x.shape
        h=self.conv(F.pad(v.transpose(1,2),(2,0))).transpose(1,2)
        q=v[:,-1:].expand(-1,t,-1)
        if self.mode=='bag':q=q*0
        a=self.w(torch.cat([h,q],-1)).squeeze(-1)
        if self.mode=='whole':vals=self.n(z.long().clamp(max=9)).squeeze(-1)*(z!=0)
        elif self.mode=='unplaced':vals=sum((z//(10**i))%10 for i in range(3))
        else:vals=sum(((z//(10**i))%10)*self.pos[i] for i in range(3))
        return (a*vals).sum(1)
def fit(seed,mode):
    seedall(seed);job=Run(f'role-{mode}-{seed}','binding',seed,mode=mode)
    model=Slot(mode);o=torch.optim.AdamW(model.parameters(),lr=.005,weight_decay=.0001)
    X,Z,Y=pack(corpus(seed,3072,'train'),mode)
    for i in range(800):
        idx=torch.randint(len(X),(64,));p=model(X[idx],Z[idx])
        loss=F.mse_loss(p,Y[idx]);o.zero_grad();loss.backward();o.step()
        if i%200==0:log(job.path/'steps.jsonl',dict(i=i,loss=float(loss.detach())))
    rows=[]
    with torch.no_grad():
        for k,name in enumerate(['normal','digits','depth','invert','noisy']):
            x,z,y=pack(corpus(seed+70+k,384,name),mode)
            p=model(x,z);ok=(p.round()==y);valid=(x[:,3:]>0).all(1)
            rows.append(dict(shift=name,n=len(x),hits=int(ok.sum()),mae=float((p-y).abs().mean()),accepted=int(valid.sum()),safe=int((ok&valid).sum())))
    torch.save(dict(weights=model.state_dict(),opt=o.state_dict(),rng=torch.get_rng_state()),job.path/'final.pt')
    job.finish(rows=rows,params=tally(model),place=model.pos.tolist())
    print(mode,seed,[v['hits']for v in rows])
if __name__=='__main__':
    for s in seeds:
        for name in ['placed','bag','whole','unplaced']:fit(s,name)
