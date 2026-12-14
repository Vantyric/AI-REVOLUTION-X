"""N14, controlled generation with a soft scalar context. No reference calls."""
from rx_v16_common import *
from rx_v12_cpu import torch,nn,F,tally,seedall
verbs=['plus','minus','زائد','ناقص','زيد','نقص']
replies=[['the','answer','is'],['الجواب','هو'],['يطلع','عندك']]
V=['PAD','BOS','EOS']+[str(i)for i in range(20)]+sum(replies,[])
def data(s,n,shift):
    g=random.Random(s);X=[];Y=[];answers=[];q=[]
    for i in range(n):
        lang=i%3;v=g.randrange(2);j=lang*2+v
        x=g.randint(4,10);y=g.randint(1,4)
        if shift=='number':x+=4
        if shift=='pairs':
            while (x+y)%3!=0:x=g.randint(4,10);y=g.randint(1,4)
        elif shift=='train':
            while (x+y)%3==0:x=g.randint(4,10);y=g.randint(1,4)
        a=x+(-1 if v else 1)*y
        text=[str(x),verbs[j],str(y)]
        if shift=='syntax':text=['please',verbs[j],str(y),'to',str(x)]
        # Learned and bare arms see only surface tokens and observed numeral magnitudes.
        nums=[int(t)for t in text if t.isdigit()]
        X.append([verbs.index(next(t for t in text if t in verbs)),*nums]);Y.append(a)
        answers.append([V.index(w) for w in replies[lang]+[str(a),'EOS']]);q.append(' '.join(text))
    return torch.tensor(X),torch.tensor(Y),nn.utils.rnn.pad_sequence([torch.tensor(w) for w in answers],batch_first=True),q
class Bridge(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.words=nn.Embedding(6,16)
        self.quant=nn.Embedding(20,12)
        self.w=nn.Parameter(torch.randn(6,2)*.2)
        self.init=nn.Linear(16+24+20,48)
        self.E=nn.Embedding(len(V),24)
        self.decode=nn.GRU(24,48,batch_first=True);self.readout=nn.Linear(48,len(V))
    def forward(self,x,y=None):
        v,a,b=x.T
        z=(self.w[v]*x[:,1:].float()).sum(-1)
        if self.arm=='fixed':z=a+torch.where(v%2==0,b,-b)
        soft=torch.softmax(-((z[:,None]-torch.arange(20))**2).float(),-1)
        if self.arm=='bare':soft=soft*0
        h=self.init(torch.cat([self.words(v),self.quant(x[:,1:]).flatten(1),soft],1)).unsqueeze(0)
        u=torch.ones(len(x),1,dtype=torch.long)
        if y is not None:return self.readout(self.decode(self.E(torch.cat([u,y[:,:-1]],1)),h)[0]),z
        out=[]
        for i in range(5):
            h1,h=self.decode(self.E(u),h);u=self.readout(h1).argmax(-1);out.append(u)
        return torch.cat(out,1),z
def fit(s,k):
    job=Run(f'bridge-{k}-{s}','language-skill',s)
    seedall(s);m=Bridge(k);X,Y,A,_=data(s,768,'train')
    if k=='learned':
        with torch.no_grad():
            for j in range(6):
                q=X[:,0]==j;m.w[j].copy_(torch.linalg.lstsq(X[q,1:].float(),Y[q].float()).solution)
            m.w.requires_grad_(False)
    o=torch.optim.Adam(m.parameters(),lr=.012)
    for i in range(500):
        r=torch.randint(len(X),(48,));p,z=m(X[r],A[r])
        loss=F.cross_entropy(p.transpose(1,2),A[r],ignore_index=0)
        if k=='joint':loss=loss+.1*F.mse_loss(z,Y[r].float())
        o.zero_grad();loss.backward();o.step()
    rows=[]
    with torch.no_grad():
        for shift in ('pairs','number','syntax'):
            x,y,a,q=data(s+3,300,shift)
            p,z=m(x)
            rows.append(dict(shift=shift,n=300,hits=int(((p==a)|(a==0)).all(1).sum()),value=int((z.round()==y).sum()) if k!='bare' else None))
            save(job.path/(shift+'.json'),dict(query=q,target=a.tolist(),generated=p.tolist(),vocab=V))
    torch.save(dict(weights=m.state_dict(),opt=o.state_dict(),rng=torch.get_rng_state()),job.path/'bridge.pt')
    job.finish(rows=rows,params=tally(m),steps=500,targets=int((A!=0).sum()),loss=float(loss.detach()))
    print(k,s,[r['hits']for r in rows])
if __name__=='__main__':
    for s in seeds:
        for k in ('bare','fixed','learned','joint'):fit(s,k)
