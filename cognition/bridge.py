"""Controlled operation-to-language intervention. No external models."""
from skills import *
from benchmark import challenge
labels=['sum','difference','greater','smaller','product','quotient','definition','other']
templates=['The operation is {}.','العملية {}.','العملية هي {}.']
arabic=['جمع','طرح','أكبر','أصغر','ضرب','قسمة','تعريف','أخرى']
def phrase(k,l):return templates[l].format((labels if l==0 else arabic)[k])
abc={c:i+4 for i,c in enumerate(sorted(set(''.join(phrase(k,l) for k in range(8)for l in range(3)))))}
class Bridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate=controller()
        self.role=nn.Linear(8,48,bias=False)
        self.lang=nn.Embedding(3,48)
        self.e=nn.Embedding(len(abc)+4,48)
        self.r=nn.GRU(48,48,batch_first=True)
        self.out=nn.Linear(48,len(abc)+4)
    def forward(self,z,l,x=None):
        h=(self.role(z)+self.lang(l)).unsqueeze(0)
        if x is not None:return self.out(self.r(self.e(x),h)[0])
        t=torch.ones(len(z),1,dtype=torch.long);seq=[]
        for i in range(32):
            a,h=self.r(self.e(t),h);t=self.out(a).argmax(-1);seq.append(t)
        inv={v:k for k,v in abc.items()}
        return [''.join(inv.get(k,'?')for k in s[:s.index(2)if 2 in s else 32])for s in torch.cat(seq,1).tolist()]
def run(root,seed):
    root=Path(root);root.mkdir();torch.manual_seed(seed)
    m=Bridge();opt=torch.optim.AdamW(m.parameters(),lr=.009)
    rows=list(data());x=torch.stack([features(q)for q,k in rows]);y=torch.tensor([k for q,k in rows])
    targets=nn.utils.rnn.pad_sequence([torch.tensor([1]+encode(phrase(k,l),abc)+[2])for k in range(8)for l in range(3)],batch_first=True)
    t=time.perf_counter();curve=[]
    for step in range(400):
        idx=torch.randint(len(y),(64,));lang=torch.randint(3,(64,));z=m.gate(x[idx]);a=targets[3*y[idx]+lang]
        out=m(z.softmax(1),lang,a[:,:-1])
        loss=F.cross_entropy(z,y[idx])+F.cross_entropy(out.flatten(0,1),a[:,1:].flatten(),ignore_index=0)
        opt.zero_grad();loss.backward();opt.step();curve.append(loss.item())
    torch.save(dict(weights=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),abc=abc,step=400,seed=seed),root/'bridge.pt')
    m.eval()
    with torch.inference_mode():
        bank=list(challenge())
        z=m.gate(torch.stack([features(q)for q,k,a in bank])).softmax(1)
        y=torch.tensor([k for q,k,a in bank]);l=torch.arange(len(y))%3
        target=[phrase(int(k),int(i))for k,i in zip(y,l)]
        rows=[]
        for name,state in [('predicted',z),('zero',z*0),('rotate',z.roll(1,0)),('oracle',F.one_hot(y,8).float())]:
            gen=m(state,l)
            rows.append(dict(mode=name,match=sum(a==b for a,b in zip(gen,target)),n=len(y)))
        c,k=z.max(1);call=(c>.8)&(k<6)
        output=dict(seed=seed,params=sum(p.numel()for p in m.parameters()),seconds=time.perf_counter()-t,curve=curve,rows=rows,correct_calls=int((call&(y==k)).sum()),false_calls=int((call&(y==7)).sum()),intent=int((k==y).sum()))
        (root/'result.json').write_text(json.dumps(output))
        print(seed,rows,output['correct_calls'],output['false_calls'])
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
