"""Independent learned decimal automata. All transition labels are supervised."""
from rx_v12_cpu import *
class Column(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        if arm in ('table','frozen'):self.body=nn.Embedding(3000,13)
        if arm=='pooled':self.body=nn.Embedding(84,13)
        if arm=='mlp':self.body=nn.Sequential(nn.Linear(33,168),nn.SiLU(),nn.Linear(168,168),nn.SiLU(),nn.Linear(168,13))
        if arm=='gru':self.body=nn.GRU(13,104,batch_first=True);self.h=nn.Linear(104,13)
        if arm=='attention':
            self.e=nn.Linear(13,56)
            self.body=nn.TransformerEncoderLayer(56,4,192,dropout=0.,batch_first=True)
            self.h=nn.Linear(56,13)
    def forward(self,x):
        a,b,c,d=x.T
        if self.arm in ('table','frozen'):return self.body(((a*10+b)*10+c)*3+d)
        if self.arm=='pooled':return self.body((a+b+c)*3+d)
        if self.arm=='mlp':return self.body(torch.cat([oh(x[:,:3],10).flatten(1),oh(d,3)],1))
        z=oh(torch.stack([a,b,c,10+d],1),13)
        if self.arm=='gru':return self.h(self.body(z)[0][:,-1])
        return self.h(self.body(self.e(z))[:,-1])
def target(X):
    s=X.sum(1)
    return s%10,s//10
@torch.no_grad()
def rollout(probs,L,seed,soft=False,flip=False,n=64):
    rng=np.random.default_rng(seed+L)
    x=rng.integers(0,10,(L,n,3))
    # Independent oracle uses whole decimal integers. Avoid interpreting model code.
    def digits(a):return int(''.join(map(str,a[::-1])))
    truth=np.array([[int(c) for c in str(sum(digits(b) for b in a.T)).zfill(L+1)[::-1]] for a in x.transpose(1,0,2)]).T
    ids=(x[:,:,0]*10+x[:,:,1])*10+x[:,:,2]
    state=np.zeros(n,int);dist=np.eye(3)[state];matches=np.ones(n,bool)
    lut=np.stack([probs[:,:,:10].argmax(-1),probs[:,:,10:].argmax(-1)],2)
    for j,v in enumerate(ids):
        if flip and j==L//2:state=(state+1)%3
        if soft:
            pred=np.einsum('bi,bij->bj',dist,probs[v]);y=pred[:,:10].argmax(1)
            dist=pred[:,10:];state=dist.argmax(1)
        else:y,state=lut[v,state].T
        matches&=y==truth[j]
    return (matches&(state==truth[-1])).astype(int).tolist()
def run(arm,seed):
    seedall(seed)
    X=torch.cartesian_prod(*[torch.arange(10)]*3,torch.arange(3))
    # iid local supervision from 8-column train sequences
    a=torch.randint(10,(8192,8,3));carry=torch.zeros(8192,dtype=torch.long);cols=[]
    for digits in a.transpose(0,1):
        cols.append(torch.cat([digits,carry[:,None]],1));carry=(digits.sum(1)+carry)//10
    train=torch.cat(cols)
    m=Column(arm)
    steps={'frozen':0,'pooled':360,'table':500,'mlp':600,'gru':450,'attention':450}[arm]
    ctx=begin(f'lang-{arm}-{seed}',seed,m,.35 if arm in ('pooled','table','frozen') else .004,digest(train),steps)
    ids=torch.randint(len(train),(steps,256))
    for i,idx in enumerate(ids,1):
        x=train[idx];y,d=target(x);z=m(x)
        tick(ctx,F.cross_entropy(z[:,:10],y)+F.cross_entropy(z[:,10:],d),i)
    if not steps:
        torch.save(dict(weights=m.state_dict(),rng=torch.get_rng_state()),ctx[2]/'0.pt')
        ctx[4].append([0,0,0])
    m.eval()
    with torch.no_grad():
        z=m(X);y,d=target(X)
        good=(z[:,:10].argmax(1)==y)&(z[:,10:].argmax(1)==d)
        p=torch.cat([z[:,:10].softmax(1),z[:,10:].softmax(1)],1).reshape(1000,3,13).numpy()
        seen=torch.unique(train[ids].reshape(-1,4),dim=0)
        mem=torch.bincount(z[:,10:].argmax(-1),minlength=3).tolist()
    bits={str(l):rollout(p,l,seed) for l in [8,32,256,4097]}
    bits['switch']=rollout(p,32,seed,flip=True)
    bits['soft']=rollout(p,256,seed,soft=True)
    save(ctx[2]/'scores.json',bits)
    r=finish(ctx,dict(transitions=int(good.sum()),seen=len(seen),usage=mem,symbols=steps*256,correct={k:sum(v) for k,v in bits.items()}))
    print(arm,seed,r['params'],r['transitions'],r['correct'],round(r['seconds'],2),flush=True)
if __name__=='__main__':
    for seed in fit_seeds()[:2]:
        for arm in sys.argv[1:]:run(arm,seed)
